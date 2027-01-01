// Toby's engine, in a worker of its own so that the panel stays responsive while Toby works (the network's passes take seconds and
// would block the page they run in). It runs the network (onnxruntime-web, several threads when isolated) and drives Stockfish 19 lite (a nested worker).
// Messages in:  { type: 'init', urls, body, heads, config, noGpu }, { type: 'full', job, ... }, { type: 'cancel', job }
// Messages out: { type: 'ready', backend, gpuRejected } | { type: 'error', message }, per job: 'prov', 'main' or 'child', then 'end';
//               { type: 'gpuLost', message } when the graphics card fails during an analysis (the panel restarts Toby on the processor).
import * as ortCpu from 'onnxruntime-web/wasm';
import * as ortGpu from 'onnxruntime-web/webgpu';   // (its WebAssembly is the 'asyncify' kind, slower on the processor: only with the graphics card)
let ort = ortCpu;
import { creerToby, evaluer, wdlEstime } from './toby.mjs';
import { creerStockfish } from './stockfish_toby.mjs';
import { GPU_CHECK, GPU_TOLERANCE } from './gpu_check.mjs';

let toby = null, sf = null, sfWorker = null, running = null;
const cancelled = new Set();
let queue = Promise.resolve();

const timeout = (ms, what) => new Promise((_, ko) => setTimeout(() => ko(new Error(what)), ms));

let backend = 'cpu', gpuRejected = null, gpuGap = null;

// The network's body (the heavy part) on the graphics card when the browser offers one (WebGPU: same answers, faster, and the
// processor stays free); else on the processor, 2 threads at most (when the page lets the panel be cross-origin isolated, as
// Lichess's analysis pages do). The heads, small, stay on the processor.
async function gpuAvailable() {
  try {
    if (!navigator.gpu) return false;
    const a = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
    return !!a && !a.isFallbackAdapter && !/swiftshader|llvmpipe/i.test((a.info && a.info.architecture + ' ' + a.info.description) || '');
  } catch (e) { return false; }
}

// The graphics card's answer on fixed positions, against the processor's (static/gpu_check.json): null when they agree, else why not.
// (a faulty driver can compute wrong numbers without any error)
async function gpuCheck(t, url) {
  const ref = await (await fetch(url)).json();
  let k = 0, worst = 0;
  for (const batch of GPU_CHECK) {
    for (const prep of await t.preparerLot(batch)) {
      const r = await t.tetes(prep, null), e = ref[k++];
      if (!e || e.legal.join() !== prep.legal.join()) return 'check positions out of date';
      r.logp.forEach((x, i) => { worst = Math.max(worst, Math.abs(Math.exp(x) - e.p[i])); });
      r.wdl.forEach((x, i) => { worst = Math.max(worst, Math.abs(x - e.wdl[i])); });
    }
  }
  gpuGap = +worst.toFixed(5);
  return worst > GPU_TOLERANCE ? `answers differ from the processor's by ${(100 * worst).toFixed(1)} points` : null;
}
const times = {};   // ms per step of the start (for diagnosis: the panel shows them in its data-start attribute)
async function init({ urls, body, heads, config, noGpu }) {
  let t = Date.now();
  const step = k => { const n = Date.now(); times[k] = n - t; t = n; };
  const gpu = !noGpu && await gpuAvailable();
  step('adapter');
  ort = gpu ? ortGpu : ortCpu;
  ort.env.wasm.wasmPaths = urls.ort;
  ort.env.wasm.numThreads = self.crossOriginIsolated ? Math.max(1, Math.min(gpu ? 1 : 2, (navigator.hardwareConcurrency || 2) - 1)) : 1;
  ort.env.wasm.proxy = false;
  const w = sfWorker = new Worker(urls.stockfish);
  const failed = new Promise((_, ko) => w.addEventListener('error', () => ko(new Error('Stockfish did not start'))));
  sf = creerStockfish(c => w.postMessage(c), f => w.addEventListener('message', e => f(e.data)));
  // (threads that sleep between two passes instead of spinning: onnxruntime keeps them busy-waiting by default)
  const cpu = { executionProviders: ['wasm'], extra: { session: { intra_op: { allow_spinning: '0' } } } };
  toby = null;
  if (gpu) {
    try {
      toby = await creerToby(ort, new Uint8Array(body), new Uint8Array(heads), config, { executionProviders: ['webgpu'] }, cpu);
      step('sessions');
      const why = await gpuCheck(toby, urls.check);
      step('check');
      if (why) throw new Error(why);
      backend = 'gpu';
    } catch (err) {
      console.error('Graphics card not used, back to the processor:', err);
      gpuRejected = String(err && err.message || err).slice(0, 200);
      if (toby) { try { await toby.liberer(); } catch (e) { } toby = null; }
    }
  }
  if (!toby) {
    if (gpu) { ort = ortCpu; ort.env.wasm.wasmPaths = urls.ort; ort.env.wasm.proxy = false; }
    if (gpu) ort.env.wasm.numThreads = self.crossOriginIsolated ? Math.max(1, Math.min(2, (navigator.hardwareConcurrency || 2) - 1)) : 1;
    toby = await creerToby(ort, new Uint8Array(body), new Uint8Array(heads), config, cpu);
    step('sessions');
  }
  await Promise.race([sf.pret, failed, timeout(30000, 'Stockfish did not answer')]);
  step('stockfish');
}

// One position, completely (the port's evaluer(): Toby 2's final answer without Deepening): network and Stockfish, with a provisional result
// from the network alone, W/D/L of every move estimated from Stockfish, then Toby's own W/D/L for the moves Toby 2 evaluates (up to 99 % of
// the probability, its most likely move and Stockfish's best), raw and corrected (Deepening needs the raw ones). Stops between steps when cancelled.
async function full({ job, rootFen, moves, E, Eo, cadence, venue, counts, clock }) {
  const send = (type, x = {}) => postMessage({ type, job, ...x });
  const stop = () => cancelled.has(job);
  running = job;
  const ev = await evaluer(toby, sf, rootFen, moves, E, Eo, cadence, venue, {
    provisoire: r => send('prov', { r: { legal: r.legal, logp: r.logp, wdl: r.wdl } }),
    arret: stop,
    joueur: counts || null,
    horloge: clock || null,
    liste: (a, list) => {
      const rootWdl = [a.wdl[2], a.wdl[1], a.wdl[0]];
      const estimates = {};
      for (const u of a.legal) { const w = wdlEstime(rootWdl, a.valeurs[u], E, Eo); if (w) estimates[u] = w; }
      send('main', { a: { legal: a.legal, logp: a.logp, wdl: a.wdl, coup: a.coup, valeurs: a.valeurs, estimates, list } });
    },
    enfant: (u, w, brut) => send('child', { u, w, brut }),
  });
  send('end', { aborted: !ev });
}

onmessage = e => {
  const m = e.data;
  if (!m || typeof m !== 'object') return;
  if (m.type === 'init') init(m).then(() => postMessage({ type: 'ready', threads: ort.env.wasm.numThreads, backend, gpuRejected, gpuGap, times, isolated: !!self.crossOriginIsolated }), err => postMessage({ type: 'error', message: err.message }));
  else if (m.type === 'cancel') {
    cancelled.add(m.job);
    // (the job running now: Stockfish stops its search at once, and the analysis stops at its next step)
    if (m.job === running && sfWorker) sfWorker.postMessage('stop');
  }
  else if (m.type === 'full') {
    queue = queue.then(() => (cancelled.has(m.job) ? postMessage({ type: 'end', job: m.job, aborted: true }) : full(m)))
      .catch(err => {
        // (on the graphics card: the panel restarts Toby on the processor)
        if (!cancelled.has(m.job) && backend === 'gpu') postMessage({ type: 'gpuLost', message: String(err && err.message || err).slice(0, 200) });
        postMessage(cancelled.has(m.job) ? { type: 'end', job: m.job, aborted: true } : { type: 'end', job: m.job, error: err.message });
      })
      .finally(() => { cancelled.delete(m.job); if (running === m.job) running = null; });
  }
};
