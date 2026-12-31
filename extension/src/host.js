// Toby's engine, shared by every Lichess page of the browser and kept between them: an extension page with no window (Chrome: an
// offscreen document the panel opens; Firefox: the extension's background page). Moving to another game reloads Lichess's page and
// the panel with it, but not this page: Toby is ready at once, and two Lichess tabs share one engine instead of loading one each.
// It downloads or reads the network (Cache API), runs the engine worker (src/engine.js) and passes the panels' jobs to it.
// Panels connect with runtime.connect({ name: 'toby-host' }). Messages in: { type: 'start', download }, { type: 'full', job, ... },
// { type: 'cancel', job }, { type: 'ping' } (every 20 s: keeps Firefox's background page awake while a Lichess page is open). Out: { type: 'status', state, cached, info }, { type: 'progress', got, total, download },
// { type: 'ready', info }, { type: 'error', message }, { type: 'restarting' }, and each job's messages ('prov', 'main', 'child', 'end').
// The engine is freed one minute after the last panel has gone.
import { createPacks } from './packs.mjs';

const api = globalThis.browser || globalThis.chrome;
const NETS = 'https://toby.tribychess.org/onnx/2.1/';
const FILES = [['toby2_b.body.b8lot.onnx', 205491214], ['toby2_b.heads.onnx', 19505506]];
const CACHE = 'toby-2.1-onnx';
const IDLE = 60000;   // ms without any panel before the engine is freed

let worker = null, state = 'idle', info = null, loading = null, idleTimer = null, seq = 0;
const ports = new Set();
const owners = new Map();   // the worker's job -> { port, job }  (each panel numbers its own jobs)

const send = (port, m) => { try { port.postMessage(m); } catch (e) { } };
const all = m => { for (const p of ports) send(p, m); };

// the players' past games: { type: 'player', q, name, id } is answered by { type: 'player', q, player | error }; { type: 'players', do: 'open' | 'all' | 'remove' }
// by { type: 'players', state, ... } to every panel
const packs = createPacks(m => all({ type: 'players', ...m }));

async function cached() {
  try { const c = await caches.open(CACHE); return (await Promise.all(FILES.map(([f]) => c.match(NETS + f)))).every(Boolean); } catch (e) { return false; }
}
async function fetchNet(file, onBytes) {
  const c = await caches.open(CACHE);
  let r = await c.match(NETS + file);
  if (r) { const b = new Uint8Array(await r.arrayBuffer()); onBytes(b.length); return b; }
  r = await fetch(NETS + file);
  if (!r.ok) throw new Error(file + ': HTTP ' + r.status);
  const parts = []; let n = 0;
  const reader = r.body.getReader();
  for (;;) { const { done, value } = await reader.read(); if (done) break; parts.push(value); n += value.length; onBytes(value.length); }
  const out = new Uint8Array(n); let i = 0;
  for (const p of parts) { out.set(p, i); i += p.length; }
  await c.put(NETS + file, new Response(out, { headers: { 'Content-Type': 'application/octet-stream' } }));
  return out;
}

// A graphics card that gave wrong answers at the start, or failed during an analysis, is not used again for 30 days in this browser
// (a driver update may fix it): Toby runs on the processor. (localStorage: an offscreen document has no extension storage)
const GPU_RETRY = 30 * 24 * 3600 * 1000;
function gpuBarred() {
  try { const g = JSON.parse(localStorage.getItem('toby-gpu-off') || 'null'); return !!(g && Date.now() - g.at < GPU_RETRY); } catch (e) { return false; }
}
function gpuOff(why) {
  console.warn('Toby: graphics card not used:', why);
  try { localStorage.setItem('toby-gpu-off', JSON.stringify({ at: Date.now(), why })); } catch (e) { }
}

function stop() {
  if (worker) { worker.terminate(); worker = null; }
  for (const [, o] of owners) send(o.port, { type: 'end', job: o.job, aborted: true });
  owners.clear();
  state = 'idle'; info = null; loading = null;
}

function start(download) {
  if (loading) return loading;
  clearTimeout(idleTimer);
  state = 'loading';
  loading = (async () => {
    const t0 = Date.now();
    const total = FILES.reduce((t, [, s]) => t + s, 0);
    let got = 0, shown = 0;
    const onBytes = n => { got += n; if (got - shown > 2e6 || got === total) { shown = got; all({ type: 'progress', got, total, download }); } };
    const config = await (await fetch(api.runtime.getURL('toby2_standard.json'))).json();
    const body = await fetchNet(FILES[0][0], onBytes), heads = await fetchNet(FILES[1][0], onBytes);
    const read = Date.now() - t0;
    all({ type: 'progress', got: total, total, download: false });
    await new Promise((ok, ko) => {
      const w = worker = new Worker(api.runtime.getURL('engine.js'), { type: 'module' });
      w.onerror = e => ko(new Error('the engine did not start' + (e.message ? ': ' + e.message : '')));
      w.onmessage = e => {
        const m = e.data;
        if (m.type === 'ready') {
          if (m.gpuRejected) gpuOff(m.gpuRejected);
          info = { threads: m.threads, backend: m.backend || 'cpu', gpuGap: m.gpuGap, isolated: m.isolated, times: { read, ...m.times } };
          ok();
        }
        else if (m.type === 'error') ko(new Error(m.message));
        else if (m.type === 'gpuLost') gpuLost(m.message);
        else if (m.job && owners.has(m.job)) {
          const o = owners.get(m.job);
          send(o.port, { ...m, job: o.job });
          if (m.type === 'end') owners.delete(m.job);
        }
      };
      w.postMessage({ type: 'init', body: body.buffer, heads: heads.buffer, config, noGpu: gpuBarred(),
        urls: { ort: api.runtime.getURL('ort/'), stockfish: api.runtime.getURL('sf/stockfish-19-lite-single.js'), check: api.runtime.getURL('gpu_check.json') } },
        [body.buffer, heads.buffer]);
    });
    state = 'ready';
    all({ type: 'ready', info });
    if (!ports.size) idle();
  })().catch(err => {
    console.error(err);
    stop();
    all({ type: 'error', message: err.message });
  });
  return loading;
}

// the graphics card failed during an analysis: Toby starts again on the processor (the network is in the cache)
function gpuLost(why) {
  if (state !== 'ready') return;
  gpuOff(why);
  all({ type: 'restarting' });
  stop();
  start(false);
}

function idle() {
  clearTimeout(idleTimer);
  idleTimer = setTimeout(() => { if (!ports.size && state === 'ready') stop(); }, IDLE);
}

api.runtime.onConnect.addListener(port => {
  if (port.name !== 'toby-host') return;
  ports.add(port);
  clearTimeout(idleTimer);
  cached().then(c => send(port, { type: 'status', state, cached: c, info }));
  port.onMessage.addListener(m => {
    if (!m || typeof m !== 'object') return;
    if (m.type === 'start') start(!!m.download);
    else if (m.type === 'full') {
      if (state !== 'ready' || !worker) { send(port, { type: 'end', job: m.job, aborted: true }); return; }
      const job = ++seq;
      owners.set(job, { port, job: m.job });
      worker.postMessage({ ...m, job });
    }
    else if (m.type === 'player') packs.load(m.name, m.id).then(player => send(port, { type: 'player', q: m.q, player }), e => send(port, { type: 'player', q: m.q, error: String(e.message || e) }));
    else if (m.type === 'players') (m.do === 'all' ? packs.downloadAll() : m.do === 'remove' ? packs.remove() : packs.open());
    else if (m.type === 'cancel') {
      for (const [job, o] of owners) if (o.port === port && o.job === m.job && worker) worker.postMessage({ type: 'cancel', job });
    }
  });
  port.onDisconnect.addListener(() => {
    ports.delete(port);
    // (the page has gone: its analyses stop)
    for (const [job, o] of owners) if (o.port === port) { owners.delete(job); if (worker) worker.postMessage({ type: 'cancel', job }); }
    if (!ports.size) idle();
  });
});
