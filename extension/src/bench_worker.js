// Speed test (runs in a worker, as the engine does): Toby's network on the processor (WebAssembly, as the extension runs it today) and on the graphics card (WebGPU), on the
// same positions, with the time per body pass (1 position, and 8 at once) and per heads pass, and the largest
// difference between the two answers (they should agree to a few thousandths). Opened from the panel's settings; uses the network the
// panel already downloaded.
import * as ort from 'onnxruntime-web/webgpu';
import { creerToby } from './toby.mjs';

const NETS = 'https://toby.tribychess.org/onnx/2.1/';
const CACHE = 'toby-2.1-onnx';
const FILES = ['toby2_b.body.b8lot.onnx', 'toby2_b.heads.onnx'];
const START = 'rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1';
// the positions: Kasparov - Topalov, Wijk aan Zee 1999, after 10, 20, ... 80 half-moves
const game = { moves: 'e2e4 d7d6 d2d4 g8f6 b1c3 g7g6 c1e3 f8g7 d1d2 c7c6 f2f3 b7b5 g1e2 b8d7 e3h6 g7h6 d2h6 c8b7 a2a3 e7e5 e1c1 d8e7 c1b1 a7a6 e2c1 e8c8 c1b3 e5d4 d1d4 c6c5 d4d1 d7b6 g2g3 c8b8 b3a5 b7a8 f1h3 d6d5 h6f4 b8a7 h1e1 d5d4 c3d5 b6d5 e4d5 e7d6 d1d4 c5d4 e1e7 a7b6 f4d4 b6a5 b2b4 a5a4 d4c3 d6d5 e7a7 a8b7 a7b7 d5c4 c3f6 a4a3 f6a6 a3b4 c2c3 b4c3 a6a1 c3d2 a1b2 d2d1 h3f1 d8d2 b7d7 d2d7 f1c4 b5c4 b2h8 d7d3 h8a8 c4c3'.split(' ') };
const say = (s, cls) => postMessage({ s, cls });
const ms = x => x.toFixed(0) + ' ms';
const median = a => [...a].sort((x, y) => x - y)[a.length >> 1];

async function load(file) {
  const c = await caches.open(CACHE);
  let r = await c.match(NETS + file);
  if (!r) { r = await fetch(NETS + file); if (!r.ok) throw new Error(file + ': HTTP ' + r.status); await c.put(NETS + file, r.clone()); }
  return new Uint8Array(await r.arrayBuffer());
}

// one backend: 1 warm-up, then 5 timed runs of each pass
async function measure(name, ep, body, heads, config, plies) {
  const t0 = performance.now();
  const toby = await creerToby(ort, body, heads, config, { executionProviders: [ep], graphOptimizationLevel: 'all' });
  const tLoad = performance.now() - t0;
  const args = j => [START, game.moves.slice(0, j), 2000, 2000, 'classical', 'online'];
  const one = [], eight = [], head = [];
  let first;
  for (let rep = 0; rep < 6; rep++) {
    let t = performance.now();
    const p1 = await toby.preparer(...args(plies[rep % plies.length]));
    const d1 = performance.now() - t;
    t = performance.now();
    const p8 = await toby.preparerLot(plies.map(args));
    const d8 = performance.now() - t;
    t = performance.now();
    const h = await toby.tetes(p1, null);
    const dh = performance.now() - t;
    if (rep === 0) first = { x: p8.map(p => p.x.data), logp: h.logp };
    else { one.push(d1); eight.push(d8); head.push(dh); }
  }
  const r = { name, load: tLoad, one: median(one), eight: median(eight), head: median(head), first };
  say(`${name}: body, 1 position ${ms(r.one)} · body, 8 positions ${ms(r.eight)} · heads ${ms(r.head)} (loading ${ms(tLoad)})`);
  return r;
}

async function run(base) {
  say(navigator.userAgent, 'dim');
  const threads = self.crossOriginIsolated ? Math.max(1, Math.min(8, (navigator.hardwareConcurrency || 2) - 1)) : 1;
  ort.env.wasm.wasmPaths = base + 'ort/';
  ort.env.wasm.numThreads = threads;
  ort.env.wasm.proxy = false;
  say(`Processor: ${navigator.hardwareConcurrency} cores, ${threads} threads for Toby.`);
  let gpu = null;
  if (!navigator.gpu) say('WebGPU: not available in this browser.', 'bad');
  else {
    const a = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' }).catch(() => null);
    if (!a) say('WebGPU: present, but no graphics card was given to the page.', 'bad');
    else { const i = a.info || {}; gpu = [i.vendor, i.architecture, i.device, i.description].filter(Boolean).join(' · ') || 'unnamed'; say('Graphics card: ' + gpu + (a.isFallbackAdapter || /swiftshader|llvmpipe|basic render/i.test(gpu) ? ' (software, not a real graphics card: its times mean nothing)' : '')); }
  }
  say('Loading the network from the cache…', 'dim');
  const [body, heads] = await Promise.all(FILES.map(load));
  const config = await fetch(base + 'toby2_standard.json').then(r => r.json());
  const plies = [10, 20, 30, 40, 50, 60, 70, 80];
  const cpu = await measure('Processor (WebAssembly)', 'wasm', body.slice(), heads.slice(), config, plies);
  if (!gpu) return say('Done (no graphics card test).', 'big');
  let g;
  try { g = await measure('Graphics card (WebGPU)', 'webgpu', body.slice(), heads.slice(), config, plies); }
  catch (e) { return say('WebGPU failed: ' + e.message, 'bad'); }
  let dx = 0, dl = 0;
  cpu.first.x.forEach((x, i) => { const y = g.first.x[i]; for (let k = 0; k < x.length; k++) dx = Math.max(dx, Math.abs(x[k] - y[k])); });
  cpu.first.logp.forEach((l, i) => { dl = Math.max(dl, Math.abs(Math.exp(l) - Math.exp(g.first.logp[i]))); });
  say(`Same answers? Largest difference in a move's probability: ${(100 * dl).toFixed(3)} points (body features: ${dx.toExponential(1)}).`);
  say(`Graphics card vs processor: ${(cpu.one / g.one).toFixed(1)}× for one position, ${(cpu.eight / g.eight).toFixed(1)}× for 8 positions at once, ${(cpu.head / g.head).toFixed(1)}× for the heads.`, 'big');
}

onmessage = e => run(e.data.base).catch(err => say('Error: ' + err.message, 'bad')).finally(() => postMessage({ done: true }));
