// Writes static/gpu_check.json: Toby's answer, computed on the processor, for the fixed positions the extension runs on the graphics
// card when it starts (src/engine.js, gpuCheck). A graphics card whose answer is too far from this one is not used.
// Usage: node test/make_gpu_check.mjs bodyOnnx headsOnnx   (the files of the network the extension downloads)
import { readFileSync, writeFileSync } from 'node:fs';
import * as ort from 'onnxruntime-web/wasm';
import { creerToby } from '../src/toby.mjs';
import { GPU_CHECK } from '../src/gpu_check.mjs';

const [body, heads] = process.argv.slice(2);
const config = JSON.parse(readFileSync(new URL('../static/toby2_standard.json', import.meta.url)));
ort.env.wasm.numThreads = 1;
const toby = await creerToby(ort, readFileSync(body), readFileSync(heads), config, { executionProviders: ['wasm'] });
const out = [];
for (const batch of GPU_CHECK) {
  const preps = await toby.preparerLot(batch);
  for (const prep of preps) {
    const r = await toby.tetes(prep, null);
    out.push({ legal: prep.legal, p: r.logp.map(x => +Math.exp(x).toFixed(5)), wdl: r.wdl.map(x => +x.toFixed(5)) });
  }
}
writeFileSync(new URL('../static/gpu_check.json', import.meta.url), JSON.stringify(out) + '\n');
console.log('static/gpu_check.json:', out.map(o => o.legal.length + ' moves, wdl ' + o.wdl.join(' ')).join(' | '));
