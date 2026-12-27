// Builds the unpacked extension into dist/ for Chrome (and Edge, Brave, Opera…) and dist-firefox/ for Firefox: the same files, only
// the manifest differs.
import { build } from 'esbuild';
import { cpSync, mkdirSync, rmSync, readFileSync, writeFileSync } from 'node:fs';

const out = 'dist';
rmSync(out, { recursive: true, force: true });
mkdirSync(out + '/ort', { recursive: true });
mkdirSync(out + '/sf', { recursive: true });

await build({ entryPoints: ['src/panel.js', 'src/host.js', 'src/engine.js', 'src/bench.js', 'src/bench_worker.js'], bundle: true, format: 'esm', target: 'es2022', outdir: out, minify: false,
  legalComments: 'linked', logLevel: 'warning' });

const copy = (from, to) => cpSync(from, out + '/' + to, { recursive: true });
copy('panel.html', 'panel.html');
copy('host.html', 'host.html');
copy('panel.css', 'panel.css');
copy('bench.html', 'bench.html');
copy('src/content.js', 'content.js');
copy('src/page.js', 'page.js');
copy('static/toby2_standard.json', 'toby2_standard.json');
copy('static/gpu_check.json', 'gpu_check.json');
copy('static/icons', 'icons');
copy('static/fonts', 'fonts');
// onnxruntime-web (WebAssembly; the asyncify build serves the WebGPU speed test) and Stockfish 19 lite, single-threaded
for (const f of ['ort-wasm-simd-threaded.wasm', 'ort-wasm-simd-threaded.mjs', 'ort-wasm-simd-threaded.asyncify.wasm', 'ort-wasm-simd-threaded.asyncify.mjs']) copy('node_modules/onnxruntime-web/dist/' + f, 'ort/' + f);
for (const f of ['stockfish-19-lite-single.js', 'stockfish-19-lite-single.wasm']) copy('node_modules/stockfish/bin/' + f, 'sf/' + f);

// the manifests: Chrome does not know browser_specific_settings; Firefox does not know Chrome's cross-origin keys
const manifest = JSON.parse(readFileSync('manifest.json', 'utf8'));
// (Toby's engine, shared by the Lichess pages, lives in host.html: Chrome opens it as an offscreen document, Firefox as the
// background page; src/host.js)
const chrome = { ...manifest, permissions: [...manifest.permissions, 'offscreen'] };
delete chrome.browser_specific_settings;
writeFileSync(out + '/manifest.json', JSON.stringify(chrome, null, 2) + '\n');
const ff = 'dist-firefox';
rmSync(ff, { recursive: true, force: true });
cpSync(out, ff, { recursive: true });
const firefox = { ...manifest, background: { page: 'host.html' } };
delete firefox.cross_origin_embedder_policy;
delete firefox.cross_origin_opener_policy;
writeFileSync(ff + '/manifest.json', JSON.stringify(firefox, null, 2) + '\n');
console.log('built', out, 'and', ff);
