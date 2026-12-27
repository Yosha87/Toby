// Speed test page: the measuring runs in src/bench_worker.js (a worker, as the engine), this page only shows its lines.
const api = globalThis.browser || globalThis.chrome;
const out = document.getElementById('out'), go = document.getElementById('go');
go.onclick = () => {
  go.disabled = true; out.textContent = '';
  const w = new Worker(api.runtime.getURL('bench_worker.js'), { type: 'module' });
  w.onmessage = e => {
    if (e.data.done) { go.disabled = false; w.terminate(); return; }
    const p = document.createElement('div'); p.textContent = e.data.s; if (e.data.cls) p.className = e.data.cls; out.append(p);
  };
  w.onerror = e => { const p = document.createElement('div'); p.textContent = 'Error: ' + e.message; p.className = 'bad'; out.append(p); go.disabled = false; };
  w.postMessage({ base: api.runtime.getURL('') });
};
