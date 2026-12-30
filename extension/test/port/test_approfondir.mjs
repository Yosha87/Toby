// node test_approfondir.mjs out.jsonl toby2_standard.json   (out.jsonl: ref_approfondir.py)
// Deepening of the JS port (approfondir, corrigerWdl, coupsApprofondis, the position line) vs Toby 2.1's own numbers (TOBY2_DUMP):
// same inputs (raw children, values, nested lines), compare the move views, the chosen moves, the deepened W/D/L and the position.
import fs from 'fs';
import * as T from '../../src/toby.mjs';
const [dumpF, cfgF] = process.argv.slice(2);
const config = JSON.parse(fs.readFileSync(cfgF));
const L = fs.readFileSync(dumpF, 'utf8').trim().split('\n').map(JSON.parse);
const cads = ['classical', 'classical', 'classical', 'rapid'];   // (ref_approfondir.py's cases, in order)
const toWdl = ([wl, d]) => [(1 - d + wl) / 2, d, (1 - d - wl) / 2];
let k = 0, worst = 0;
for (const x of L.filter(x => x.deepened)) {
  const d = x.deepened, cad = cads[k++];
  const s = L.find(r => r.fen === d.fen && r.evals2);
  const E = +s.E, Eo = +s.Eo;
  const a = { legal: s.legal, logp: s.logp, valeurs: s.values };
  const liste = s.evals2.moves;
  const enfants = {}, bruts = {};
  for (const u of liste) {
    bruts[u] = { wdl: s.evals2.wdl[u], terminal: false };
    enfants[u] = T.corrigerWdl(config, s.evals2.wdl[u], s.values[u], E, Eo, cad);
  }
  // the full-scale views vs Toby 2's (EV_LAST)
  let dv = 0; for (const u of liste) { const t = toWdl(d.views[u]); dv = Math.max(dv, ...t.map((v, i) => Math.abs(v - enfants[u][i]))); }
  const ev = { a, liste, enfants, bruts };
  const chosen = T.coupsApprofondis(ev);
  const r = await T.approfondir({ config }, null, d.fen, [], E, Eo, cad, 'otb', ev, { ligneSuivante: async u => d.nested[u] ? toWdl(d.nested[u]) : null });
  let du = 0; for (const [u, v] of Object.entries(d.upd)) { const t = toWdl(v); du = Math.max(du, ...t.map((y, i) => Math.abs(y - r.enfants[u][i]))); }
  const dp = Math.max(...d.position.map((v, i) => Math.abs(v - r.position[i])));
  worst = Math.max(worst, dv, du, dp);
  console.log(JSON.stringify({ fen: d.fen.split(' ').slice(0, 2).join(' '), cad, chosen_same: JSON.stringify(chosen) === JSON.stringify(d.chosen), chosen,
    views_maxdiff: +dv.toExponential(2), deepened_maxdiff: +du.toExponential(2), position_maxdiff: +dp.toExponential(2),
    position_t2: d.position.map(v => +v.toFixed(4)), position_js: r.position.map(v => +v.toFixed(4)) }));
}
console.log('worst', worst.toExponential(2));
