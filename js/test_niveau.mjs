// node test_niveau.mjs ref_niveau.json ONNX_DIR(body, heads) toby2_standard.json toby2_level.f16.bin [body]
import fs from 'fs'; import * as ort from 'onnxruntime-node';
import { creerToby } from './toby.mjs';
import { creerNiveau, passes, ply, GRILLE } from './niveau.mjs';
const [refF, dir, cfgF, binF, corps = 'toby2_b.body.onnx'] = process.argv.slice(2);
const toby = await creerToby(ort, dir + '/' + corps, dir + '/toby2_b.heads.onnx', JSON.parse(fs.readFileSync(cfgF)));
const niv = creerNiveau(new Uint8Array(fs.readFileSync(binF)));
const DEPART = 'rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1';
let ec = 0, em = 0, ed = 0;
for (const r of JSON.parse(fs.readFileSync(refF))) {
  const ps = await passes(toby, DEPART, r.coups, r.cad);
  const j = ps[0].legal.indexOf(r.u);
  const o = niv.coup(ps, j, r.cad, r.best, r.played, ply(DEPART, r.coups), r.dist ? 1800 : null);
  ec = Math.max(ec, ...o.courbe.map((x, k) => Math.abs(x - r.curve[k])));
  em = Math.max(em, ...o.coup.map((x, k) => Math.abs(x - r.move[k])));
  if (r.dist) ed = Math.max(ed, ...ps[0].legal.map((u, i) => Math.abs(o.dist[i] - r.dist[u])));
}
console.log(JSON.stringify({ ecart_courbe_max: +ec.toExponential(2), ecart_coup_max: +em.toExponential(2), ecart_dist_max: +ed.toExponential(2) }));
// estimate per side: Python reference vs this port
import { estimation } from './niveau.mjs';
{
  const ref = JSON.parse(fs.readFileSync(refF));
  const S = { r: [new Array(73).fill(0), new Array(73).fill(0)], j: [new Array(73).fill(0), new Array(73).fill(0)] };
  for (const [i, r] of ref.entries()) {
    const ps = await passes(toby, DEPART, r.coups, r.cad);
    const o = niv.coup(ps, ps[0].legal.indexOf(r.u), r.cad, r.best, r.played, ply(DEPART, r.coups), null);
    for (let k = 0; k < 73; k++) { S.r[i % 2][k] += r.curve[k]; S.j[i % 2][k] += o.courbe[k]; }
  }
  for (const c of [0, 1]) for (const R of [0, 2100]) console.log(c ? 'Black' : 'White', 'R=' + R, 'ref', estimation(S.r[c], 12, 'classical', R).texte, 'port', estimation(S.j[c], 12, 'classical', R).texte);
}
