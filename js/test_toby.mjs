// node test_toby.mjs ref.json ONNX_DIR toby2_standard.json [body.onnx]
import fs from 'fs';
import * as ort from 'onnxruntime-node';
import { creerToby } from './toby.mjs';
const [refF, dir, cfgF, corpsF] = process.argv.slice(2);
const ref = JSON.parse(fs.readFileSync(refF, 'utf8'));
const cfg = JSON.parse(fs.readFileSync(cfgF, 'utf8'));
const toby = await creerToby(ort, corpsF || `${dir}/toby2_b.body.onnx`, `${dir}/toby2_b.heads.onnx`, cfg);
const pb = {}; const note = (k, msg) => { (pb[k] ||= []).push(msg); };
let maxP = 0, maxW = 0, sommeP = 0, nP = 0, memeCoup = 0, memeTop3 = 0;
for (const [n, r] of ref.entries()) {
  const prep = await toby.preparer(r.fen, r.coups, r.E, r.Eo);
  const plans = new Float32Array(112 * 64); for (const [a, c, v] of r.plans) plans[a * 64 + c] = v;
  const dp = prep.plans.findIndex((v, i) => Math.abs(v - plans[i]) > 1e-6);
  if (dp >= 0) note('plans', `${n} plane ${dp >> 6} square ${dp & 63} js ${prep.plans[dp]} py ${plans[dp]}`);
  if (r.extra.some((v, i) => Math.abs(v - prep.extra[i]) > 1e-5)) note('extra', n);
  const pos = Object.fromEntries(prep.legal.map((u, i) => [u, i]));
  if (prep.legal.length !== r.legal.length || r.legal.some(u => !(u in pos))) { note('legal', `${n} js ${prep.legal.length} py ${r.legal.length} ${r.legal.filter(u => !(u in pos))} ${prep.legal.filter(u => !r.legal.includes(u))}`); continue; }
  r.legal.forEach((u, i) => { const j = pos[u]; if (prep.idx[j] !== r.idx[i] || prep.sqf[j] !== r.sqf[i] || prep.sqt[j] !== r.sqt[i]) note('idx', `${n} ${u}`); });
  const m = await toby.tetes(prep, null);
  const f = await toby.distribution(prep, r.valeurs);
  r.legal.forEach((u, i) => {
    const j = pos[u];
    const d = Math.abs(Math.exp(f.logp[j]) - Math.exp(r.final.logp_penalise[i])); sommeP += d; nP++;
    maxP = Math.max(maxP, Math.abs(Math.exp(m.logp[j]) - Math.exp(r.masque.logp[i])), Math.abs(Math.exp(f.logp_tete[j]) - Math.exp(r.final.logp[i])), d);
  });
  maxW = Math.max(maxW, ...m.wdl.map((v, i) => Math.abs(v - r.masque.wdl[i])), ...f.wdl.map((v, i) => Math.abs(v - r.final.wdl[i])));
  if (Math.abs(f.beta - r.final.beta) > 1e-9) note('beta', `${n} js ${f.beta} py ${r.final.beta}`);
  if (f.coup === r.final.coup) memeCoup++; else note('coup', `${n} js ${f.coup} py ${r.final.coup}`);
  const t3 = [...prep.legal].map((u, i) => [u, m.logp[i]]).sort((a, b) => b[1] - a[1]).slice(0, 3).map(x => x[0]);
  if (t3.join() === r.masque.top3.join()) memeTop3++; else note('top3', `${n} js ${t3} py ${r.masque.top3}`);
}
console.log(JSON.stringify({ positions: ref.length, meme_coup: memeCoup, meme_top3_masque: memeTop3, ecart_proba_max: +maxP.toExponential(2), ecart_proba_moyen: +(sommeP / nP).toExponential(2), ecart_wdl_max: +maxW.toExponential(2) }));
for (const [k, v] of Object.entries(pb)) console.log(k, v.length, v.slice(0, 4).join(' ; '));
