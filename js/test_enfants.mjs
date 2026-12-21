// node test_enfants.mjs ref_enfants.json ONNX_DIR toby2_standard.json
import fs from 'fs'; import * as ort from 'onnxruntime-node';
import { creerToby, wdlEnfant } from './toby.mjs';
const [refF, dir, cfgF] = process.argv.slice(2);
const toby = await creerToby(ort, dir + '/toby2_b.body.onnx', dir + '/toby2_b.heads.onnx', JSON.parse(fs.readFileSync(cfgF)));
let n = 0, eb = 0, ec = 0;
for (const r of JSON.parse(fs.readFileSync(refF))) for (const [u, x] of Object.entries(r.enfants)) {
  const corr = await wdlEnfant(toby, r.fen, r.coups, u, r.E, r.Eo, 'classical', 'otb', x.v);
  // the reference is computed with the classical inputs: compare the raw classical W/D/L (no value) and the corrected one
  const brutC = await wdlEnfant(toby, r.fen, r.coups, u, r.E, r.Eo, 'classical', 'otb');
  eb = Math.max(eb, ...brutC.map((a, i) => Math.abs(a - x.brut[i]))); ec = Math.max(ec, ...corr.map((a, i) => Math.abs(a - x.corr[i]))); n++;
}
console.log(JSON.stringify({ enfants: n, ecart_brut_max: +eb.toExponential(2), ecart_corrige_max: +ec.toExponential(2) }));
