// Effect of the Stockfish build and of the body on analyser(): node comparer_sf.mjs ref_complet.json ONNX_DIR toby2_standard.json "SF_A" bodyA.onnx "SF_B" bodyB.onnx
// SF_x: command that runs a UCI Stockfish (e.g. "node stockfish-19-single.js"; "lite" in the command: RECETTE_LITE). Compares B with A on the positions of ref_complet.json.
import fs from 'fs'; import { spawn } from 'child_process'; import * as ort from 'onnxruntime-node';
import { creerToby, analyser, RECETTE, RECETTE_LITE } from './toby.mjs'; import { creerStockfish } from './stockfish_toby.mjs';
const [refF, dir, cfgF, sfA, corpsA, sfB, corpsB] = process.argv.slice(2);
const cfg = JSON.parse(fs.readFileSync(cfgF, 'utf8')); const ref = JSON.parse(fs.readFileSync(refF, 'utf8'));
function moteur(cmd) {
  const [c, ...a] = cmd.split(' '); const p = spawn(c, a); let t = ''; const ab = [];
  p.stdout.on('data', d => { t += d; let i; while ((i = t.indexOf('\n')) >= 0) { const l = t.slice(0, i).trim(); t = t.slice(i + 1); ab.forEach(f => f(l)); } });
  return { p, sf: creerStockfish(x => p.stdin.write(x + '\n'), f => ab.push(f)) };
}
async function tout(cmd, corps) {
  const m = moteur(cmd); const toby = await creerToby(ort, corps, `${dir}/toby2_b.heads.onnx`, cfg); const out = [];
  for (const r of ref) out.push(await analyser(toby, m.sf, r.fen, r.coups, r.E, r.Eo, 'classical', 'otb', { recette: /lite/.test(cmd) ? RECETTE_LITE : RECETTE }));
  m.p.kill(); return out;
}
const A = await tout(sfA, corpsA), B = await tout(sfB, corpsB);
let coup = 0, cands = 0, maxP = 0, somme = 0, n = 0, maxW = 0, maxV = 0; const diff = [];
A.forEach((a, k) => {
  const b = B[k], pos = Object.fromEntries(b.legal.map((u, i) => [u, i]));
  a.legal.forEach((u, i) => { const d = Math.abs(Math.exp(a.logp[i]) - Math.exp(b.logp[pos[u]])); maxP = Math.max(maxP, d); somme += d; n++; });
  maxW = Math.max(maxW, ...a.wdl.map((v, i) => Math.abs(v - b.wdl[i])));
  for (const u of Object.keys(a.valeurs)) if (u in b.valeurs) maxV = Math.max(maxV, Math.abs(a.valeurs[u] - b.valeurs[u]));
  if (a.coup === b.coup) coup++; else diff.push(`${ref[k].fen} ${a.coup} / ${b.coup}`);
  if (a.candidats.join() === b.candidats.join()) cands++;
});
console.log(JSON.stringify({ positions: A.length, meme_coup: coup, memes_candidats: cands, ecart_proba_max: +maxP.toExponential(2), ecart_proba_moyen: +(somme / n).toExponential(2), ecart_wdl_max: +maxW.toExponential(2), ecart_cp_max: maxV }));
diff.forEach(x => console.log('different move', x));
