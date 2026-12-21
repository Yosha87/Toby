// node test_complet.mjs ref_complet.json ONNX_DIR toby2_standard.json STOCKFISH [body.onnx]
import fs from 'fs'; import { spawn } from 'child_process'; import * as ort from 'onnxruntime-node';
import { creerToby, analyser } from './toby.mjs'; import { creerStockfish } from './stockfish_toby.mjs';
const [refF, dir, cfgF, bin, corpsF] = process.argv.slice(2);
const p = spawn(bin); let tampon = ''; const ab = [];
p.stdout.on('data', d => { tampon += d; let i; while ((i = tampon.indexOf('\n')) >= 0) { const l = tampon.slice(0, i).trim(); tampon = tampon.slice(i + 1); ab.forEach(f => f(l)); } });
const sf = creerStockfish(c => p.stdin.write(c + '\n'), f => ab.push(f));
const toby = await creerToby(ort, corpsF || `${dir}/toby2_b.body.onnx`, `${dir}/toby2_b.heads.onnx`, JSON.parse(fs.readFileSync(cfgF, 'utf8')));
const ref = JSON.parse(fs.readFileSync(refF, 'utf8'));
let coup = 0, cands = 0, vals = 0, fens = 0, maxP = 0, maxW = 0, sommeP = 0, nP = 0; const pbs = [];
for (const r of ref) {
  const a = await analyser(toby, sf, r.fen, r.coups, r.E, r.Eo);
  const pos = Object.fromEntries(a.legal.map((u, i) => [u, i]));
  r.legal.forEach((u, i) => { const d = Math.abs(Math.exp(a.logp[pos[u]]) - Math.exp(r.logp[i])); sommeP += d; nP++; maxP = Math.max(maxP, d); });
  maxW = Math.max(maxW, ...a.wdl.map((v, i) => Math.abs(v - r.wdl[i])));
  const best = r.legal[r.logp.indexOf(Math.max(...r.logp))];
  if (a.coup === best) coup++; else pbs.push(['move', a.coup, best]);
  if (a.candidats.join() === r.candidats.join()) cands++; else pbs.push(['candidates', a.candidats, r.candidats]);
  if (JSON.stringify(Object.entries(a.valeurs).sort()) === JSON.stringify(Object.entries(r.valeurs).sort())) vals++; else pbs.push(['values', r.fen_sf]);
  if (a.fen === r.fen_sf) fens++; else pbs.push(['fen', a.fen, r.fen_sf]);
}
console.log(JSON.stringify({ positions: ref.length, meme_coup: coup, memes_candidats: cands, memes_valeurs: vals, meme_fen: fens, ecart_proba_max: +maxP.toExponential(2), ecart_proba_moyen: +(sommeP / nP).toExponential(2), ecart_wdl_max: +maxW.toExponential(2) }));
pbs.slice(0, 6).forEach(x => console.log(JSON.stringify(x).slice(0, 300)));
p.kill();
