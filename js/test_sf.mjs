// node test_sf.mjs STOCKFISH ref_sf.json
import fs from 'fs'; import { spawn } from 'child_process'; import { creerStockfish } from './stockfish_toby.mjs'; import { RECETTE } from './toby.mjs';
const [bin, refF] = process.argv.slice(2);
const p = spawn(bin); let tampon = ''; const abonnes = [];
p.stdout.on('data', d => { tampon += d; let i; while ((i = tampon.indexOf('\n')) >= 0) { const l = tampon.slice(0, i).trim(); tampon = tampon.slice(i + 1); abonnes.forEach(f => f(l)); } });
const sf = creerStockfish(c => p.stdin.write(c + '\n'), f => abonnes.push(f));
const ref = JSON.parse(fs.readFileSync(refF, 'utf8'));
const pareil = (a, b) => JSON.stringify(Object.entries(a).sort()) === JSON.stringify(Object.entries(b).sort());
const ok = [0, 0, 0], pbs = [];
for (const r of ref) {   // the three searches of analyser(), hash kept (r.libres in rank order, r.candidats in search order)
  const t = r.fen.split(' '); if (+t[4] < 40) t[4] = '0';
  const fen = t.join(' ');
  const e = await sf.evaluer(fen, r.n, RECETTE.tous);
  if (pareil(e.valeurs, r.first) && e.profondeur === r.profondeur) ok[0]++; else pbs.push(['first', r.fen, e.profondeur, r.profondeur]);
  const l = r.n >= 2 ? Object.fromEntries((await sf.lignes(fen, RECETTE.libre, Math.min(3, r.n), true)).map(x => [x.uci, x.cp])) : {};
  if (JSON.stringify(l) === JSON.stringify(r.libres)) ok[1]++; else pbs.push(['free', r.fen, l, r.libres]);
  const ext = r.candidats.length >= 2 ? await sf.etendre(fen, r.candidats, RECETTE.approfondi, true) : {};
  if (pareil(ext, r.ext)) ok[2]++; else pbs.push(['deepened', r.fen, ext, r.ext]);
}
console.log(JSON.stringify({ positions: ref.length, tous_identique: ok[0], libre_identique: ok[1], approfondi_identique: ok[2] }));
pbs.slice(0, 5).forEach(x => console.log(JSON.stringify(x).slice(0, 300)));
p.kill();
