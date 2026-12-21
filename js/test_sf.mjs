// node test_sf.mjs STOCKFISH ref_sf.json
import fs from 'fs'; import { spawn } from 'child_process'; import { creerStockfish } from './stockfish_toby.mjs'; import { candidats } from './toby.mjs';
const [bin, refF] = process.argv.slice(2);
const p = spawn(bin); let tampon = ''; const abonnes = [];
p.stdout.on('data', d => { tampon += d; let i; while ((i = tampon.indexOf('\n')) >= 0) { const l = tampon.slice(0, i).trim(); tampon = tampon.slice(i + 1); abonnes.forEach(f => f(l)); } });
const sf = creerStockfish(c => p.stdin.write(c + '\n'), f => abonnes.push(f));
const ref = JSON.parse(fs.readFileSync(refF, 'utf8'));
let ok1 = 0, ok2 = 0, okc = 0; const pbs = [];
for (const r of ref) {
  const e = await sf.evaluer(r.fen, r.n);
  const same = JSON.stringify(Object.entries(e.valeurs).sort()) === JSON.stringify(Object.entries(r.base).sort()) && e.profondeur === r.profondeur;
  if (same) ok1++; else pbs.push(['pass1', r.fen, e.profondeur, r.profondeur]);
  const ext = r.candidats.length >= 2 ? await sf.etendre(r.fen, r.candidats) : {};
  if (JSON.stringify(Object.entries(ext).sort()) === JSON.stringify(Object.entries(r.ext).sort())) ok2++; else pbs.push(['pass2', r.fen, ext, r.ext]);
}
console.log(JSON.stringify({ positions: ref.length, passe1_identique: ok1, passe2_identique: ok2 }));
pbs.slice(0, 5).forEach(x => console.log(JSON.stringify(x).slice(0, 300)));
p.kill();
