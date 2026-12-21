// node test_horloge.mjs ref_horloge.json: contexte() (the 12 time-control inputs) against toby2.Toby2Net.side_inputs, partial clocks included
import fs from 'fs'; import { contexte } from './toby.mjs';
const ref = JSON.parse(fs.readFileSync(process.argv[2], 'utf8')); let m = 0, faux = 0;
for (const r of ref) {
  const [base, inc, clk, clko] = r.h;
  const side = Array.from(contexte(1800, 1800, r.cad, r.lieu, r.h.every(v => v === null) ? null : { base, inc, clk, clko }).extra.slice(24));
  const d = Math.max(...side.map((v, i) => Math.abs(v - r.side[i]))); m = Math.max(m, d); if (d > 1e-5) faux++;
}
console.log(JSON.stringify({ cas: ref.length, differents: faux, ecart_max: +m.toExponential(2) }));
