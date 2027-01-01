// The clock in the extension against the engine: node test/clock.mjs REF.json (made by test/clock_ref.py), then the clocks read from the page's line.
import { readFileSync } from 'node:fs';
import { gaffes, decalerWdl, reseauLitPendule } from '../src/toby.mjs';
import { clocksFor, cadenceOf, timeOf } from '../src/players.mjs';
const ref = JSON.parse(readFileSync(process.argv[2])); let bad = 0, worst = 0, changed = 0;
const ok = (c, t) => { if (!c) { bad++; console.log('FAIL', t); } };
for (const [M, lp, v, E, cad, move, clk, inc, q, reads] of ref.L) {
  const r = gaffes(lp, M, v, E, cad, move, clk, inc); r.forEach((x, i) => { worst = Math.max(worst, Math.abs(x - q[i])); }); if (r !== lp) changed++;
  ok(reseauLitPendule(cad, E) === reads, 'network reads');
}
for (const [w, cad, clk, clko, inc, q] of ref.W) decalerWdl(w, cad, { clk, clko, inc }).forEach((x, i) => { worst = Math.max(worst, Math.abs(x - q[i])); });
console.log(`largest difference ${worst.toExponential(1)} (${changed} of ${ref.L.length} distributions changed)`); ok(worst < 1e-9, 'same numbers as the engine'); ok(changed > 100, 'the correction is used');
const st = { moves: ['e2e4', 'e7e5', 'g1f3'], ahead: ['b8c6', 'f1b5'], clocks: [null, 178, 175, 170], aheadClocks: [168, 165], tags: [['TimeControl', '180+2']] };
const c = (m, w, s = st) => { const x = clocksFor(s, m, w); return x && [x.clk, x.clko].join(' '); };
ok(c([], true) === '180 180', 'start'); ok(c(['e2e4'], false) === '180 178', 'after one move'); ok(c(st.moves, false) === '175 170', 'on the board');
ok(c([...st.moves, 'b8c6'], true) === '170 168', 'next move of the game'); ok(c([...st.moves, 'd7d6'], true) === '170 175', 'another move: the clocks of the position it leaves');
ok(c(st.moves, false, { ...st, clocks: [null, 178, 175, null] }) === null, 'a move played by hand'); ok(c(st.moves, false, { ...st, clocks: undefined }) === null, 'no clocks at all');
ok(c([], true, { ...st, tags: null, timeControl: { base: 60, inc: 0 } }) === '60 60', 'a Lichess game'); ok(cadenceOf('90+30') === 'classical' && timeOf('15 mins + 10 sec increment').inc === 10, 'time controls');
console.log(bad ? `${bad} FAILED` : 'all good'); process.exit(bad ? 1 : 0);
