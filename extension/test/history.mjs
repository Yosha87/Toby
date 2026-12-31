// node test/history.mjs REF.json PLAYER.tsv   The JavaScript player history against toby_players.py (positions, dates, weights).
import { readFileSync } from 'node:fs';
import { Chess } from 'chessops/chess';
import { parseUci } from 'chessops/util';
import { History, parseDay, firstDay, nameKey, packOf, mix, findPlayer } from '../src/history.mjs';
const ref = JSON.parse(readFileSync(process.argv[2])), lines = readFileSync(process.argv[3], 'utf8').split('\n');
let t = Date.now(); const h = await History.read(lines); console.log(h.games, 'games read in', Date.now() - t, 'ms,', h.pos.size, 'positions');
let bad = 0, met = 0, worst = 0;
for (const [mv, day, c] of ref.q) {
  const p = Chess.default();
  for (const u of mv) { const m = parseUci(u); if (p.board.getRole(m.from) === 'king' && Math.abs(m.to - m.from) === 2) m.to = m.to > m.from ? m.from + 3 : m.from - 4; p.play(m); }
  const g = h.counts(p, firstDay(parseDay(day))) || {};
  if (Object.keys(g).sort().join() !== Object.keys(c).sort().join()) bad++;
  else for (const k in c) { met++; worst = Math.max(worst, Math.abs(c[k] - g[k])); }
}
console.log(ref.q.length, 'positions,', bad, 'different,', met, 'moves compared, largest difference', worst);
for (const [n, k, p] of ref.n) if (nameKey(n) !== k || packOf(n) !== p) { bad++; console.log('name', n, nameKey(n), k, packOf(n), p); }
mix(['a', 'b', 'c'], [-1, -1.2, -1.1], { b: 2.5 }).forEach((x, i) => { if (Math.abs(x - ref.mix[i]) > 1e-12) { bad++; console.log('mix'); } });
const pack = '@1\tDoe, John\t1\n20200101\tw\te2e4\n@2\tDoe, John\t1\n20200101\tw\td2d4\n@0\tRoe, Jane\t1\n20200101\tb\te2e4 e7e5';
const f = (n, id) => { const p = findPlayer(pack, n, id); return p ? p.id + p.lines.length : null; };
if (JSON.stringify([f('Doe, John'), f('John Doe', '2'), f('Doe, John', '9'), f('Roe, Jane'), f('Roe, Jane', '77'), f('Nobody')]) !== '[null,"21",null,"01","01",null]') { bad++; console.log('namesakes', [f('Doe, John'), f('John Doe', '2'), f('Doe, John', '9'), f('Roe, Jane'), f('Roe, Jane', '77'), f('Nobody')]); }
console.log(bad ? 'FAILED' : 'all the same'); process.exit(bad ? 1 : 0);
