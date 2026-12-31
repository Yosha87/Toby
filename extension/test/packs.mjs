// node test/packs.mjs DIR   Real packs (DIR/dbe.gz…): the players are found, namesakes only by their FIDE id, and the time to read them.
import { readFileSync } from 'node:fs';
import { gunzipSync } from 'node:zlib';
import { findPlayer, packOf, History, parseDay, firstDay } from '../src/history.mjs';
import { Chess } from 'chessops/chess';
import { parseUci } from 'chessops/util';
let bad = 0;
const p = Chess.default(); p.play(parseUci('e2e4'));
for (const [name, id, games] of [['Carlsen, Magnus', '1503014', 2556], ['Magnus Carlsen', null, 2556], ['Iglesias, Yosha', '637823', 247], ['Gukesh D', '46616543', 1857], ['Vachier-Lagrave, Maxime', '623539', 2705],
  ['Novikov, Roman', '34119474', 8], ['Novikov, Roman', '24198498', 58], ['Novikov, Roman', null, null], ['Carlsen, Magnus', '999', null]]) {
  let t = Date.now(); const text = gunzipSync(readFileSync(`${process.argv[2]}/${packOf(name)}.gz`)).toString(), f = findPlayer(text, name, id), t1 = Date.now() - t;
  t = Date.now(); const h = f && await History.read(f.lines), t2 = Date.now() - t;
  const ok = (h ? h.games : null) === games; if (!ok) bad++;
  console.log(ok ? 'ok ' : 'BAD', name, id, h && h.games, f && f.name, `find ${t1} ms, read ${t2} ms`, h ? JSON.stringify(Object.entries(h.counts(p, firstDay(parseDay('2026.12.28'))) || {}).sort((a, b) => b[1] - a[1]).slice(0, 3).map(([u, n]) => u + ' ' + n.toFixed(1))) : '');
}
process.exit(bad ? 1 : 0);
