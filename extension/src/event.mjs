// The games a player has already played in the broadcast on the page, before the game on the board (earlier rounds). They say a lot in rapid and
// blitz: the opening played this morning is often played again. Lichess itself gives them: the player's games in this broadcast (a small list, in
// the order played), then one small PGN per game. In rapid and blitz, also the other parts of the same event (the rapid before the blitz, the
// other boards), by the time of their rounds. Asked only when the players are taken into account, one request at a time, only the games where the
// player had the same colour; everything is kept while the page is open; a game no longer on the board is not asked any more.
import { Chess } from 'chessops/chess';
import { parseSan } from 'chessops/san';
import { makeUci } from 'chessops/util';

const PLIES = 40, MOST = 15, PARTS = 12;   // (half-moves read in a game; games of a player, the latest; other parts of the event)
const ID = /^\w{8}$/, FIDE = /^\d{1,10}$/;

/** The first moves of a PGN, 'e2e4 e7e5 ...' (castling e1g1); '' for a game that does not start from the normal position. */
export function firstMoves(pgn) {
  if (/^\[(FEN|SetUp) /m.test(pgn) || /^\[Variant "(?!Standard")/m.test(pgn)) return '';
  const text = pgn.replace(/^\[.*$/gm, '').replace(/\{[^}]*\}/g, ' ').replace(/\$\d+/g, ' ').replace(/\d+\.+/g, ' ');
  let t = text, u = null;
  while (t !== u) { u = t; t = t.replace(/\([^()]*\)/g, ' '); }
  const pos = Chess.default(), out = [];
  for (const w of t.split(/\s+/)) {
    if (!w || out.length >= PLIES) continue;
    if (/^(1-0|0-1|1\/2-1\/2|\*)$/.test(w)) break;
    const m = parseSan(pos, w.replace(/[?!]+$/, ''));
    if (!m) break;
    const king = pos.board.getRole(m.from) === 'king', rook = king && pos.board.get(m.to);
    const s = rook && rook.color === pos.turn ? { from: m.from, to: m.to > m.from ? m.from + 2 : m.from - 2 } : m;   // (chessops: the king takes its rook)
    out.push(makeUci(s));
    pos.play(m);
  }
  return out.join(' ');
}

/** ask(path): a text of lichess.org. -> load({ tour, game, white, fast }, fideId, wanted): the lines of history.mjs, marked `e`; wanted(): is the
 *  game still on the board? */
export function createEvent(ask, now = Date.now) {
  const lists = new Map(), tours = new Map(), games = new Map();
  let last = Promise.resolve(), pause = 0;
  const inTurn = (path, wanted) => (last = last.catch(() => { }).then(() => {   // (Lichess: one request at a time, and a minute's rest when it says so)
    if (!wanted()) throw new Error('left');
    if (now() < pause) throw new Error('pause');
    return ask(path).catch(e => { if (/429/.test(e.message)) pause = now() + 90000; throw e; });
  }));
  const once = (m, k, f) => { if (!m.has(k)) { const p = f(); m.set(k, p); p.catch(() => m.delete(k)); } return m.get(k); };
  const none = v => e => { if (/404/.test(e.message)) return v; throw e; };
  return async function load({ tour, game, white, fast }, fideId, wanted = () => true) {
    if (!ID.test(tour || '') || !ID.test(game || '') || !FIDE.test(fideId || '')) return [];
    const list = t => once(lists, t + fideId, () => inTurn(`/broadcast/${t}/players/${fideId}`, wanted).then(x => JSON.parse(x).games || []).catch(none([])));   // (404: not a player of this part)
    const about = t => once(tours, t, () => inTurn(`/api/broadcast/${t}`, wanted).then(x => {
      const j = JSON.parse(x), at = new Map((j.rounds || []).map(r => [r.id, r.startsAt || r.finishedAt || null])), times = [...at.values()].filter(Boolean);
      return { at, first: Math.min(...times), parts: ((j.group && j.group.tours) || []).map(p => p.id).filter(p => ID.test(p) && p !== t) };
    }));
    let l = await list(tour);
    if (!l.some(g => g.id === game)) { lists.delete(tour + fideId); l = await list(tour); }   // (a new round since)
    const n = l.findIndex(g => g.id === game);
    if (n < 0) return [];   // (not in the list: nobody knows which games came before)
    let before = l.slice(0, n);
    if (fast) {
      const here = await about(tour), start = here.at.get(l[n].round), others = [];
      if (start) for (const p of here.parts.slice(0, PARTS)) {
        const a = await about(p);
        if (!(a.first < start)) continue;   // (a later part)
        others.push(...(await list(p)).filter(g => a.at.get(g.round) && a.at.get(g.round) < start).map(g => [a.at.get(g.round), g]));
      }
      before = others.concat(before.map(g => [here.at.get(g.round) || start || 0, g])).sort((a, b) => a[0] - b[0]).map(x => x[1]);   // (by time: only the latest are kept)
    }
    before = before.filter(g => ID.test(g.id) && ID.test(g.round) && g.color === (white ? 'white' : 'black')).slice(-MOST);
    const pgn = g => once(games, g.id, () => inTurn(`/api/study/${g.round}/${g.id}.pgn?clocks=false&comments=false&variations=false`, wanted).then(firstMoves).catch(none('')));
    const mv = await Promise.all(before.map(pgn));
    return mv.flatMap(m => (m ? [`0\t${white ? 'w' : 'b'}\t${m}\te`] : []));
  };
}
