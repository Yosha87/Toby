// Player history (a setting, on by default): Toby's prediction mixed with what the player to move already played in the same position, before
// the day of the game. The same rules as toby_players.py, the desktop Toby's option. Each player's past games come from Gaby
// (gaby.tribychess.org), in small packs on toby.tribychess.org: only the packs of the two players of the board are downloaded.
import { Chess } from 'chessops/chess';
import { makeBoardFen } from 'chessops/fen';
import { makeUci, parseUci } from 'chessops/util';

export const PACKS = 'https://toby.tribychess.org/players/v1/';
const PLIES = 40, YEARS = 10, HALF_LIFE = 548, WEIGHT = 1;
export const EVENT = 10;   // a game of the same event (event.mjs), rapid and faster; 1 in classical

/** 'Carlsen, Magnus' and 'Magnus Carlsen' -> 'carlsen magnus': accents removed, lower case, words sorted. */
export const nameKey = name => (String(name || '').normalize('NFKD').replace(/\p{M}/gu, '').toLowerCase().match(/[a-z0-9]+/g) || []).sort().join(' ');
/** Gaby tells namesakes apart with a final mark, 'Novikov, Roman (*2004)': the name without it. */
export const baseName = name => String(name || '').replace(/\s*\([^()]*\)\s*$/, '');
/** The pack that holds a player: FNV-1a of the key, 12 bits. */
export function packOf(name) {
  let h = 0x811c9dc5;
  for (const c of nameKey(name)) h = Math.imul(h ^ c.charCodeAt(0), 0x01000193) >>> 0;
  return (h & 4095).toString(16).padStart(3, '0');
}

/** '2019.05.17', '20190517', '2019.??.??' -> [year, month, day], 0 when unknown; null without a year. */
export function parseDay(s) {
  s = String(s || '').trim();
  const p = /[.\-/]/.test(s) ? s.split(/[.\-/]/) : [s.slice(0, 4), s.slice(4, 6), s.slice(6, 8)];
  const [y, m, d] = [0, 1, 2].map(i => (/^\d+$/.test(p[i] || '') ? +p[i] : 0));
  if (!(y > 1400 && y < 2200)) return null;
  const mm = m >= 1 && m <= 12 ? m : 0;
  return [y, mm, mm && d >= 1 && d <= new Date(Date.UTC(y, mm, 0)).getUTCDate() ? d : 0];
}
const ordinal = (y, m, d) => Math.round(Date.UTC(y, m - 1, d) / 864e5);
const lastDay = ([y, m, d]) => (d ? ordinal(y, m, d) : ordinal(y, (m || 12) + 1, 0));
export const firstDay = ([y, m, d]) => ordinal(y, m || 1, d || 1);

const posKey = pos => makeBoardFen(pos.board) + (pos.turn === 'white' ? ' w' : ' b');
// castling e1g1 -> chessops's king-takes-rook
function toMove(pos, u) {
  const m = parseUci(u);
  if (!m) return null;
  if (pos.board.getRole(m.from) === 'king' && Math.abs(m.to - m.from) === 2) m.to = m.to > m.from ? m.from + 3 : m.from - 4;
  return m;
}

/** The first moves of the line shown, as in the players' files (castling e1g1); null for a game not started from the normal position. */
export function firstPlies(rootFen, moves) {
  if (rootFen && !/^rnbqkbnr\/pppppppp\/8\/8\/8\/8\/PPPPPPPP\/RNBQKBNR w KQkq /.test(rootFen)) return null;
  const p = Chess.default(), out = [];
  for (const u of moves.slice(0, PLIES)) {
    const m = toMove(p, u);
    if (!m || !p.isLegal(m)) break;
    const r = p.board.getRole(m.from) === 'king' && p.board.get(m.to);
    out.push(r && r.color === p.turn ? makeUci({ from: m.from, to: m.to > m.from ? m.from + 2 : m.from - 2 }) : u);
    p.play(m);
  }
  return out;
}

/** One player's games ('YYYYMMDD<TAB>w|b<TAB>e2e4 e7e5 ...' lines; a 4th column `e`: a game of the same event, played before this one). `await History.read(lines)`: in slices, so that the page stays responsive. */
export class History {
  static async read(lines) {
    const h = new History(), it = h.index(lines);
    for (let t = Date.now(); !it.next().done;) if (Date.now() - t > 12) { await new Promise(ok => setTimeout(ok, 0)); t = Date.now(); }
    return h;
  }
  * index(lines) {
    let games = [];
    const event = new Set();
    for (const l of lines) {
      const t = l.split('\t');
      if (l[0] === '#' || t.length < 3 || (t[1] !== 'w' && t[1] !== 'b')) continue;
      const d = parseDay(t[0]), mv = t[2].split(' ').filter(Boolean).slice(0, PLIES), e = (t[3] || '').trim() === 'e';
      if (e) event.add(t[1] + mv.join(' '));
      if (d || e) games.push({ mv, white: t[1] === 'w', day: e ? null : lastDay(d), s: mv.join(' ') });
    }
    if (event.size) games = games.filter(g => g.day === null || !event.has((g.white ? 'w' : 'b') + g.s));   // (the same game may also be among the past games: counted once)
    this.games = games.length;
    this.event = games.filter(g => g.day === null).length;
    this.pos = new Map();
    this.same = new Map();   // colour + first moves -> days of the games that went so
    for (const g of games) if (g.day !== null) { const k = (g.white ? 'w' : 'b') + g.s; if (!this.same.has(k)) this.same.set(k, []); this.same.get(k).push(g.day); }
    games.sort((a, b) => (a.s < b.s ? -1 : a.s > b.s ? 1 : 0));
    const stack = [Chess.default()], keys = [posKey(stack[0])], path = [];   // sorted games share their first moves: few to replay
    for (const g of games) {
      let j = 0;
      while (j < path.length && j < g.mv.length && path[j] === g.mv[j]) j++;
      path.length = j; stack.length = keys.length = j + 1;
      for (const u of g.mv.slice(j)) {
        const p = stack[stack.length - 1].clone(), m = toMove(p, u);
        if (!m || !p.isLegal(m)) break;
        p.play(m);
        path.push(u); stack.push(p); keys.push(posKey(p));
      }
      for (let i = g.white ? 0 : 1; i < path.length; i += 2) {
        let q = this.pos.get(keys[i]);
        if (!q) this.pos.set(keys[i], q = {});
        (q[path[i]] = q[path[i]] || []).push(g.day);
      }
      yield;
    }
  }
  /** { move: weighted games } for the side to move, from the games before `today` (ordinal); event: weight of a game of the same event;
   *  shown: { line: the first moves of the game on the board, n: how many are played }: the game itself may be in the files, sometimes with a
   *  wrong date, and is never counted. null: position not met. */
  counts(pos, today, event = EVENT, shown = null) {
    const res = {}; let some = false;
    const own = shown && shown.line.length >= 10 && this.same.get((pos.turn === 'white' ? 'w' : 'b') + shown.line.join(' ')), next = own && shown.line[shown.n];
    for (let [u, days] of Object.entries(this.pos.get(posKey(pos)) || {})) {
      let w = 0;
      if (own && u === next) { days = days.slice(); for (const d of own) { const i = days.indexOf(d); if (i >= 0) days.splice(i, 1); } }
      for (const d of days) if (d === null) w += event; else if (d < today && today - d <= 365.25 * YEARS) w += 0.5 ** ((today - d) / HALF_LIFE);
      if (w > 0) { res[u] = w; some = true; }
    }
    return some ? res : null;
  }
}

/** Toby's log-probabilities (same order as legal) mixed with the counts. */
export function mix(legal, logp, counts) {
  if (!counts) return logp;
  const c = legal.map(u => counts[u] || 0), n = c.reduce((a, b) => a + b, 0);
  return n > 0 ? logp.map((l, i) => Math.log(Math.max((c[i] + WEIGHT * Math.exp(l)) / (n + WEIGHT), 1e-12))) : logp;
}

/** One player's games in a pack ('@<FIDE id><TAB><name><TAB><games>', then the lines), or in a pack followed by its recent games: a player's
 *  blocks are put together. The FIDE id decides when the page gives one; else the name, only when a single player has it. null: not found. */
export function findPlayer(text, name, fideId) {
  const k = nameKey(name), same = new Map();
  for (const b of ('\n' + text).split('\n@').slice(1)) {
    const e = b.indexOf('\n'), [id, n] = (e < 0 ? b : b.slice(0, e)).split('\t');
    if (nameKey(baseName(n)) !== k) continue;
    const who = id === '0' ? n : id, lines = e < 0 ? [] : b.slice(e + 1).split('\n').filter(Boolean), p = same.get(who);
    if (p) { p.name = n; p.lines.push(...lines); } else same.set(who, { id, name: n, lines });
  }
  const all = [...same.values()];
  if (fideId) { const p = same.get(String(fideId)); if (p) return p; if (all.some(p => p.id !== '0')) return null; }
  return all.length === 1 ? all[0] : null;
}

/** The day of a broadcast round from its start (ms), for a game without a date: the earliest day it can be anywhere (UTC-12), so that no
 *  game of the day itself is counted. */
export function roundDay(ms) {
  return typeof ms === 'number' && ms > 0 ? parseDay(new Date(ms - 12 * 36e5).toISOString().slice(0, 10).replace(/-/g, '.')) : null;
}

/** The two players of the board, loaded once each. load(name, FIDE id): their games (packs.mjs, in the extension's own page); onChange: called
 *  when a player has arrived; event({ tour, game, white, fast }, FIDE id, wanted): his games of the same event (event.mjs), added when they arrive. */
export function createPlayers(load, onChange, event = null) {
  const known = new Map();   // 'name|id|game' -> { state: 'loading' | 'ready' | 'unknown' | 'error', name, h, event: '' | 'asking' | 'done' | 'error' }
  const files = new Map();   // 'name|id' -> the player's past games, kept from one game to the next
  let shown = '', line = {};   // the game on the board; its first moves
  const keep = (m, k, v) => { m.set(k, v); if (m.size > 12) m.delete(m.keys().next().value); return v; };
  function past(name, id) {
    const k = nameKey(name) + '|' + (id || '');
    if (files.has(k)) return files.get(k);
    const f = keep(files, k, load(name, id));
    f.catch(() => files.delete(k));
    return f;
  }
  function player(name, id, round) {
    if (!nameKey(name)) return null;
    const k = nameKey(name) + '|' + (id || '') + '|' + (round ? round.tour + round.game + round.white + round.fast : '');
    let p = known.get(k);
    if (!p || (p.state === 'error' && Date.now() - p.at > 60000)) {
      const q = p = keep(known, k, { state: 'loading', name, h: null, at: Date.now(), event: '' });
      q.past = past(name, id).then(async f => {
        if (f) { q.h = await History.read(f.lines); q.state = 'ready'; } else q.state = 'unknown';
        return f ? f.lines : [];
      }).catch(() => { q.state = 'error'; return []; });
      q.past.finally(onChange);
    }
    if (event && round && id && (p.event === '' || (p.event === 'error' && Date.now() - p.asked > 60000))) askEvent(p, id, round);
    return p;
  }
  async function askEvent(p, id, round) {
    p.event = 'asking'; p.asked = Date.now();
    try {
      const e = await event(round, id, () => shown === round.game), a = await p.past;
      if (e.length) { p.h = await History.read(a.concat(e)); if (p.state !== 'ready') p.state = 'ready'; }
      p.event = 'done';
      if (e.length) onChange();
    } catch (err) {
      p.event = err.message === 'left' ? '' : 'error';
      if (!p.event && shown === round.game) askEvent(p, id, round);   // (a request shared with the game just left: asked again for this one)
    }
  }
  /** st: the page's state; cadence: a game of the same event counts more when time is short; moves: the ones played to reach `pos`. -> { counts, white, black, date } for the position
   *  `pos`; null when the page gives no names (or no date). */
  return function look(st, pos, cadence = 'classical', moves = st.moves || []) {
    if (!st.tags) return null;
    const t = new Map(st.tags), date = parseDay(t.get('Date')) || parseDay(t.get('UTCDate')) || roundDay(st.roundStart);
    const round = white => (st.tour && st.chapterId ? { tour: st.tour, game: st.chapterId, white, fast: cadence !== 'classical' } : null);
    shown = st.chapterId || '';
    const white = player(t.get('White'), t.get('WhiteFideId'), round(true)), black = player(t.get('Black'), t.get('BlackFideId'), round(false));
    const me = pos.turn === 'white' ? white : black, all = (st.moves || []).concat(st.ahead || []), k = all.join(' ');
    if (k !== line.k) line = { k, line: firstPlies(st.rootFen, all) };
    const mine = line.line && moves.every((u, i) => u === all[i]) ? { line: line.line, n: moves.length } : null;
    return { white, black, date, counts: date && me && me.h ? me.h.counts(pos, firstDay(date), cadence === 'classical' ? 1 : EVENT, mine) : null };
  };
}
