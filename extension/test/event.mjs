// The games of the same event (src/event.mjs, history.mjs) and the blitz correction (toby.mjs) against the engine; LIVE=tour,game,fideId,w|b: read from Lichess too.
// Usage: node test/event.mjs REF.json   (REF: written from the engine, see the development repository)
import { readFileSync } from 'node:fs';
import assert from 'node:assert/strict';
import { Chess } from 'chessops/chess';
import { parseUci } from 'chessops/util';
import { History, parseDay, firstDay, createPlayers } from '../src/history.mjs';
import { createEvent, firstMoves } from '../src/event.mjs';
import { gaffesBlitz } from '../src/toby.mjs';
const ref = JSON.parse(readFileSync(process.argv[2])), at = mv => { const p = Chess.default(); for (const u of mv) p.play(parseUci(u)); return p; };
const h = await History.read(ref.lines); assert.deepEqual([h.games, h.event], [ref.games, ref.event]);
for (const [mv, day, w, c] of ref.q) { const g = h.counts(at(mv), firstDay(parseDay(day)), w) || {}; assert.deepEqual(Object.keys(g).sort(), Object.keys(c).sort(), mv.join(' ')); for (const k in c) assert(Math.abs(c[k] - g[k]) < 1e-9, k); }
let worst = 0; for (const [M, lp, v, E, cad, n, y] of ref.B) gaffesBlitz(lp, M, Object.fromEntries(M.map((m, i) => [m, v[i]])), E, cad, n).forEach((x, i) => { worst = Math.max(worst, Math.abs(Math.exp(x) - Math.exp(y[i]))); });
assert(worst < 1e-6, 'blitz ' + worst); console.log(ref.q.length, 'counts and', ref.B.length, 'blitz positions as in the engine, largest difference', worst);

assert.equal(firstMoves('[Event "x"]\n[White "A (B)"]\n\n1. e4 {a} e5 $1 2. Nf3! (2. f4 exf4 (2... d5)) 2... Nc6 3. Bb5 a6 4. Ba4 Nf6 5. O-O Be7 1-0'), 'e2e4 e7e5 g1f3 b8c6 f1b5 a7a6 b5a4 g8f6 e1g1 f8e7');
assert.equal(firstMoves('[FEN "8/8/8/8/8/8/8/K1k5 w - - 0 1"]\n\n1. Ka2 *'), ''); assert.equal(firstMoves('*'), '');
// a fake Lichess: a blitz of four rounds on two sets of boards, after a rapid, before a play-off
const id = n => 'game' + String(n).padStart(4, '0'), rd = n => 'rnd0' + String(n).padStart(4, '0'), asked = []; let now = 0, most = 0, clock = 1e9, broken = '';
const PART = { blitz001: [21, 22, 24], boards02: [23], rapid001: [11, 12, 13], playoff1: [31], women001: [] };   // the player's games; round n starts at n, colour: white when odd
const fake = async p => { asked.push(p); most = Math.max(most, ++now); await new Promise(r => setTimeout(r, 3)); now--; if (broken) throw new Error(broken);
  let m = /^\/broadcast\/(\w+)\/players\/123$/.exec(p); if (m) { if (!PART[m[1]].length) throw new Error('HTTP 404'); return JSON.stringify({ games: PART[m[1]].map(n => ({ id: id(n), round: rd(n), color: n % 2 ? 'white' : 'black' })) }); }
  m = /^\/api\/broadcast\/(\w+)$/.exec(p); if (m) return JSON.stringify({ tour: { id: m[1] }, group: { tours: Object.keys(PART).map(id => ({ id })) }, rounds: (m[1] === 'women001' ? [20] : m[1] === 'boards02' ? [21, 22, 23, 24] : PART[m[1]]).map(n => ({ id: rd(n), startsAt: n })) });
  return `1. ${{ 11: 'a3', 13: 'b3', 21: 'c3', 23: 'd3', 12: 'e3', 22: 'f3' }[+p.match(/game(\d+)/)[1]]} *`; };
const load = createEvent(fake, () => clock), T = (game, white, fast) => ({ tour: 'blitz001', game: id(game), white, fast }), first = l => l.map(x => x.split('\t').slice(1).join(' '));
assert.deepEqual(first(await load(T(24, false, false), '123')), ['b f2f3 e']); assert.equal(asked.length, 2, 'classical: this broadcast only');
assert.deepEqual(first(await load(T(24, true, true), '123')), ['w a2a3 e', 'w b2b3 e', 'w c2c3 e', 'w d2d3 e'], 'the rapid, the other boards, in order'); assert(!asked.some(p => p === '/broadcast/playoff1/players/123'), 'a later part is not read');
let n = asked.length; await load(T(24, true, true), '123'); assert.equal(asked.length, n, 'nothing asked twice'); assert.equal(most, 1, 'one at a time');
assert.deepEqual(first(await load(T(21, true, true), '123')), ['w a2a3 e', 'w b2b3 e'], 'round 1 of the blitz: the rapid only'); assert.deepEqual(await load({ ...T(99, true, true) }, '123'), [], 'an unknown game');
n = asked.length; for (const bad of [[{ ...T(24, true, true), tour: '../x' }, '1'], [T(24, true, true), 'x'], [T(24, true, true), undefined]]) assert.deepEqual(await load(...bad), []); assert.equal(asked.length, n);
{ const l2 = createEvent(fake, () => clock); await assert.rejects(l2(T(24, true, true), '123', () => false), /left/); assert.equal(asked.length, n, 'left: nothing asked');
  broken = 'HTTP 429'; await assert.rejects(l2(T(24, true, true), '123'), /429/); broken = ''; n = asked.length; await assert.rejects(l2(T(24, true, true), '123'), /pause/); assert.equal(asked.length, n, 'a rest after 429'); clock += 91000; assert.equal((await l2(T(24, true, true), '123')).length, 4); }
// both together: past games first, the event's games when they arrive; an unknown player still gets them; leaving the game and coming back
for (const known of [true, false]) { let calls = 0, loads = 0; const look = createPlayers(async () => (loads++, known ? { lines: ref.lines.slice(0, 1) } : null), () => { calls++; }, createEvent(fake));
  const st = g => ({ tour: 'blitz001', chapterId: id(g), tags: [['White', 'Doe, John'], ['WhiteFideId', '123'], ['Date', '2026.12.28']] }), rest = () => new Promise(r => setTimeout(r, 300));
  look(st(24), at([]), 'blitz'); look(st(21), at([]), 'blitz'); await rest(); let c = look(st(21), at([]), 'blitz').counts; assert.deepEqual([c.a2a3, c.b2b3, c.d2d3], [10, 10, undefined]); assert.equal('e2e4' in c, known);
  look(st(24), at([]), 'blitz'); await rest(); c = look(st(24), at([]), 'blitz').counts; assert.deepEqual([c.a2a3, c.c2c3, c.d2d3], [10, 10, 10], 'back on the game left'); assert.equal(loads, 1, 'the past games are read once');
  look(st(23), at([]), 'classical'); await rest(); assert.equal(look(st(24), at([]), 'classical').counts?.c2c3 ?? 0, 0); await rest(); assert.equal(look(st(24), at([]), 'classical').counts.c2c3, 1, 'once in classical'); }
// the game on the board is in the files with a wrong, earlier date: never counted (castling as Lichess may write it); the player's other games are
{ const G = 'e2e4 e7e5 g1f3 b8c6 f1b5 a7a6 b5a4 g8f6 e1g1 f8e7 f1e1 b7b5', L = ['20251218\tw\t' + G, '20251218\tw\t' + G.replace('b7b5', 'd7d6'), '20240101\tw\te2e4 c7c5'], all = G.split(' ').map(u => (u === 'e1g1' ? 'e1h1' : u));
  const look = createPlayers(async () => ({ lines: L }), () => { }), st = (n, start) => ({ rootFen: start, moves: all.slice(0, n), ahead: all.slice(n), tags: [['White', 'Doe, John'], ['Date', '2025.12.29']] }); const S0 = 'rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1';
  const c = async n => { look(st(n, S0), at(all.slice(0, n))); await new Promise(r => setTimeout(r, 60)); return look(st(n, S0), at(all.slice(0, n)), 'blitz').counts; };
  assert(Math.abs((await c(0)).e2e4 - 0.5 ** (11 / 548) - 0.5 ** (728 / 548)) < 1e-9, 'one of the two'); assert(Math.abs((await c(8)).e1g1 - 0.5 ** (11 / 548)) < 1e-9, 'castling');
  const one = createPlayers(async () => ({ lines: L.slice(0, 1) }), () => { }); one(st(0, S0), at([])); await new Promise(r => setTimeout(r, 60)); assert.equal(one(st(0, S0), at([])).counts, null, 'itself only: nothing'); assert.equal(one(st(4, S0), at(all.slice(0, 4))).counts, null);
  assert(one({ ...st(0, S0), ahead: [] }, at([])).counts.e2e4 > 0.9, 'another game'); }
if (process.env.LIVE) { const [tour, game, f, white] = process.env.LIVE.split(','), t0 = Date.now(); let k = 0;
  const l = await createEvent(async p => { k++; const r = await fetch('https://lichess.org' + p); if (!r.ok) throw new Error('HTTP ' + r.status); return r.text(); })({ tour, game, white: white === 'w', fast: true }, f);
  console.log('Lichess:', l.length, 'earlier games,', k, 'requests,', Date.now() - t0, 'ms\n' + l.map(x => x.slice(0, 90)).join('\n')); }
console.log('all right');
