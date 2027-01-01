// Which Elo, time control and venue Toby plays with, from what the Lichess page tells about the game.
//   Study or broadcast chapter: the PGN tags (WhiteElo, BlackElo, TimeControl, Site). Ratings are FIDE unless the game was played
//   on Lichess (Site tag), in which case they are Lichess ratings and are converted to their FIDE equivalent.
//   Finished Lichess game: the players' Lichess ratings, converted, and the game's speed.
//   Anything else (the free analysis board, a missing rating): the fixed Elo.

const SPEEDS = { ultraBullet: 'bullet', bullet: 'bullet', blitz: 'blitz', rapid: 'rapid', classical: 'classical', correspondence: 'classical' };

/** Time control of a PGN TimeControl tag.
 *  Games played on Lichess (onLichess) write seconds: "180+2", "15+0". Broadcasts write anything: seconds ("5400+30",
 *  "40/5400+30:1800+30"), minutes ("90+30", "15+10", "3+2"), or words ("15 mins + 10 sec increment", "90' + 30''",
 *  "G/90;+30", "90 minutos + 30 seg/mov"). A bare base under 180 is read as minutes there, as Siby does: no over-the-board
 *  game starts with less than 3 minutes written in seconds, while "90+30" and "3+2" are common. */
export function cadenceOf(tc, onLichess = false) {
  const g = timeOf(tc, onLichess);
  if (!g) return null;
  const { base, inc } = g, t = base + 40 * inc;
  if (onLichess) return t < 180 ? 'bullet' : t < 480 ? 'blitz' : t < 1500 ? 'rapid' : 'classical';   // (Lichess's own speeds)
  // Over the board: FIDE's limits, as in Siby and Toby's development games (minutes per player for 60 moves = base in minutes +
  // increment in seconds): blitz up to 10, rapid under 60, classical from 60; bullet under 3 minutes (base + 40 × increment < 180 s).
  if (t < 180) return 'bullet';
  const m = base / 60 + inc;
  return m <= 10 ? 'blitz' : m < 60 ? 'rapid' : 'classical';
}

/** Base time and increment (seconds) of a PGN TimeControl tag, or null. */
export function timeOf(tc, onLichess = false) {
  if (!tc) return null;
  const s = String(tc).trim().toLowerCase().replace(/[\u2019\u2032]/g, "'").replace(/''|\u2033/g, '"');
  let base = null, inc = 0;
  const g = /^g\s*\/\s*(\d+)(?:\s*[;,]\s*[+d]?\s*(\d+))?/.exec(s);
  const min = /(\d+)\s*(?:min(?:ute|uto)?s?\b\.?|m\b|'(?!'))/.exec(s);
  if (g) { base = 60 * +g[1]; inc = +(g[2] || 0); }
  else if (min) {
    base = 60 * +min[1];
    const sec = /(\d+)\s*(?:sec(?:ond)?s?\b|seg(?:undo)?s?\b|s\b|")/.exec(s.slice(min.index + min[0].length));
    inc = sec ? +sec[1] : 0;
  } else {
    const m = /^(?:\d+\/)?(\d+)(?:\s*\+\s*(\d+))?/.exec(s);
    if (!m) return null;
    base = +m[1]; inc = +(m[2] || 0);
    if (!onLichess && base < 180) base *= 60;
  }
  if (!(base > 0)) return null;
  return { base, inc };
}

/** The clocks at the position after `moves`, for Toby: { base, inc, clk, clko } in seconds (clk: the side to move), or null when one of them is
 *  unknown. The position is one of the line shown by the page (st.moves, then st.ahead) or, for the moves Toby looks into, one that leaves
 *  this line: the clocks of the last position of the line then. A move played by hand on the board has no clock: null. */
export function clocksFor(st, moves, whiteToMove) {
  const line = [...(st.moves || []), ...(st.ahead || [])], after = [...(st.clocks || []).slice(0, (st.moves || []).length + 1), ...(st.aheadClocks || [])];
  const tags = new Map(st.tags || []);
  const time = timeOf(tags.get('TimeControl'), /^https?:\/\/(www\.)?lichess\.org\/[A-Za-z0-9]{8}$/i.test((tags.get('Site') || '').trim())) || st.timeControl || {};
  let n = 0;
  while (n < moves.length && moves[n] === line[n]) n++;
  const at = i => (i <= 0 ? after[0] ?? time.base : after[i]) ?? null;
  const last = at(n), before = at(n - 1);   // the clock of the player who made the last move of the line, and the other one
  if (last === null || before === null) return null;
  const [clk, clko] = (moves.length - n) % 2 === 0 ? [before, last] : [last, before];
  return { base: time.base ?? null, inc: time.inc ?? null, clk, clko };
}

/** settings: { mode: 'fixed' | 'game', elo, tc: 'auto' | a time control }. Returns { E, Eo, cadence, detected (the game's own time control), tcFrom, venue, whiteElo, blackElo, note }, E being the side to move's Elo. */
export function playersFor(st, settings, whiteToMove, versFide, lieuDe) {
  const tags = new Map(st.tags || []);
  const fixed = Math.max(600, Math.min(3000, Math.round(+settings.elo) || 2000));
  let cadence = null, source = 'fide', white = null, black = null, from = '', tcFrom = '';
  if (st.tags) {
    const elo = k => { const v = parseInt(tags.get(k), 10); return v > 0 ? v : null; };
    white = elo('WhiteElo'); black = elo('BlackElo');
    // (a game played on Lichess: its 8-character URL, as in Siby; a study or a broadcast whose Site names lichess.org keeps FIDE)
    if (/^https?:\/\/(www\.)?lichess\.org\/[A-Za-z0-9]{8}$/i.test((tags.get('Site') || '').trim())) source = 'lichess';
    cadence = cadenceOf(tags.get('TimeControl'), source === 'lichess');
    if (cadence) tcFrom = 'the PGN TimeControl';
    from = 'the PGN tags';
  } else if (!st.synthetic && st.ratings) {
    white = st.ratings.white || null; black = st.ratings.black || null;
    cadence = SPEEDS[st.speed] || null;
    if (cadence) tcFrom = 'the game\u2019s Lichess speed';
    source = 'lichess';
    from = 'the players\u2019 Lichess ratings';
  }
  const detected = cadence || 'classical';   // (classical when the page does not tell)
  cadence = ['classical', 'rapid', 'blitz', 'bullet'].includes(settings.tc) ? settings.tc : detected;   // chosen by hand in the settings, or detected
  const venue = lieuDe(source, cadence);
  const conv = r => Math.round(versFide(r, source, cadence));
  let W, B, note;
  if (settings.mode === 'fixed') {
    W = B = fixed;
    note = `Both players ${fixed}, ${cadence}`;
  } else {
    W = white ? conv(white) : fixed;
    B = black ? conv(black) : fixed;
    const side = (name, raw, v) => raw ? `${name} ${v}` + (source === 'lichess' ? ` (Lichess ${raw})` : '') : `${name} ${v} (fixed Elo: no rating)`;
    note = `${side('White', white, W)}, ${side('Black', black, B)}, ${cadence}` + (white || black ? ` \u2014 from ${from}` : '');
  }
  return { E: whiteToMove ? W : B, Eo: whiteToMove ? B : W, cadence, detected, tcFrom, venue, whiteElo: W, blackElo: B, note,
           source, given: { white: !!white, black: !!black } };
}
