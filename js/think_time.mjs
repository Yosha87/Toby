// Toby's "human" thinking time in games (Toby session, 17 December 2026): a mixture of "instant move" (premove, 0.2 s)
// + log-normal, fitted per time control on Lichess games from November 2026 (%clk to the second, censored likelihood).
// Validated on 30% held-out games: real means matched within ~5%. Without a guard, losses on time close to the real ones
// (bullet 24.4% / 26.0%, blitz 11.0 / 11.8, rapid 4.0 / 4.4); too many in classical (10.1 / 4.4): guard on by default in classical.
// sampleThinkTime(state, rng) -> seconds.
// state: { cadence: 'bullet'|'blitz'|'rapid'|'classical', base, inc (s), clock, oppClock (s, before the move), ply (0 = White's 1st move),
//   elo (FIDE equivalent), inCheck, nLegal, ptop (Toby's top-1 probability, 0-1), entropy (nats, Toby's final distribution, before temperature),
//   gapES (Expected Score points between Stockfish's 1st and 2nd moves at this Elo; 50 if there is only one legal move) }
export const THINK_MODEL = {
 "bullet": {"mu": {"1": -1.4573, "log_clk": 0.7908, "log_inc": -0.0658, "rel_clk": -0.0467, "opening": -2.0593, "move40": -0.9461, "elo": -0.0985, "ent": 0.0925, "ptop": -0.5125, "gap": 0.0469, "check": 0.7862, "log_legal": 0.2933, "share": -1.9841},
  "pi": {"1": -3.2786, "ptop": -0.6964, "log_clk": -3.8136, "forced": -0.0399, "check": -0.3017}, "sigma": 0.7419},
 "blitz": {"mu": {"1": -2.8581, "log_clk": 0.8192, "log_inc": -0.034, "rel_clk": -0.2151, "opening": -2.2652, "move40": -0.8468, "elo": -0.138, "ent": 0.6389, "ptop": 0.3501, "gap": 0.0951, "check": 0.874, "log_legal": 0.3721, "share": -2.4631},
  "pi": {"1": -2.355, "ptop": -0.2255, "log_clk": -1.9884, "forced": -0.0093, "check": -0.0575}, "sigma": 0.8948},
 "rapid": {"mu": {"1": -1.3674, "log_clk": 0.8617, "log_inc": -0.0897, "rel_clk": -0.0413, "opening": -2.1544, "move40": -1.1655, "elo": 0.0192, "ent": 0.2505, "ptop": -0.6643, "gap": 0.0574, "check": 0.6522, "log_legal": 0.3569, "share": -3.3192},
  "pi": {"1": 0.4979, "ptop": -5.39, "log_clk": -0.6981, "forced": -0.7774, "check": -2.5414}, "sigma": 0.9785},
 "classical": {"mu": {"1": 0.7157, "log_clk": 0.6408, "log_inc": -0.2134, "rel_clk": 0.0147, "opening": -2.2745, "move40": -1.4576, "elo": 0.1781, "ent": 0.2694, "ptop": -0.5994, "gap": 0.0391, "check": 0.607, "log_legal": 0.3282, "share": -3.9539},
  "pi": {"1": -2.2467, "ptop": -0.2762, "log_clk": -1.3779, "forced": -0.0185, "check": -0.197}, "sigma": 1.2228}
};
const INSTANT = 0.2;
function features(s) {
  const n = Math.floor(s.ply / 2) + 1, tot = s.base + 40 * s.inc;
  return {"1": 1, log_clk: Math.log1p(s.clock), log_inc: Math.log1p(s.inc),
    rel_clk: Math.max(-2, Math.min(2, Math.log((s.clock + 1) / (s.oppClock + 1)))), opening: Math.exp(-n / 6), move40: Math.min(n, 80) / 40,
    elo: (s.elo - 1500) / 500, ent: s.entropy, ptop: s.ptop, gap: Math.min(s.gapES, 30) / 10, check: s.inCheck ? 1 : 0,
    log_legal: Math.log(Math.max(s.nLegal, 1)), forced: s.nLegal === 1 ? 1 : 0, share: Math.min(s.clock / Math.max(tot, 1), 1.5)};
}
function gauss(rng) { let u = 0; while (u === 0) u = rng(); return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * rng()); }
export function sampleThinkTime(state, rng = Math.random, opts = {}) {
  const m = THINK_MODEL[state.cadence];
  if (!m) throw new Error("unknown cadence " + state.cadence);
  const f = features(state);
  let z = 0; for (const k in m.pi) z += m.pi[k] * f[k];
  let t;
  if (rng() < 1 / (1 + Math.exp(-z))) t = INSTANT;
  else { let mu = 0; for (const k in m.mu) mu += m.mu[k] * f[k]; t = Math.exp(mu + m.sigma * gauss(rng)); }
  const guard = opts.flagGuard !== undefined ? opts.flagGuard : state.cadence === "classical";
  if (guard) t = Math.min(t, Math.max(INSTANT, state.clock - 0.3));
  return t;
}
