/*
 * Playing strength (Elo) from the moves, as in Siby: Toby 2's "level" head (toby2net/levelgen.py, GenService.move,
 * nets/toby2_level.pt, sha256 6e83ce50…) and the calibration nets/toby2_level_cal.json (Siby niveau.tcl: estimationNiveau,
 * posterieure, eaDepuisX). For each half-move: Toby 2's body at two fixed Elos (1600, 2400), then the head gives the
 * log-likelihood of the move played on the grid 1200..3000 (step 25); the half-moves of each side are summed.
 * Weights: toby2_level.f16.bin (the tensors in the order of FORMES, float16).
 */
import { Chess } from 'chessops/chess';
import { parseFen } from 'chessops/fen';
import { historique } from './toby.mjs';

export const ANCRES = [1600, 2400];
export const GRILLE = Array.from({ length: 73 }, (_, k) => 1200 + 25 * k);
const BINS = [0.0, 0.5, 2.0, 5.0, 10.0, 20.0, 40.0];
const CADS = ['classical', 'rapid', 'blitz'];
const FORMES = [['w.weight', [2, 12]], ['w.bias', [2]], ['u.0.weight', [256, 6144]], ['u.0.bias', [256]], ['u.1.weight', [256]], ['u.1.bias', [256]],
  ['u.3.weight', [65, 256]], ['u.3.bias', [65]], ['v.0.weight', [64, 12]], ['v.0.bias', [64]], ['v.2.weight', [64, 64]], ['v.2.bias', [64]],
  ['cx.0.weight', [64, 2048]], ['cx.0.bias', [64]], ['cx.1.weight', [64]], ['cx.1.bias', [64]], ['lm.0.weight', [128, 103]], ['lm.0.bias', [128]],
  ['lm.2.weight', [8, 128]], ['lm.2.bias', [8]], ['v2.0.weight', [32, 12]], ['v2.0.bias', [32]]];

// toby2_level_cal.json (model toby2-level-v1), with its display fields (ea_display)
export const CALIBRATION = {
  classical: {
    ea_tau: 1.5, ea_mean: 2084.961356466877, ea_sd: 341.9903909889273,
    ea_coef: [708.2080713695756, 0.5360232585403992, 0.6336544482356999, -0.18851306955340374, -0.4880373406562718],
    er_tau: 8, er_s: 1500, er_drift: [456.168791616093, -0.11572515731689009, -0.23525354487524455, -0.20765951509452932, -0.24425145646477184],
    sd_scale: 1.4583822998653964, ea_stretch: 1.15, ea_stretch_review: 1.2, ea_cap_high: 2500, ea_cap_low: 1600,
    ea_coef_review: [768.8276840687234, 0.49418744125971037, 0.8551816868753532, -0.4611398083056571, -0.6026011855611854],
  },
  rapidblitz: {
    ea_tau: 1, ea_mean: 2201.093123209169, ea_sd: 291.6331962028583,
    ea_coef: [479.13439526214574, 0.7300637429610999, 0.25973519708180326, -0.3009581908861722, -0.06886571787802676],
    er_tau: 4, er_s: 1500, er_drift: [138.9557990395904, -0.0020905545465838456, -0.021905074800530583, -0.34497040776062604, -0.36418903694912175],
    sd_scale: 1.5988553247752966, ea_stretch: 1.15, ea_stretch_review: 1.2, ea_cap_high: 2500, ea_cap_low: 1600,
    ea_coef_review: [641.7567981605038, 0.6269408701470269, 0.4599742437303197, -0.31818639753864525, -0.3594497763127197],
  },
};
const NOEUDS = [1800, 2200, 2500], BORNES = [1400, 2800];
export const MIN_COUPS = 10, PLAFOND = 2900, PLANCHER = 1400;
export const groupe = cad => (cad === 'classical' ? 'classical' : 'rapidblitz');
export const cadenceNiveau = cad => (CADS.includes(cad) ? cad : cad === 'bullet' ? 'blitz' : 'classical');

/* ---------- small helpers ---------- */
const rbf = E => Array.from({ length: 12 }, (_, k) => Math.exp(-(((E - (600 + k * 2300 / 11)) / 250) ** 2)));
function erf(x) { // Abramowitz-Stegun 7.1.26 (1.5e-7)
  const s = Math.sign(x); x = Math.abs(x);
  const t = 1 / (1 + 0.3275911 * x);
  return s * (1 - ((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * Math.exp(-x * x));
}
const gelu = x => 0.5 * x * (1 + erf(x / Math.SQRT2));
function lineaire(W, b, x, nOut, nIn, out = new Float32Array(nOut)) {
  for (let o = 0; o < nOut; o++) {
    let s = b[o];
    const r = o * nIn;
    for (let i = 0; i < nIn; i++) s += W[r + i] * x[i];
    out[o] = s;
  }
  return out;
}
function normeCouche(x, g, b) {
  const n = x.length;
  let m = 0; for (let i = 0; i < n; i++) m += x[i]; m /= n;
  let v = 0; for (let i = 0; i < n; i++) v += (x[i] - m) ** 2; v /= n;
  const d = 1 / Math.sqrt(v + 1e-5);
  for (let i = 0; i < n; i++) x[i] = (x[i] - m) * d * g[i] + b[i];
  return x;
}
function logSoftmax(a) {
  let m = -Infinity; for (const x of a) if (x > m) m = x;
  let s = 0; for (const x of a) s += Math.exp(x - m);
  const l = m + Math.log(s);
  return a.map(x => x - l);
}
function f16(h) {
  const s = h & 0x8000 ? -1 : 1, e = (h >> 10) & 31, f = h & 1023;
  if (e === 0) return s * f * 2 ** -24;
  if (e === 31) return f ? NaN : s * Infinity;
  return s * (1 + f / 1024) * 2 ** (e - 15);
}

/* ---------- ES (find_maia_blunders.expected_score), in % for the side to move ---------- */
const versCp = v => (Math.abs(v) >= 10000 ? (v > 0 ? 10000 : -10000) : Math.max(-2000, Math.min(2000, v)));
export function esPct(R, cp) {
  const x = (R * -0.00000274 + 0.00048) * cp;
  if (x > 700) return 0;
  return 100 * (0.5 + 0.5 * (2 / (1 + Math.exp(x)) - 1));
}
function binPerte(best, played) {
  if (best == null || played == null) return [-1, 0];
  let b = versCp(best);
  const p = versCp(played);
  b = Math.max(b, p);
  const eb = esPct(1500, b), perte = eb - esPct(1500, p);
  let k = 0;
  if (perte > 0) { k = 1; while (k < BINS.length && perte > BINS[k]) k++; }
  return [Math.min(k, BINS.length), eb / 100];
}

/* ---------- the head ---------- */
export function creerNiveau(octets) {
  const u16 = new Uint16Array(octets.buffer, octets.byteOffset, octets.byteLength >> 1);
  const P = {};
  let o = 0;
  for (const [nom, f] of FORMES) {
    const n = f.reduce((a, b) => a * b, 1);
    const t = new Float32Array(n);
    for (let i = 0; i < n; i++) t[i] = f16(u16[o + i]);
    P[nom] = t; o += n;
  }
  if (o !== u16.length) throw new Error('toby2_level: unexpected size');
  const rbfs = GRILLE.map(rbf);
  // terms that depend only on the Elo: anchor weights, v(E), v2(E)
  const wts = rbfs.map(r => { const z = lineaire(P['w.weight'], P['w.bias'], r, 2, 12); const m = Math.max(z[0], z[1]); const a = Math.exp(z[0] - m), b = Math.exp(z[1] - m); return [a / (a + b), b / (a + b)]; });
  const vs = rbfs.map(r => { const h = lineaire(P['v.0.weight'], P['v.0.bias'], r, 64, 12).map(gelu); return lineaire(P['v.2.weight'], P['v.2.bias'], h, 64, 64); });
  const v2s = rbfs.map(r => lineaire(P['v2.0.weight'], P['v2.0.bias'], r, 32, 12).map(gelu));

  /**
   * passes: for each anchor, { logp (L, log-softmax of Toby 2's masked policy), x (Float32Array 64×1024), sqf, sqt }
   * (toby.preparer at E = Eo = anchor, venue otb, then toby.tetes(prep, null)); j: index of the move played; cad; best / played: cp for the
   * side to move (Stockfish) or null; ply: half-moves since the start; distElo: Elo of the returned distribution (or null).
   * -> { courbe (73), coup (73), dist (L) or null }
   */
  function coup(passes, j, cad, best, played, ply, distElo) {
    const L = passes[0].logp.length, A = passes.length;
    // tokens of the from / to squares and mean of the 64 tokens, anchors concatenated (levelgen.student)
    const xm = new Float32Array(1024 * A);
    passes.forEach((p, a) => { for (let s = 0; s < 64; s++) for (let c = 0; c < 1024; c++) xm[a * 1024 + c] += p.x[s * 1024 + c] / 64; });
    const entree = new Float32Array(6144);
    const am = new Float32Array(L), um = [];
    const h = new Float32Array(256);
    for (let m = 0; m < L; m++) {
      passes.forEach((p, a) => {
        entree.set(p.x.subarray(p.sqf[m] * 1024, p.sqf[m] * 1024 + 1024), a * 1024);
        entree.set(p.x.subarray(p.sqt[m] * 1024, p.sqt[m] * 1024 + 1024), 1024 * A + a * 1024);
      });
      entree.set(xm, 2048 * A);
      lineaire(P['u.0.weight'], P['u.0.bias'], entree, 256, 6144, h);
      normeCouche(h, P['u.1.weight'], P['u.1.bias']);
      for (let i = 0; i < 256; i++) h[i] = gelu(h[i]);
      const r = lineaire(P['u.3.weight'], P['u.3.bias'], h, 65, 256);
      am[m] = r[0]; um.push(r.subarray(1));
    }
    const logitsA = k => {
      const out = new Array(L);
      for (let m = 0; m < L; m++) {
        let b = 0; for (let a = 0; a < A; a++) b += passes[a].logp[m] * wts[k][a];
        let d = 0; const u = um[m], v = vs[k]; for (let i = 0; i < 64; i++) d += u[i] * v[i];
        out[m] = b + am[m] + d;
      }
      return out;
    };
    const coupC = GRILLE.map((_, k) => logSoftmax(logitsA(k))[j]);
    let courbe = coupC;
    const [kb, esb] = binPerte(best, played);
    if (kb >= 0) {
      const lp0 = passes[0].logp;
      let ent = 0; for (const l of lp0) if (l > -Infinity) ent -= Math.exp(l) * l;
      const ctx = [esb, ply / 100, ...CADS.map(c => (c === cad ? 1 : 0)), Math.log(L), ent];
      const cx = normeCouche(lineaire(P['cx.0.weight'], P['cx.0.bias'], xm, 64, 1024 * A), P['cx.1.weight'], P['cx.1.bias']);
      const z = new Float32Array(103);
      z.set(cx, 0); z.set(ctx, 64);
      courbe = GRILLE.map((_, k) => {
        z.set(v2s[k], 71);
        const hh = lineaire(P['lm.0.weight'], P['lm.0.bias'], z, 128, 103).map(gelu);
        return coupC[k] + logSoftmax(Array.from(lineaire(P['lm.2.weight'], P['lm.2.bias'], hh, 8, 128)))[kb];
      });
    }
    let dist = null;
    if (distElo != null) {
      // the nearest grid point is enough (step 25)
      const k = Math.max(0, Math.min(72, Math.round((distElo - 1200) / 25)));
      dist = logSoftmax(logitsA(k)).map(Math.exp);
    }
    return { courbe, coup: coupC, dist };
  }
  return { coup };
}

/** The two body passes (anchors) for the position before the move. */
export async function passes(toby, fen, coups, cad) {
  return (await passesLot(toby, fen, [coups], cad))[0];
}
/** The passes for several positions of the same game (listeCoups: the moves played before each one), in a single body batch. */
export async function passesLot(toby, fen, listeCoups, cad) {
  const demandes = [];
  for (const coups of listeCoups) for (const a of ANCRES) demandes.push([fen, coups, a, a, cad, 'otb']);
  const preps = toby.preparerLot ? await toby.preparerLot(demandes) : await Promise.all(demandes.map(d => toby.preparer(...d)));
  const res = [];
  for (let i = 0; i < listeCoups.length; i++) {
    const r = [];
    for (let k = 0; k < ANCRES.length; k++) {
      const prep = preps[i * ANCRES.length + k];
      const t = await toby.tetes(prep, null);
      r.push({ logp: t.logp, x: prep.x.data, sqf: prep.sqf, sqt: prep.sqt, legal: prep.legal });
    }
    res.push(r);
  }
  return res;
}

/** Half-moves since the start (python-chess Board.ply()). */
export function ply(fen, coups) {
  const { pos } = historique(fen, coups);
  return 2 * (pos.fullmoves - 1) + (pos.turn === 'white' ? 0 : 1);
}

/* ---------- estimate (Siby, niveau.tcl) ---------- */
function posterieure(S, tau, mu, sd) {
  const L = GRILLE.map((e, k) => S[k] / tau - 0.5 * ((e - mu) / sd) ** 2);
  const m = Math.max(...L);
  let s = 0, s1 = 0, s2 = 0;
  GRILLE.forEach((e, k) => { const p = Math.exp(L[k] - m); s += p; s1 += p * e; s2 += p * e * e; });
  const x = s1 / s;
  return [x, Math.sqrt(Math.max(0, s2 / s - x * x))];
}
function base(r) {
  r = Math.min(Math.max(r, BORNES[0]), BORNES[1]);
  return [1, r, ...NOEUDS.map(k => Math.max(0, r - k))];
}
const produit = (a, b) => a.reduce((s, x, i) => s + x * b[i], 0);

/**
 * S: sum of one side's curves (73), n: half-moves counted, cad, R: the game's Elo (FIDE, over the board) or 0,
 * revue: true in a game review. -> { valeur, ecart, n, source: 'r' (with the Elo) | 'a' (moves only), texte } or null
 */
export function estimation(S, n, cad, R, revue = true) {
  if (!n) return null;
  const cal = CALIBRATION[groupe(cad)];
  let v, sd, source;
  if (R > 0) {
    const [m, sx] = posterieure(S, cal.er_tau, R, cal.er_s);
    v = m - produit(cal.er_drift, base(R));
    sd = cal.sd_scale * sx; source = 'r';
  } else {
    const [x, sx] = posterieure(S, cal.ea_tau, cal.ea_mean, cal.ea_sd);
    const c = revue ? cal.ea_coef_review : cal.ea_coef;
    const e = produit(c, base(x));
    const xb = Math.min(Math.max(x, BORNES[0]), BORNES[1]);
    let pente = c[1];
    NOEUDS.forEach((k, i) => { if (xb > k) pente += c[2 + i]; });
    const k = revue ? cal.ea_stretch_review : cal.ea_stretch;
    v = Math.min(Math.max(cal.ea_mean + k * (e - cal.ea_mean), BORNES[0]), BORNES[1]);
    sd = Math.abs(pente * k) * sx * cal.sd_scale; source = 'a';
  }
  let r = Math.round(v);
  if (source === 'a') {
    if (v < cal.ea_cap_high && r >= cal.ea_cap_high) r = cal.ea_cap_high - 1;
    if (v < cal.ea_cap_low && r >= cal.ea_cap_low) r = cal.ea_cap_low - 1;
  }
  let texte;
  if (source === 'a' && r >= cal.ea_cap_high) texte = cal.ea_cap_high + '+';
  else if (source === 'a' && r < cal.ea_cap_low) texte = 'under ' + cal.ea_cap_low;
  else if (r > PLAFOND) texte = PLAFOND + '+';
  else if (r < PLANCHER) texte = PLANCHER + '−';
  else texte = '≈ ' + r;
  return { valeur: r, ecart: Math.round(sd), n, source, texte };
}

export { Chess, parseFen };
