/* Toby 2 Standard in JavaScript: port of toby2.py / toby2net (Yosha87/Toby repository, AGPL v3; network B: modified Leela BT4, GPL v3).
   See PORTING.md. This module depends only on chessops and on an `ort` object (onnxruntime-web in the browser, onnxruntime-node
   for the tests) passed to creerToby. */
import { Chess } from 'chessops/chess';
import { parseFen, makeFen } from 'chessops/fen';
import { parseUci, makeSquare, opposite } from 'chessops/util';
import { pawnAttacks } from 'chessops/attacks';
import { mix } from './history.mjs';

const ALL = (1n << 64n) - 1n;
const NV = 4352, NF = 7;
export const CADENCES = ['bullet', 'blitz', 'rapid', 'classical'];
export const LIEUX = ['online', 'otb'];

// ------------------------------------------------------------------------------------------- bitboards (BigInt, a1 = bit 0)
const bb = s => (BigInt(s.hi >>> 0) << 32n) | BigInt(s.lo >>> 0);
function revBytes(v) {   // vertical mirror (ranks reversed)
  let r = 0n;
  for (let i = 0n; i < 8n; i++) r |= ((v >> (8n * i)) & 0xffn) << (8n * (7n - i));
  return r;
}

// ------------------------------------------------------------------------------------------- history in lc0 format (leela_torch.lc0_history)
function vuDuTrait(pos, ep) {
  const noir = pos.turn === 'black';
  const f = noir ? revBytes : v => v;
  const b = pos.board, nous = pos.turn, eux = opposite(nous);
  const cr = pos.castles.castlingRights;
  const wq = cr.has(0), wk = cr.has(7), bq = cr.has(56), bk = cr.has(63);
  const p = {
    ours: f(bb(b[nous])), theirs: f(bb(b[eux])), pawns: f(bb(b.pawn)), knights: f(bb(b.knight)), bishops: f(bb(b.bishop)),
    rooks: f(bb(b.rook)), queens: f(bb(b.queen)), kings: f(bb(b.king)),
    castle: noir ? [bq, bk, wq, wk] : [wq, wk, bq, bk], ep, r50: pos.halfmoves, black: noir,
  };
  p.key = [p.ours, p.theirs, p.pawns, p.knights, p.bishops, p.rooks, p.queens, p.kings, p.castle.join(), ep, noir].join('|');
  return p;
}

/** fen: starting position; coups: UCI moves played from it. -> { hist, pos } (pos = chessops object of the current position). */
export function historique(fen, coups) {
  const pos = Chess.fromSetup(parseFen(fen).unwrap()).unwrap();
  let ep0 = null;
  if (pos.epSquare !== undefined && coupsLegaux(pos).some(u => u.slice(2, 4) === makeSquare(pos.epSquare) && pos.board.getRole(parseUci(u).from) === 'pawn')) ep0 = pos.epSquare & 7;
  const hist = [Object.assign(vuDuTrait(pos, ep0), { reps: 0 })];
  for (const u of coups) {
    const m = versChessops(pos, u);
    const double = pos.board.getRole(m.from) === 'pawn' && Math.abs(m.to - m.from) === 16;
    pos.play(m);
    let ep = null;
    if (double) {
      const sq = (m.from + m.to) >> 1;
      const att = pawnAttacks(opposite(pos.turn), sq).intersect(pos.board.pawn).intersect(pos.board[pos.turn]);
      if (!att.isEmpty()) ep = m.to & 7;
    }
    const p = vuDuTrait(pos, ep);
    let reps = 0;
    if (p.r50 >= 4) {
      for (let k = hist.length - 4; k >= 0; k -= 2) {
        const q = hist[k];
        if (q.key === p.key) { reps = 1 + q.reps; break; }
        if (q.r50 < 2) break;
      }
    }
    p.reps = reps;
    hist.push(p);
  }
  return { hist, pos };
}

// Castling: Toby (python-chess) writes e1g1 / e1c1; chessops moves the king onto the rook.
function versChessops(pos, u) {
  const m = parseUci(u);
  if (pos.board.getRole(m.from) === 'king' && Math.abs(m.to - m.from) === 2 && (m.from === 4 || m.from === 60)) {
    return { from: m.from, to: m.to > m.from ? m.from + 3 : m.from - 4 };
  }
  return m;
}
export function coupsLegaux(pos) {
  const out = [];
  for (const [from, dests] of pos.allDests()) {
    const role = pos.board.getRole(from);
    for (const to of dests) {
      let t = to;
      if (role === 'king' && pos.board[pos.turn].has(to) && pos.board.rook.has(to)) t = to > from ? from + 2 : from - 2;   // castling
      const base = makeSquare(from) + makeSquare(t);
      if (role === 'pawn' && (to >> 3 === 7 || to >> 3 === 0)) for (const p of 'qrbn') out.push(base + p);
      else out.push(base);
    }
  }
  return out;
}
export function jouer(pos, u) { pos.play(versChessops(pos, u)); }

// ------------------------------------------------------------------------------------------- 112 planes (lc0_planes + planes_tensor, format 1)
export function plans(hist) {
  const m = new Array(109).fill(0n);
  const cur = hist[hist.length - 1];
  for (let k = 0; k < 4; k++) if (cur.castle[k]) m[104 + k] = ALL;
  if (cur.black) m[108] = ALL;
  const n = hist.length - 1;
  for (let i = 0, idx = n; i < 8 && idx >= 0; i++, idx--) {
    const p = hist[idx];
    const meme = p.black === cur.black;
    const mir = meme ? v => v : revBytes;
    const ours = mir(meme ? p.ours : p.theirs), theirs = mir(meme ? p.theirs : p.ours);
    const pcs = [p.pawns, p.knights, p.bishops, p.rooks, p.queens, p.kings].map(mir);
    for (let k = 0; k < 6; k++) { m[i * 13 + k] = ours & pcs[k]; m[i * 13 + 6 + k] = theirs & pcs[k]; }
    if (p.reps >= 1) m[i * 13 + 12] = ALL;
  }
  const out = new Float32Array(112 * 64);
  for (let pl = 0; pl < 109; pl++) {
    const v = m[pl];
    if (!v) continue;
    for (let s = 0; s < 64; s++) if ((v >> BigInt(s)) & 1n) out[pl * 64 + s] = 1;
  }
  out.fill(cur.r50, 109 * 64, 110 * 64);
  out.fill(1, 111 * 64, 112 * 64);
  return out;
}

// ------------------------------------------------------------------------------------------- vocabulary (side to move) and policy grid (t = 0)
const COL = 'abcdefgh';
function vidx(u, blanc) {
  if (!blanc) u = u[0] + (9 - +u[1]) + u[2] + (9 - +u[3]) + u.slice(4);
  const f = COL.indexOf(u[0]) + 8 * (+u[1] - 1), t = COL.indexOf(u[2]) + 8 * (+u[3] - 1);
  if (u.length === 5) {
    if (u[1] !== '7' || u[3] !== '8') return -1;
    return 4096 + (COL.indexOf(u[0]) * 8 + COL.indexOf(u[2])) * 4 + 'qrbn'.indexOf(u[4]);
  }
  return f * 64 + t;
}
function grille(mi, roiE1) {
  if (mi < 4096) {
    if (roiE1 && mi === 4 * 64 + 6) return 4 * 64 + 7;
    if (roiE1 && mi === 4 * 64 + 2) return 4 * 64 + 0;
    return mi;
  }
  const j = mi - 4096, ff = j >> 5, tf = (j >> 2) & 7, p = j & 3;
  return p === 3 ? (48 + ff) * 64 + (56 + tf) : 4096 + ff * 24 + tf * 3 + p;
}
const cases = mi => mi < 4096 ? [mi >> 6, mi & 63] : [48 + ((mi - 4096) >> 5), 56 + (((mi - 4096) & 31) >> 2)];

// ------------------------------------------------------------------------------------------- context: Elo and time control (model.rating_rbf, encode.side_inputs)
const rbf = E => Array.from({ length: 12 }, (_, k) => Math.exp(-(((E - (600 + k * 2300 / 11)) / 250) ** 2)));
/* clock (optional, games against Toby): { base, inc, clk, clko } in seconds, clk = clock of the side to move; any value may be
   missing (null / undefined = unknown), as in encode.side_inputs: [clocks known, f(base), g(inc), f(clk), f(clko),
   clk / base (at most 2)], × 10. The clocks count only if both are known. */
const fH = s => Math.log1p(Math.max(0, s) / 60) / Math.log(121);
const connu = v => v !== null && v !== undefined && !Number.isNaN(v);
export function contexte(E, Eo, cadence = 'classical', lieu = 'otb', horloge = null) {
  const side = new Array(12).fill(0);
  if (horloge) {
    const { base, inc, clk, clko } = horloge;
    const pendules = connu(clk) && connu(clko);
    if (pendules) { side[0] = 10; side[3] = 10 * fH(clk); side[4] = 10 * fH(clko); }
    if (connu(base)) side[1] = 10 * fH(base);
    if (connu(inc)) side[2] = 10 * Math.log1p(inc) / Math.log(61);
    if (pendules && connu(base)) side[5] = 10 * Math.min(2, clk / Math.max(1, base));
  }
  side[6 + CADENCES.indexOf(cadence)] = 10;
  side[10 + LIEUX.indexOf(lieu)] = 10;
  const rr = [...rbf(E), ...rbf(Eo)];
  return { rr, extra: Float32Array.from([...rr, ...side]) };
}

// ------------------------------------------------------------------------------------------- Stockfish values -> head inputs (model.value_features, option C)
export function scoreAttendu(E, cp) {   // Expected Score ES(R, E), as a fraction (0-1)
  const c = Math.abs(cp) < 9000 ? Math.max(-2000, Math.min(2000, cp)) : cp;
  return 0.5 + 0.5 * (2 / (1 + Math.exp((E * -0.00000274 + 0.00048) * c)) - 1);
}
function entreesValeurs(legal, valeurs, E) {
  const L = legal.length, feats = new Float32Array(L * NF), summ = new Float32Array(6);
  summ[5] = 1;
  if (!valeurs) return { feats, summ };
  const es = legal.map(u => scoreAttendu(E, valeurs[u]));
  const tri = [...es].sort((a, b) => b - a);
  const meilleur = Math.max(0, tri[0]);
  for (let i = 0; i < L; i++) { feats[i * NF] = es[i]; feats[i * NF + 1] = meilleur; feats[i * NF + 2] = 1; }
  summ[0] = meilleur; summ[1] = tri.length > 1 && tri[1] >= 0 ? tri[0] - tri[1] : 0; summ[2] = 1;
  return { feats, summ };
}

// ------------------------------------------------------------------------------------------- blunder penalty (toby2.blunder_penalty, "knots" form)
function pentes(x, y) {
  const n = x.length, h = [], m = [], d = new Array(n).fill(0);
  for (let k = 0; k < n - 1; k++) { h.push(x[k + 1] - x[k]); m.push((y[k + 1] - y[k]) / h[k]); }
  if (n === 2) return d.fill(m[0]);
  for (let k = 1; k < n - 1; k++) if (m[k - 1] * m[k] > 0) {
    const w1 = 2 * h[k] + h[k - 1], w2 = h[k] + 2 * h[k - 1];
    d[k] = (w1 + w2) / (w1 / m[k - 1] + w2 / m[k]);
  }
  for (const [k, h0, h1, m0, m1] of [[0, h[0], h[1], m[0], m[1]], [n - 1, h[n - 2], h[n - 3], m[n - 2], m[n - 3]]]) {
    let e = ((2 * h0 + h1) * m0 - h0 * m1) / (h0 + h1);
    if (Math.sign(e) !== Math.sign(m0)) e = 0;
    else if (Math.sign(m0) !== Math.sign(m1) && Math.abs(e) > Math.abs(3 * m0)) e = 3 * m0;
    d[k] = e;
  }
  return d;
}
export function beta(spec, E) {
  if (!spec) return 0;
  const x = spec.knots_E, y = spec.knots_beta;
  const e = Math.min(Math.max(E, x[0]), x[x.length - 1]);
  let k = 0;
  while (k < x.length - 2 && x[k + 1] <= e) k++;
  const d = pentes(x, y), h = x[k + 1] - x[k], t = (e - x[k]) / h;
  const h00 = 2 * t ** 3 - 3 * t ** 2 + 1, h10 = t ** 3 - 2 * t ** 2 + t, h01 = -2 * t ** 3 + 3 * t ** 2, h11 = t ** 3 - t ** 2;
  return Math.max(0, h00 * y[k] + h10 * h * d[k] + h01 * y[k + 1] + h11 * h * d[k + 1]);
}
function penaliser(logp, legal, valeurs, E, spec) {
  const b = beta(spec, E);
  if (b <= 0 || !valeurs) return { logp, beta: 0 };
  const es = legal.map(u => 100 * scoreAttendu(E, valeurs[u]));
  const mx = Math.max(...es);
  const lq = logp.map((l, i) => l - b * Math.max(0, mx - es[i] - (spec.l0 || 0)));
  return { logp: logSoftmax(lq), beta: b };
}

// The clock (toby2.LOSING, CLOCK_NET_BELOW, CLOCK_WDL: same numbers, explained there)
export const PENDULE = {
  gaffes: {
    blitz: { rampe: [2150, 2300], echelle: 10, connue: [0.0625, 0.1395, 0.169, -0.0315, 0.304, 0.2275], inconnue: [0.06, 0.16, 0.242] },
    rapid: { rampe: [2150, 2300], echelle: 30, connue: [0.006, -0.1045, 0.0575, 0.041, 0.48, 0.2605], inconnue: null },
    bullet: { rampe: null, echelle: 10, connue: [-0.131, 0.127, 0.227, -0.14, -0.108, -0.223], inconnue: [-0.234, 0.11, 0.228] },
  },
  reseauSous: { bullet: 9999, blitz: 2150, rapid: 2150, classical: 0 },
  partIncrement: { bullet: 0.5 },   // share of that correction when the game has an increment
  wdl: {   // [with an increment, without]
    bullet: [[4, 0.7, 2.085], [0.25, 2.383, 0.896]], blitz: [[32, 0.301, 1.49], [1, 1.142, 0.23]],
    rapid: [[160, 0.324, 0.004], [5, 0.812, 0.925]], classical: [[600, 0.211, 0.066], [600, 0.211, 0.066]],
  },
  wdlMax: 4,
};
export const reseauLitPendule = (cadence, E) => E < PENDULE.reseauSous[cadence];
/** More room for the losing moves, by the clock of the side to move when it is known (toby2.losing_moves); from move 11. */
export function gaffes(logp, legal, valeurs, E, cadence, coup, clk = null, inc = null) {
  const g = PENDULE.gaffes[cadence], su = connu(clk);
  if (!g || coup < 11 || !valeurs) return logp;
  let s = g.rampe ? Math.min(Math.max((E - g.rampe[0]) / (g.rampe[1] - g.rampe[0]), 0), 1) : 1;
  if (inc) s *= PENDULE.partIncrement[cadence] ?? 1;
  let k = su ? g.connue : g.inconnue;
  if (s <= 0 || !k) return logp;
  if (su) { const x = Math.exp(-Math.max(0, clk) / g.echelle); k = [0, 1, 2].map(i => k[i] + k[i + 3] * x); }
  const es = legal.map(u => 100 * scoreAttendu(E, valeurs[u])), mx = Math.max(...es);
  return logSoftmax(logp.map((l, i) => Math.max(l, -12) * (1 + s * k[0]) + s * (k[1] * Math.min(mx - es[i], 40) / 10 + k[2] * (mx - es[i] > 5 ? 1 : 0))));
}
/** [W, D, L] of the side to move at the root, moved towards the side with more time (toby2.clock_wdl). */
export function decalerWdl(wdl, cadence, horloge) {
  const p = PENDULE.wdl[cadence];
  if (!p || !horloge || !connu(horloge.clk) || !connu(horloge.clko)) return wdl;
  const inc = horloge.inc ?? null, [k, a, c] = p[inc === 0 || (inc === null && cadence === 'bullet') ? 1 : 0];
  const s = PENDULE.wdlMax * Math.tanh(a * Math.log((Math.max(0, horloge.clk) + k) / (Math.max(0, horloge.clko) + k)) / PENDULE.wdlMax);
  const r = [wdl[0] * Math.exp(s), wdl[1] * Math.exp(-c * Math.abs(s)), wdl[2] * Math.exp(-s)], t = r[0] + r[1] + r[2];
  return t > 0 ? r.map(x => x / t) : wdl;
}

const logSoftmax = a => { const m = Math.max(...a); const s = Math.log(a.reduce((t, x) => t + Math.exp(x - m), 0)); return a.map(x => x - m - s); };
const softmax = a => logSoftmax(a).map(Math.exp);
export const top = (legal, logp, k = 3) => legal.map((u, i) => [u, logp[i], i]).sort((a, b) => b[1] - a[1] || a[2] - b[2]).slice(0, k).map(x => x[0]);
export const candidats = (top3, base) => [...new Set([...top3, ...Object.keys(base).sort((a, b) => base[b] - base[a]).slice(0, 2)])].filter(u => u in base);

// ------------------------------------------------------------------------------------------- the network
/** ort: onnxruntime module; corps / tetes: URLs or paths of the two ONNX files (body, heads); config: nets/toby2_standard.json;
 *  options: the sessions' options (optionsTetes: the heads', when they differ, e.g. the body on the graphics card). */
export async function creerToby(ort, corps, tetes, config, options = {}, optionsTetes = options) {
  const sCorps = await ort.InferenceSession.create(corps, options);
  const sTetes = await ort.InferenceSession.create(tetes, optionsTetes);
  const i64 = a => new ort.Tensor('int64', BigInt64Array.from(a.map(BigInt)), [a.length]);
  // one run at a time (the position analysis and the game review share the network)
  let file = Promise.resolve();
  const verrou = f => { const p = file.then(f); file = p.catch(() => {}); return p; };

  /** Encoding + body: starting FEN, moves played, Elo of the side to move and of the opponent. */
  async function preparer(fen, coups, E, Eo, cadence = 'classical', lieu = 'otb', horloge = null) {
    return (await preparerLot([[fen, coups, E, Eo, cadence, lieu, horloge]]))[0];
  }
  /** Several positions in a single body pass (network exported with a variable batch size; otherwise one at a time). */
  async function preparerLot(liste) {
    const encs = liste.map(a => encoder(...a));
    const B = encs.length;
    const t0 = Date.now();
    let xs;
    if (B === 1 || !lotPossible) {
      xs = [];
      for (const e of encs) xs.push((await verrou(() => sCorps.run({ planes: new ort.Tensor('float32', e.p, [1, 112, 8, 8]), extra: new ort.Tensor('float32', e.extra, [1, 36]) }))).x);
    } else {
      const P = new Float32Array(B * 112 * 64), X = new Float32Array(B * 36);
      encs.forEach((e, i) => { P.set(e.p, i * 112 * 64); X.set(e.extra, i * 36); });
      try {
        const x = (await verrou(() => sCorps.run({ planes: new ort.Tensor('float32', P, [B, 112, 8, 8]), extra: new ort.Tensor('float32', X, [B, 36]) }))).x;
        const n = 64 * 1024;
        xs = encs.map((e, i) => new ort.Tensor('float32', x.data.slice(i * n, (i + 1) * n), [1, 64, 1024]));
      } catch (err) { // older network, batch size 1 only
        lotPossible = false;
        return preparerLot(liste);
      }
    }
    const ms = Date.now() - t0;
    return encs.map((e, i) => ({ fen: e.pos, legal: e.legal, E: e.E, cadence: e.cadence, rr: e.rr, x: xs[i], idx: e.idx, sqf: e.sqf, sqt: e.sqt, plans: e.p, extra: e.extra, msCorps: ms / B }));
  }
  let lotPossible = true;
  function encoder(fen, coups, E, Eo, cadence = 'classical', lieu = 'otb', horloge = null) {
    const { hist, pos } = historique(fen, coups);
    const p = plans(hist);
    const { rr, extra } = contexte(E, Eo, cadence, lieu, horloge);
    const legal = coupsLegaux(pos);
    const blanc = pos.turn === 'white';
    const roiE1 = p[5 * 64 + 4] > 0.5;
    const mi = legal.map(u => vidx(u, blanc));
    if (mi.some(x => x < 0)) throw new Error('move outside the vocabulary');
    const sq = mi.map(cases);
    return { pos, legal, E, cadence, rr, p, extra, idx: mi.map(m => grille(m, roiE1)), sqf: sq.map(s => s[0]), sqt: sq.map(s => s[1]) };
  }

  /** Heads: valeurs = { uci: cp for the side to move } or null (values masked). -> { logp, wdl: [loss, draw, win] } */
  async function tetes_(prep, valeurs) {
    const L = prep.legal.length;
    const { feats, summ } = entreesValeurs(prep.legal, valeurs, prep.E);
    const fr = new Float32Array(L * (NF + 24));
    for (let i = 0; i < L; i++) { fr.set(feats.subarray(i * NF, i * NF + NF), i * (NF + 24)); fr.set(prep.rr, i * (NF + 24) + NF); }
    // (copy of x: in proxy mode, onnxruntime transfers the arrays to the worker, and x is used several times)
    const o = await verrou(() => sTetes.run({ x: new ort.Tensor('float32', prep.x.data.slice(), prep.x.dims), idx: i64(prep.idx), sqf: i64(prep.sqf), sqt: i64(prep.sqt),
      fr: new ort.Tensor('float32', fr, [L, NF + 24]), summ: new ort.Tensor('float32', summ, [1, 6]) }));
    return { logp: logSoftmax(Array.from(o.logits.data)), wdl: softmax(Array.from(o.wdl.data)) };
  }

  /** Final distribution: blunder penalty (classical), room for the losing moves (the others), most likely move. */
  async function distribution(prep, valeurs, clk = null, inc = null) {
    const r = await tetes_(prep, valeurs);
    const spec = prep.cadence === 'classical' ? config.blunder_penalty?.classical : null;
    const pen = penaliser(r.logp, prep.legal, valeurs, prep.E, spec);
    pen.logp = gaffes(pen.logp, prep.legal, valeurs, prep.E, prep.cadence, prep.fen.fullmoves, clk, inc);
    const i = pen.logp.indexOf(Math.max(...pen.logp));
    return { legal: prep.legal, logp_tete: r.logp, logp: pen.logp, wdl: r.wdl, beta: pen.beta, coup: prep.legal[i] };
  }

  /** Frees the two sessions (and the graphics card's memory, when the body runs there). */
  const liberer = () => Promise.all([sCorps.release(), sTetes.release()]);

  return { preparer, preparerLot, tetes: tetes_, distribution, config, liberer };
}

// ------------------------------------------------------------------------------------------- W/D/L per move (toby2.child_set, child_wdl ; toby_uci T2Children, y60_correct)
/** The moves that get their own W/D/L: the most likely ones up to 99% of the probability mass, at least 3, then those in `extra`. */
export function coupsEnfants(legal, logp, extra = [], masse = 0.99, kmin = 3) {
  const ordre = legal.map((u, i) => [u, logp[i], i]).sort((a, b) => b[1] - a[1] || a[2] - b[2]);
  const res = [];
  let tot = 0;
  for (const [u, l] of ordre) {
    if (tot >= masse && res.length >= kmin) break;
    res.push(u); tot += Math.exp(l);
  }
  for (const u of extra) if (legal.includes(u) && !res.includes(u)) res.push(u);
  return res;
}
const GROUPE = { classical: 'classical', rapid: 'rapid_blitz', blitz: 'rapid_blitz' };
function y60(c, v, Ee, Eo, r, echelle = 1) {   // c = (W, D, L) for the side to move at the root, v = value of the move (cp, from the mover's point of view), Ee = Elo of the child; echelle: 1, or r.deepened_scale for a deepened move's view
  const [W, D, L] = c;
  let e = scoreAttendu(Ee, -v), s;
  if (r.form === 'sf_blend') s = 1 - e;
  else {
    e = Math.min(Math.max(e, 1e-6), 1 - 1e-6);
    const z = r.a * Math.log(e / (1 - e)) + r.b * (Ee - Eo) / 400 + r.c;
    s = 1 - 1 / (1 + Math.exp(-z));
  }
  const d = Math.min(D, 2 * Math.min(s, 1 - s));
  const S = [s - d / 2, d, 1 - s - d / 2];
  const ecart = Math.abs(100 * (W + D / 2) - 100 * (S[0] + S[1] / 2));
  const z = (ecart - r.g0) / r.tau;
  const t = echelle * (z > -700 ? 1 / (1 + Math.exp(-z)) : 0);
  const lg = [W, D, L].map((a, i) => (1 - t) * Math.log(Math.max(a, 1e-9)) + t * Math.log(Math.max(S[i], 1e-9)));
  const m = Math.max(...lg), x = lg.map(a => Math.exp(a - m)), tot = x.reduce((a, b) => a + b, 0);
  return x.map(a => a / tot);
}
/** W/D/L (win, draw, loss for the side to move) after move u: network B on the child position, values masked, Elos swapped,
    then the time control's wdl_correction using the move's Stockfish value. */
export async function wdlEnfant(toby, fen, coups, u, E, Eo, cadence = 'classical', lieu = 'otb', valeur) {
  const brut = await wdlEnfantBrut(toby, fen, coups, u, E, Eo, cadence, lieu);
  return brut.terminal ? brut.wdl : corrigerWdl(toby.config, brut.wdl, valeur, E, Eo, cadence, false, lieu);
}
/** The same before the correction: { wdl, terminal } (a terminal child: mate or draw, never corrected). */
export async function wdlEnfantBrut(toby, fen, coups, u, E, Eo, cadence = 'classical', lieu = 'otb') {
  const { pos } = historique(fen, [...coups, u]);
  if (pos.isCheckmate()) return { wdl: [1, 0, 0], terminal: true };
  if (pos.isEnd() || pos.isInsufficientMaterial()) return { wdl: [0, 1, 0], terminal: true };
  const prep = await toby.preparer(fen, [...coups, u], Eo, E, cadence, lieu);
  const [lc, dc, wc] = (await toby.tetes(prep, null)).wdl;
  return { wdl: [lc, dc, wc], terminal: false };
}
/** toby_uci.y60_correct: the time control's wdl_correction (none: unchanged), at full scale or at the rule's deepened_scale.
    C7 (wdl_correction.all, form c7: toby_uci.c7_correct) needs the venue: lieu = 'otb' | 'online' (classical is always OTB). */
export function corrigerWdl(config, wdl, valeur, E, Eo, cadence = 'classical', approfondi = false, lieu = 'otb') {
  const f = (config || {}).wdl_correction || {};
  if (f.all) {
    const g = groupeC7(cadence, lieu);
    if (g === null || valeur === undefined || valeur === null) return wdl;
    return c7(wdl, valeur, Eo, f.all, g, approfondi ? f.all.deepened_scale : 1);
  }
  const r = f[GROUPE[cadence]];
  if (!r || valeur === undefined || valeur === null) return wdl;
  return y60(wdl, valeur, Eo, E, r, approfondi ? r.deepened_scale : 1);
}
const C7_GROUPES = ['classical OTB', 'rapid OTB', 'blitz OTB', 'rapid online', 'blitz online'], C7_NPHI = 7;
/** toby_uci.c7_group: C7's group (cadence x venue), or null (bullet: not fitted, no correction). */
function groupeC7(cadence, lieu) {
  if (cadence === 'classical') return 0;
  if (cadence !== 'rapid' && cadence !== 'blitz') return null;
  return lieu === 'online' ? (cadence === 'rapid' ? 3 : 4) : (cadence === 'rapid' ? 1 : 2);
}
/** toby_uci.c7_correct: c = (W, D, L) for the side to move at the root (the child's raw masked W/D/L), v = the move's value (cp, mover's
    view), Ee = Elo of the child's mover; the child's W/D/L mapped to the network's Stockfish-informed one (nn/reports/
    toby2_child_wdl_calibration.md section 8); echelle < 1: log-linear blend raw -> corrected. */
function c7(c, v, Ee, r, g, echelle = 1) {
  const [W, D, L] = c;
  const q = [Math.max(L, 1e-6), Math.max(D, 1e-6), Math.max(W, 1e-6)];   // the child mover's (W, D, L)
  const u = q.map(a => Math.log(Math.min(a, 1)));
  const es = Math.min(Math.max(scoreAttendu(Ee, -v), 0.001), 0.999);
  const x = Math.log(es / (1 - es)), e = (Ee - 2000) / 400;
  const phi = [1, u[0] - u[2], u[1], x, x * x, e, e * e];
  const F = C7_NPHI, n = F * (1 + C7_GROUPES.length), P = r.params;
  const z = [...u];
  for (let k = 0; k < 2; k++) {
    let s = 0;
    for (let j = 0; j < F; j++) s += phi[j] * (P[k * n + j] + P[k * n + F * (1 + g) + j]);
    z[k] += s;
  }
  const m = Math.max(...z), ex = z.map(a => Math.exp(a - m)), t = ex.reduce((a, b) => a + b, 0);
  const corr = [ex[2] / t, ex[1] / t, ex[0] / t];   // back to the root mover's view
  if (echelle >= 1) return corr;
  const lg = [W, D, L].map((a, i) => (1 - echelle) * Math.log(Math.max(a, 1e-9)) + echelle * Math.log(Math.max(corr[i], 1e-9)));
  const m2 = Math.max(...lg), x2 = lg.map(a => Math.exp(a - m2)), t2 = x2.reduce((a, b) => a + b, 0);
  return x2.map(a => a / t2);
}
/** Provisional W/D/L (win, draw, loss for the side to move) after a move, without the network: the expected score from the move's Stockfish value
    (same formula as y60, Stockfish side), the draw capped by the position's draw. Replaced later by wdlEnfant. */
export function wdlEstime(wdlRacine, valeur, E, Eo) {
  if (valeur === undefined) return null;
  const s = 1 - scoreAttendu(Eo, -valeur);
  const d = Math.min(wdlRacine[1], 2 * Math.min(s, 1 - s));
  return [s - d / 2, d, 1 - s - d / 2];
}
/** ES (0-1) of the position, side to move: mean of the moves' W/D/L weighted by their probability (Siby's choice). */
export function moyenneEnfants(legal, logp, wdl) {
  let t = 0, W = 0, D = 0;
  legal.forEach((u, i) => { if (wdl[u]) { const p = Math.exp(logp[i]); t += p; W += p * wdl[u][0]; D += p * wdl[u][1]; } });
  return t ? { W: W / t, D: D / t, L: 1 - (W + D) / t, couvert: t } : null;
}

// ------------------------------------------------------------------------------------------- a full analysis (Toby2Search.run, without speculative searches)
/** Stockfish's nodes: every legal move, a free search of the best 3 moves, then a deepening of those and Toby's 3 most likely ones.
    The hash is kept between the three, and the fifty-move counter is given as 0 under 40 (it changes a short search a lot, the position
    hardly at all). Tested against RECETTE_PYTHON at the same total. */
export const RECETTE = { tous: 100000, libre: 150000, approfondi: 150000 };
/** toby_uci.py's recipe up to Toby 2.2: every move, then Toby's 3 most likely moves and Stockfish's best 2, hash cleared, true counter. */
export const RECETTE_PYTHON = { tous: 150000, libre: 0, approfondi: 250000 };
const sansCompteur = fen => { const t = fen.split(' '); if (+t[4] < 40) t[4] = '0'; return t.join(' '); };

/** toby: creerToby(...); sf: creerStockfish(...). options.recette: RECETTE by default. -> final distribution, W/D/L, values, candidates, times (ms). */
export async function analyser(toby, sf, fen, coups, E, Eo, cadence = 'classical', lieu = 'otb', options = {}) {
  const t0 = Date.now();
  const { pos } = historique(fen, coups);
  const fenCour = makeFen(pos.toSetup());
  const n = coupsLegaux(pos).length;
  const recette = options.recette || RECETTE, garder = recette.libre > 0, fenSf = garder ? sansCompteur(fenCour) : fenCour;
  const pBase = sf.evaluer(fenSf, n, recette.tous);
  const horloge = options.horloge || null;   // { base, inc, clk, clko }: given to the network only where it reads it well
  const prep = await toby.preparer(fen, coups, E, Eo, cadence, lieu, horloge && reseauLitPendule(cadence, E) ? horloge : null);
  const masque = await toby.tetes(prep, null);
  // (provisional display, like toby_uci t2_provisional: the network alone, values masked, while Stockfish computes)
  if (options.provisoire) options.provisoire({ legal: prep.legal, logp: mix(prep.legal, masque.logp, options.joueur), wdl: masque.wdl });
  const base = await pBase;
  if (options.arret && options.arret()) return null;   // (stopped: Stockfish was told to stop, its values are not complete)
  const t1 = Date.now();
  const top3 = top(prep.legal, masque.logp, 3);
  const v = { ...base.valeurs };
  let cands = candidats(top3, base.valeurs);
  if (garder && n >= 2) {
    const libres = (await sf.lignes(fenSf, recette.libre, Math.min(3, n), true)).filter(l => l.uci in v);
    if (options.arret && options.arret()) return null;
    for (const l of libres) v[l.uci] = l.cp;
    cands = [...new Set([...top3, ...libres.map(l => l.uci)])];
  }
  if (cands.length >= 2) for (const [u, cp] of Object.entries(await sf.etendre(fenSf, cands, recette.approfondi, garder))) if (u in v) v[u] = cp;
  const t2 = Date.now();
  const d = await toby.distribution(prep, v, horloge ? horloge.clk : null, horloge ? horloge.inc : null);
  if (options.joueur) {   // player history (history.mjs): { move: weighted past games of the player to move in this position }
    d.logp = mix(prep.legal, d.logp, options.joueur);
    d.coup = prep.legal[d.logp.indexOf(Math.max(...d.logp))];
  }
  return { ...d, valeurs: v, base: base.valeurs, profondeur: base.profondeur, candidats: cands, top3, fen: fenCour,
           ms: { corps: prep.msCorps, passe1_et_corps: t1 - t0, passe2: t2 - t1, total: Date.now() - t0 } };
}

// ------------------------------------------------------------------------------------------- the position's line and Deepening (toby_uci)
/**
 * The engine's final answer for a position (toby_uci.evaluate_position without Deepening; T2Children.finish): analyser(), then Toby's own
 * W/D/L for coupsEnfants(..., [its most likely move, Stockfish's best]); the position's W/D/L = sum p W / covered.
 * options: those of analyser(), and liste(a, liste) once the moves are known, enfant(u, wdl, brut) after each, arret() to stop (-> null).
 * -> { a (analyser's result), liste, enfants: { uci: [W, D, L] corrected, mover's view }, bruts: { uci: { wdl, terminal } },
 *      position: [W, D, L] for the side to move }
 */
export async function evaluer(toby, sf, fen, coups, E, Eo, cadence = 'classical', lieu = 'otb', options = {}) {
  const a = options.analyse || await analyser(toby, sf, fen, coups, E, Eo, cadence, lieu, options);
  if (!a) return null;
  const meilleurSf = Object.keys(a.valeurs).sort((x, y) => a.valeurs[y] - a.valeurs[x])[0];
  const liste = coupsEnfants(a.legal, a.logp, [a.coup, meilleurSf].filter(Boolean));
  if (options.liste) options.liste(a, liste);
  const enfants = {}, bruts = {};
  for (const u of liste) {
    if (options.arret && options.arret()) return null;
    bruts[u] = await wdlEnfantBrut(toby, fen, coups, u, E, Eo, cadence, lieu);
    enfants[u] = bruts[u].terminal ? bruts[u].wdl : decalerWdl(corrigerWdl(toby.config, bruts[u].wdl, a.valeurs[u], E, Eo, cadence, false, lieu), cadence, options.horloge);
    if (options.enfant) options.enfant(u, enfants[u], bruts[u]);
  }
  return { a, liste, enfants, bruts, position: positionDe(a.legal, a.logp, liste, enfants) };
}
function positionDe(legal, logp, liste, wdl) {
  let t = 0; const acc = [0, 0, 0];
  legal.forEach((u, i) => { if (liste.includes(u) && wdl[u]) { const p = Math.exp(logp[i]); t += p; for (let k = 0; k < 3; k++) acc[k] += p * wdl[u][k]; } });
  return t > 0 ? acc.map(x => x / t) : [0, 1, 0];
}
export const POIDS_APPROFONDI = 0.55;   // nn/deepening_params.json: w (fitted on the game results)
/** The moves Deepening revisits (toby_uci.deepen): the 3 most likely evaluated moves, plus the evaluated move with the best view (W - L) when it
    is not among them (the first in probability order on a tie). */
export function coupsApprofondis(ev) {
  const p = Object.fromEntries(ev.a.legal.map((u, i) => [u, Math.exp(ev.a.logp[i])]));
  const listes = ev.a.legal.filter(u => ev.enfants[u]).sort((x, y) => p[y] - p[x]);   // (stable: legal order on a tie, as Python's sorted)
  if (!listes.length) return [];
  let best = listes[0];
  for (const u of listes) if (ev.enfants[u][0] - ev.enfants[u][2] > ev.enfants[best][0] - ev.enfants[best][2]) best = u;
  return [...listes.slice(0, 3), ...(listes.slice(0, 3).includes(best) ? [] : [best])];
}
/**
 * Deepening (toby_uci.deepen, option Deepening, on by default in analysis): each move of coupsApprofondis(ev) gets
 * W/D/L = (1 - w) x its move view + w x the next position's own line (flipped), w = POIDS_APPROFONDI; the move view is the raw child W/D/L
 * corrected at the rule's deepened_scale (classical; the other time controls have no correction). A game-over child, or one whose line
 * is missing, keeps its view. The position = sum p W / covered over the evaluated moves.
 * ev: evaluer()'s result for (fen, coups, E, Eo); ligneSuivante(u) (optional): the next position's line [W, D, L] for ITS side to move,
 * e.g. from a cache; by default evaluer() on it (Elos swapped). -> { enfants: { uci: [W, D, L] } (the deepened ones replaced), position, approfondis }
 */
export async function approfondir(toby, sf, fen, coups, E, Eo, cadence = 'classical', lieu = 'otb', ev, options = {}) {
  const w = options.poids ?? POIDS_APPROFONDI;
  const suivante = options.ligneSuivante || (async u => {
    const h = options.horloge, suite = h ? { ...h, clk: h.clko, clko: h.clk } : null;
    const e = await evaluer(toby, sf, fen, [...coups, u], Eo, E, cadence, lieu, { arret: options.arret, recette: options.recette, horloge: suite });
    return e && e.position;
  });
  const enfants = { ...ev.enfants }, approfondis = [];
  for (const u of coupsApprofondis(ev)) {
    if (options.arret && options.arret()) return null;
    const { pos } = historique(fen, [...coups, u]);
    if (pos.isEnd() || pos.isInsufficientMaterial()) continue;   // (python-chess is_game_over: mate, stalemate, insufficient material)
    const r = await suivante(u);
    if (!r) continue;
    const b = ev.bruts && ev.bruts[u];
    const vue = b && !b.terminal ? decalerWdl(corrigerWdl(toby.config, b.wdl, ev.a.valeurs[u], E, Eo, cadence, true, lieu), cadence, options.horloge) : ev.enfants[u];
    const [Wc, Dc, Lc] = r;   // the next position's line, for its side to move: flipped
    enfants[u] = [(1 - w) * vue[0] + w * Lc, (1 - w) * vue[1] + w * Dc, (1 - w) * vue[2] + w * Wc];
    approfondis.push(u);
  }
  return { enfants, position: positionDe(ev.a.legal, ev.a.logp, ev.liste, enfants), approfondis };
}
