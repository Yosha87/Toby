/* Toby 2's Stockfish recipe (toby_uci.StockfishCalc.evaluate / extend, as read by python-chess) for any UCI Stockfish:
   a WebAssembly worker in the browser, a process in Node. `envoyer(ligne)` writes a command; `abonner(f)` receives every line.
   Before each search: ucinewgame (python-chess sends it for every new position or game), hash cleared, FEN only; the hash is kept
   when the caller asks for it (garder) and the previous search was on the same position. */

function lireInfo(l) {
  const t = l.split(' '), o = {};
  for (let i = 1; i < t.length; i++) {
    const k = t[i];
    if (k === 'depth' || k === 'nodes' || k === 'multipv') o[k] = +t[++i];
    else if (k === 'score') {
      const typ = t[++i], v = +t[++i];
      o.score = typ === 'mate' ? (v > 0 ? 10000 : -10000) : v;
      if (t[i + 1] === 'lowerbound') { o.lowerbound = true; i++; } else if (t[i + 1] === 'upperbound') { o.upperbound = true; i++; }
    } else if (k === 'pv') { o.pv = t.slice(i + 1); break; }
    else if (k === 'string') break;
  }
  return o;
}

export function creerStockfish(envoyer, abonner, { threads = 1, hash = 64 } = {}) {
  let attente = null;
  abonner(l => { if (attente) attente(String(l)); });
  const attendre = (cmds, fin) => new Promise(ok => {
    const lignes = [];
    attente = l => { lignes.push(l); if (l.startsWith(fin)) { attente = null; ok(lignes); } };
    for (const c of cmds) envoyer(c);
  });
  const pret = attendre(['uci'], 'uciok').then(() => attendre([`setoption name Threads value ${threads}`, `setoption name Hash value ${hash}`, 'isready'], 'readyok'));

  // one search at a time (the game review chains several: positions, moves played, lines)
  let file = Promise.resolve(), derniere = null;   // derniere: the position of the previous search
  function chercher(fen, nodes, multipv, searchmoves, garder = false) {
    const p = file.then(() => chercher1(fen, nodes, multipv, searchmoves, garder));
    file = p.catch(() => {});
    return p;
  }
  async function chercher1(fen, nodes, multipv, searchmoves, garder) {
    await pret;
    const vider = garder && derniere === fen ? [] : ['ucinewgame', 'setoption name Clear Hash'];
    derniere = fen;
    await attendre([...vider, `setoption name MultiPV value ${multipv}`, 'isready'], 'readyok');
    return attendre([`position fen ${fen}`, `go nodes ${nodes}` + (searchmoves ? ' searchmoves ' + searchmoves.join(' ') : '')], 'bestmove');
  }

  /** Pass 1: { uci: cp for the side to move } for every legal move, from the deepest iteration completed within the budget.
   *  An iteration is dated by the line that completed it: when the search stops in the middle of depth d + 1, Stockfish prints
   *  depth d again with the final node count (just above the budget), which must not discard it. */
  async function evaluer(fen, n, nodes = 150000) {
    const lignes = await chercher(fen, nodes, n);
    const per = {}, fini = {}, dernier = {};
    for (const l of lignes) {
      if (!l.startsWith('info ')) continue;
      const i = lireInfo(l);
      if (!i.pv || !i.pv.length || i.score === undefined) continue;
      const u = i.pv[0];
      dernier[u] = i.score;
      const d = i.depth || 0;
      if (d >= 8 && !i.lowerbound && !i.upperbound) {
        if ((per[d] ||= {})[u] === undefined) fini[d] = i.nodes || 0;
        per[d][u] = i.score;
      }
    }
    const pleines = Object.keys(per).map(Number).filter(d => Object.keys(per[d]).length === n);
    const faites = pleines.filter(d => fini[d] <= nodes);
    if (pleines.length) {
      const d = faites.length ? Math.max(...faites) : Math.min(...pleines);
      return { valeurs: per[d], profondeur: d };
    }
    if (Object.keys(dernier).length === n) return { valeurs: dernier, profondeur: 0 };
    return null;
  }

  /** Pass 2: MultiPV over the given moves (in their order), final values (last line of each rank, like python-chess). */
  async function etendre(fen, coups, nodes = 250000, garder = false) {
    // python-chess's rule (the one the real Toby uses), not choisirIteration: the port must stay identical to the Python code
    const ls = await chercher(fen, nodes, coups.length, coups, garder);
    const rangs = [];
    for (const l of ls) {
      if (!l.startsWith('info ')) continue;
      const i = lireInfo(l);
      if (i.multipv === undefined && i.pv === undefined && i.score === undefined) continue;
      const k = (i.multipv || 1) - 1;
      rangs[k] = Object.assign(rangs[k] || {}, i);
    }
    const res = {};
    for (const r of rangs) if (r && r.pv && r.pv.length && r.score !== undefined) res[r.pv[0]] = r.score;
    return res;
  }

  /** Game review (Siby's rule): values of the given moves, taken from the last iteration in which every rank is exact. */
  async function noter(fen, coups, nodes = 250000) {
    const res = {};
    for (const l of choisirIteration(await chercher(fen, nodes, coups.length, coups))) res[l.uci] = l.cp;
    return res;
  }

  /** Principal lines (game review): [{ uci, cp }] per MultiPV rank, final values, cp for the side to move (mates ±10000); [] if the game is over. */
  async function lignes(fen, nodes = 200000, multipv = 2, garder = false) {
    return choisirIteration(await chercher(fen, nodes, multipv, null, garder));
  }

  /** The lines of the deepest iteration in which every MultiPV rank is exact (neither "lowerbound" nor
   *  "upperbound"): otherwise a search stopped mid-iteration mixed two depths (the same move as rank 1 and 2,
   *  or a value from the previous iteration). Like oracle.tcl, which discards bounds. */
  function choisirIteration(ls) {
    const par = {};
    let rangs = 0;
    for (const l of ls) {
      if (!l.startsWith('info ')) continue;
      const i = lireInfo(l);
      if (!i.pv || !i.pv.length || i.score === undefined || i.lowerbound || i.upperbound) continue;
      const k = (i.multipv || 1) - 1, d = i.depth || 0;
      (par[d] ||= [])[k] = { uci: i.pv[0], cp: i.score };
      rangs = Math.max(rangs, k + 1);
    }
    const ds = Object.keys(par).map(Number).sort((a, b) => b - a);
    for (const d of ds) {
      const r = par[d];
      if (r.filter(Boolean).length === rangs && new Set(r.map(x => x.uci)).size === rangs) return r.slice();
    }
    // (no complete iteration: the best of each rank, without duplicates)
    const vus = new Set(), res = [];
    for (const d of ds) for (const x of par[d]) if (x && !vus.has(x.uci) && res.length < rangs) { vus.add(x.uci); res.push(x); }
    return res;
  }

  return { evaluer, etendre, noter, lignes, pret };
}
