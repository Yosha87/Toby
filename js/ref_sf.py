"""Reference for Toby's Stockfish recipe (toby_uci.StockfishCalc.values_v3 and its three searches, copied without the cache) on a given binary.
Usage: python3 ref_sf.py STOCKFISH ref.json N > ref_sf.json"""
import sys, json, chess, chess.engine
eng = None
NODES = (100000, 200000, 100000)   # toby_uci.T2_NODES

def ouvrir(sf):
    global eng
    eng = chess.engine.SimpleEngine.popen_uci(sf)
    eng.configure({"Threads": 1, "Hash": 64})

def evaluate(b, nodes, game=None):
    n = b.legal_moves.count()
    eng.configure({"Clear Hash": None})
    per, nod, last = {}, {}, {}
    fb = chess.Board(b.fen())
    with eng.analysis(fb, chess.engine.Limit(nodes=nodes), multipv=n, game=game or object()) as an:
        for info in an:
            if "pv" in info and info["pv"] and "score" in info:
                sc = info["score"].pov(b.turn)
                cp = (10000 if sc.mate() > 0 else -10000) if sc.is_mate() else sc.score()
                u = info["pv"][0].uci()
                last[u] = cp
                d = info.get("depth", 0)
                if d >= 8 and not info.get("lowerbound") and not info.get("upperbound"):
                    if u not in per.setdefault(d, {}):   # a line printed again does not date the iteration
                        nod[d] = info.get("nodes", 0)
                    per[d][u] = cp
    full = [d for d, v in per.items() if len(v) == n]
    done = [d for d in full if nod[d] <= nodes]
    if full:
        d = max(done) if done else min(full)
        return per[d], d
    return (last, 0) if len(last) == n else (None, None)

def extend(b, moves, nodes, keep=None):
    if keep is None:
        eng.configure({"Clear Hash": None})
    mv = [chess.Move.from_uci(m) for m in moves]
    infos = eng.analyse(chess.Board(b.fen()), chess.engine.Limit(nodes=nodes), multipv=len(mv), root_moves=mv, game=keep or object())
    res = {}
    for i in infos:
        if "pv" in i and i["pv"] and "score" in i:
            sc = i["score"].pov(b.turn)
            res[i["pv"][0].uci()] = (10000 if sc.mate() > 0 else -10000) if sc.is_mate() else sc.score()
    return res

def free3(fb, nodes, k, game):
    per = {}
    with eng.analysis(fb, chess.engine.Limit(nodes=nodes), multipv=k, game=game) as an:
        for info in an:
            if info.get("pv") and "score" in info and not info.get("lowerbound") and not info.get("upperbound"):
                sc = info["score"].pov(fb.turn)
                per.setdefault(info.get("depth", 0), {})[info.get("multipv", 1)] = (info["pv"][0].uci(), (10000 if sc.mate() > 0 else -10000) if sc.is_mate() else sc.score())
    ranks = max((max(v) for v in per.values()), default=0)
    for d in sorted(per, reverse=True):
        if len(per[d]) == ranks and len({u for u, _ in per[d].values()}) == ranks:
            return dict(per[d][i] for i in sorted(per[d]))
    raise ValueError("no complete iteration: " + fb.fen())

def values_v3(b, candidates, nodes=NODES):
    """-> (values after the first two searches, free moves, candidates, deepened values, depth of the first search)"""
    fb = chess.Board(b.fen())
    if fb.halfmove_clock < 40:
        fb.halfmove_clock = 0
    game = object()
    first, depth = evaluate(fb, nodes[0], game)
    if first is None:
        return None
    base = dict(first)
    free = free3(fb, nodes[1], min(3, len(base)), game) if len(base) >= 2 else {}
    base.update({u: cp for u, cp in free.items() if u in base})
    cands = candidates([u for u in free if u in base])
    ext = extend(fb, cands, nodes[2], keep=game) if len(cands) >= 2 else {}
    return first, base, free, cands, ext, depth

def main():
  SF, REF, N = sys.argv[1], sys.argv[2], int(sys.argv[3])
  ouvrir(SF)
  out = []
  for r in json.load(open(REF))[:N]:
      b = chess.Board(r["fen"])
      for u in r["coups"]: b.push_uci(u)
      top3 = r["masque"]["top3"]
      t = values_v3(b, lambda free: list(dict.fromkeys([*top3, *free])))
      if t is None: continue
      first, base, free, cands, ext, d = t
      out.append({"fen": b.fen(), "n": b.legal_moves.count(), "first": first, "profondeur": d, "libres": free, "candidats": cands, "ext": ext})
      print(len(out), file=sys.stderr)
  json.dump(out, sys.stdout)
  eng.quit()

if __name__ == "__main__":
    main()
