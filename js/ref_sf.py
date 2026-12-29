"""Reference for Toby's Stockfish recipe (toby_uci.StockfishCalc.evaluate / extend, copied without the cache) on a given binary.
Usage: python3 ref_sf.py STOCKFISH ref.json N > ref_sf.json"""
import sys, json, chess, chess.engine
eng = None

def ouvrir(sf):
    global eng
    eng = chess.engine.SimpleEngine.popen_uci(sf)
    eng.configure({"Threads": 1, "Hash": 64})

def evaluate(b, nodes):
    n = b.legal_moves.count()
    eng.configure({"Clear Hash": None})
    per, nod, last = {}, {}, {}
    fb = chess.Board(b.fen())
    with eng.analysis(fb, chess.engine.Limit(nodes=nodes), multipv=n) as an:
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

def extend(b, moves, nodes):
    eng.configure({"Clear Hash": None})
    mv = [chess.Move.from_uci(m) for m in moves]
    infos = eng.analyse(chess.Board(b.fen()), chess.engine.Limit(nodes=nodes), multipv=len(mv), root_moves=mv, game=object())
    res = {}
    for i in infos:
        if "pv" in i and i["pv"] and "score" in i:
            sc = i["score"].pov(b.turn)
            res[i["pv"][0].uci()] = (10000 if sc.mate() > 0 else -10000) if sc.is_mate() else sc.score()
    return res

def main():
  SF, REF, N = sys.argv[1], sys.argv[2], int(sys.argv[3])
  ouvrir(SF)
  out = []
  for r in json.load(open(REF))[:N]:
      b = chess.Board(r["fen"])
      for u in r["coups"]: b.push_uci(u)
      v, d = evaluate(b, 150000)
      if v is None: continue
      top3 = r["masque"]["top3"]
      cands = [m for m in dict.fromkeys(top3 + sorted(v, key=v.get, reverse=True)[:2]) if m in v]
      ext = extend(b, cands, 250000) if len(cands) >= 2 else {}
      out.append({"fen": b.fen(), "n": b.legal_moves.count(), "base": v, "profondeur": d, "candidats": cands, "ext": ext})
      print(len(out), file=sys.stderr)
  json.dump(out, sys.stdout)
  eng.quit()

if __name__ == "__main__":
    main()
