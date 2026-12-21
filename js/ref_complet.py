"""End-to-end reference: toby2.Toby2Search.run (Toby's actual code) with a given Stockfish, then the blunder penalty
(toby_uci). Usage: python3 ref_complet.py toby2_b.pt TOBY_REPO STOCKFISH ref.json N > ref_complet.json"""
import sys, json, os, chess
pt, depot, sfbin, refF, N = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], int(sys.argv[5])
sys.path.insert(0, depot); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import toby2 as T
import ref_sf as R
R.ouvrir(sfbin)
class Moteur:
    def evaluate(self, b, nodes, on_depth=None): return R.evaluate(b, nodes)[0]
    def extend(self, b, moves, nodes, cancel=None): return R.extend(b, moves, nodes)
net = T.Toby2Net(pt, runtime="torch")
cfg = json.load(open(depot + "/nets/toby2_standard.json"))
S = T.Toby2Search(net, Moteur(), None, 150000, 250000)
side = T.Toby2Net.side_inputs(None, None, None, None, "classical", "otb")
out = []
for r in json.load(open(refF))[:N]:
    b = chess.Board(r["fen"])
    for u in r["coups"]: b.push_uci(u)
    res = S.run(b, r["E"], r["Eo"], side, source="Network")
    lp, beta = T.blunder_penalty(res["logp"], res["legal"], res["values"], r["E"], "classical", cfg["blunder_penalty"])
    out.append({"fen": r["fen"], "coups": r["coups"], "E": r["E"], "Eo": r["Eo"], "legal": res["legal"], "logp": [float(x) for x in lp],
                "wdl": [float(x) for x in res["wdl"]], "candidats": res["candidates"], "valeurs": res["values"], "fen_sf": b.fen()})
    print(len(out), file=sys.stderr)
json.dump(out, sys.stdout)
