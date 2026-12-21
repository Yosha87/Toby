"""Reference: level curve per half-move (levelgen.GenService.move). python3 ref_niveau.py toby2_b.pt PATH/toby > ref.json"""
import sys, json, chess
T = sys.argv[2]
sys.path.insert(0, T + "/toby2net"); sys.path.insert(0, T)
import toby2 as T2
import levelgen as LG
net = T2.Toby2Net(sys.argv[1], runtime="torch")
svc = LG.GenService(net, T + "/nets/toby2_level.pt")
coups = "e2e4 c7c5 g1f3 d7d6 d2d4 c5d4 f3d4 g8f6 b1c3 a7a6 c1e3 e7e5 d4b3 c8e6 f2f3 f8e7 d1d2 e8g8 e1c1 b8d7 g2g4 b7b5 g4g5 b5b4".split()
b = chess.Board()
out = []
for i, u in enumerate(coups):
    cad = ["classical", "rapid", "blitz"][i % 3]
    best, played = (None, None) if i % 4 == 3 else (30 - 7 * i, 30 - 7 * i - [0, 15, 60, 200][i % 4])
    r = svc.move(b, u, cad, best, played, 1800 if i == 2 else None)
    out.append({"coups": coups[:i], "u": u, "cad": cad, "best": best, "played": played, "curve": [float(x) for x in r["curve"]], "move": [float(x) for x in r["move"]],
                "dist": r.get("dist")})
    b.push_uci(u)
json.dump(out, sys.stdout)
