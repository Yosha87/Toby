"""Reference for the per-move W/D/L (toby2.child_wdl + toby_uci.y60_correct).
Usage: python3 ref_enfants.py toby2_b.pt PATH/toby ref.json > ref_enfants.json"""
import sys, json, math, hashlib, chess
sys.path.insert(0, sys.argv[2])
import toby2 as T
net = T.Toby2Net(sys.argv[1], runtime="torch")
cfg = json.load(open(sys.argv[2] + "/nets/toby2_standard.json"))
rule = cfg["wdl_correction"]["classical"]

def y60_correct(c, v_m, E_child, E_opp, rule):   # copy of toby_uci.y60_share / y60_correct (scale 1)
    W, D, L = c
    e = T.expected_score(E_child, -v_m) / 100.0
    e = min(max(e, 1e-6), 1.0 - 1e-6)
    z = rule["a"] * math.log(e / (1.0 - e)) + rule["b"] * (E_child - E_opp) / 400.0 + rule["c"]
    s = 1.0 - 1.0 / (1.0 + math.exp(-z))
    d = min(D, 2.0 * min(s, 1.0 - s))
    S = (s - d / 2.0, d, 1.0 - s - d / 2.0)
    gap = abs(100.0 * (W + D / 2.0) - 100.0 * (S[0] + S[1] / 2.0))
    z = (gap - rule["g0"]) / rule["tau"]
    v = 1.0 / (1.0 + math.exp(-z)) if z > -700 else 0.0
    lg = [(1.0 - v) * math.log(max(a, 1e-9)) + v * math.log(max(b, 1e-9)) for a, b in zip((W, D, L), S)]
    m = max(lg); x = [math.exp(t - m) for t in lg]; t = sum(x)
    return [a / t for a in x]

ref = json.load(open(sys.argv[3]))
out = []
for k, r in enumerate(ref[:25]):
    b = chess.Board(r["fen0"]) if "fen0" in r else chess.Board(r["fen"])
    for u in r["coups"]: b.push_uci(u)
    if b.is_game_over(): continue
    E, Eo = (1500 + 97 * k) % 1400 + 1000, (2300 - 53 * k) % 1400 + 1000
    side = T.Toby2Net.side_inputs(None, None, None, None, "classical", "otb")
    legal = [m.uci() for m in b.legal_moves]
    moves = []
    for u in legal[:6]:
        c = b.copy(); c.push_uci(u)
        if not c.is_game_over(): moves.append(u)
    raw = net.child_wdl(b, moves, Eo, E, side)
    res = {}
    for u in moves:
        lc, dc, wc = raw[u]
        v = int(hashlib.sha1((b.fen() + u).encode()).hexdigest()[:6], 16) % 1201 - 600
        res[u] = {"brut": [lc, dc, wc], "v": v, "corr": y60_correct((lc, dc, wc), v, Eo, E, rule)}
    out.append({"fen": r["fen0"] if "fen0" in r else r["fen"], "coups": r["coups"], "E": E, "Eo": Eo, "enfants": res})
    print(k, file=sys.stderr)
print(json.dumps(out))
