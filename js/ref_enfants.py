"""Reference for the per-move W/D/L (toby2.child_wdl + toby_uci.c7_correct, 2.2).
Usage: python3 ref_enfants.py toby2_b.pt PATH/toby ref.json > ref_enfants.json"""
import sys, json, math, hashlib, chess
sys.path.insert(0, sys.argv[2])
import toby2 as T
net = T.Toby2Net(sys.argv[1], runtime="torch")
cfg = json.load(open(sys.argv[2] + "/nets/toby2_standard.json"))
rule = cfg["wdl_correction"]["all"]   # C7 (2.2); classical OTB = group 0

def c7_correct(c, v_m, E_child, rule, g=0):   # copy of toby_uci.c7_correct (scale 1)
    W, D, L = c
    q = (max(L, 1e-6), max(D, 1e-6), max(W, 1e-6))
    u = [math.log(min(x, 1.0)) for x in q]
    e_ = min(max(T.expected_score(E_child, -v_m) / 100.0, 0.001), 0.999)
    x = math.log(e_ / (1.0 - e_)); e = (E_child - 2000.0) / 400.0
    phi = (1.0, u[0] - u[2], u[1], x, x * x, e, e * e)
    P, F = rule["params"], 7
    n = F * 6
    z = list(u)
    for k in (0, 1):
        a = P[k * n:(k + 1) * n]
        z[k] += sum(phi[j] * (a[j] + a[F * (1 + g) + j]) for j in range(F))
    m = max(z); ex = [math.exp(t - m) for t in z]; t = sum(ex)
    return [ex[2] / t, ex[1] / t, ex[0] / t]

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
        res[u] = {"brut": [lc, dc, wc], "v": v, "corr": c7_correct((lc, dc, wc), v, Eo, rule)}
    out.append({"fen": r["fen0"] if "fen0" in r else r["fen"], "coups": r["coups"], "E": E, "Eo": Eo, "enfants": res})
    print(k, file=sys.stderr)
print(json.dumps(out))
