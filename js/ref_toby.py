"""Python references for testing the JavaScript port of Toby 2 Standard.
Usage: python3 ref_toby.py PATH/toby2_b.pt PATH/toby/ PUZZLES_FILE > ref.json   (Toby repository for toby2.py, nets/toby2_standard.json;
PUZZLES_FILE: the puzzle collection, a file holding one JSON object with a "puzzles" list of {fen, pgn})"""
import sys, json, random, hashlib, math
import numpy as np, chess, chess.pgn, io
sys.path.insert(0, sys.argv[2])
import toby2 as T

net = T.Toby2Net(sys.argv[1], runtime="torch")
cfg = json.load(open(sys.argv[2] + "/nets/toby2_standard.json"))
side = T.Toby2Net.side_inputs(None, None, None, None, "classical", "otb")


def valeurs(fen, legal):
    """Fake but fixed Stockfish values (the port is tested without Stockfish): a few mates, otherwise -400..+400 cp."""
    out = {}
    for u in legal:
        h = int(hashlib.sha1((fen + u).encode()).hexdigest()[:8], 16)
        out[u] = 10000 if h % 97 == 0 else (-10000 if h % 89 == 0 else (h % 801) - 400)
    return out


def parties():
    rnd = random.Random(7)
    jeux = []
    for g in range(70):   # random games from the start: castling, en passant, promotions
        b = chess.Board(); coups = []
        n = rnd.randint(4, 120)
        for _ in range(n):
            lm = list(b.legal_moves)
            if not lm: break
            pr = [m for m in lm if m.promotion] or [m for m in lm if b.is_en_passant(m)] or [m for m in lm if b.is_castling(m)]
            m = rnd.choice(pr) if pr and rnd.random() < 0.5 else rnd.choice(lm)
            coups.append(m.uci()); b.push(m)
        if not b.is_game_over(): jeux.append((chess.STARTING_FEN, coups))
    # repetitions: knights moving back and forth
    jeux.append((chess.STARTING_FEN, ["g1f3", "g8f6", "f3g1", "f6g8", "g1f3", "g8f6", "f3g1", "f6g8", "e2e4"]))
    jeux.append((chess.STARTING_FEN, ["e2e4", "e7e5", "g1f3", "b8c6", "f3g1", "c6b8", "g1f3", "b8c6", "f3g1"]))
    # targeted cases: en passant, castling on both sides, promotions, FEN with an en passant square, 50-move counter
    S = chess.STARTING_FEN
    jeux += [(S, "e2e4 a7a6 e4e5 d7d5".split()), (S, "a2a3 e7e5 a3a4 e5e4 d2d4".split()), (S, "h2h3 c7c5 h3h4 c5c4 b2b4".split()),
             (S, "e2e4 e7e5 g1f3 b8c6 f1c4 f8c5".split()), (S, "e2e4 e7e5 g1f3 b8c6 f1c4 f8c5 e1g1 g8f6".split()),
             (S, "d2d4 d7d5 b1c3 b8c6 c1f4 c8f5 d1d2 d8d7".split()), (S, "d2d4 d7d5 b1c3 b8c6 c1f4 c8f5 d1d2 d8d7 e1c1".split()),
             (S, "e2e4 e7e5 g1f3 g8f6 f1e2 f8e7 e1f1 e8f8".split()),
             ("8/P6k/8/8/8/8/6Kp/8 w - - 0 1", []), ("1r5k/P7/8/8/8/8/6Kp/8 b - - 0 1", []), ("1r5k/P7/8/8/8/8/6Kp/8 w - - 0 1", ["g2h1"]),
             ("rnbqkbnr/ppp1p1pp/8/3pPp2/8/8/PPPP1PPP/RNBQKBNR w KQkq f6 0 3", []), ("rnbqkbnr/ppp1p1pp/8/3pPp2/8/8/PPPP1PPP/RNBQKBNR w KQkq f6 0 3", ["e5f6"]),
             ("8/8/4k3/8/8/4K3/4R3/8 w - - 57 90", []), ("8/8/4k3/8/8/4K3/4R3/8 w - - 57 90", "e2e1 e6e5 e1e2 e5e6 e2e1 e6e5 e1e2 e5e6".split()),
             ("r3k2r/pppq1ppp/2n2n2/3pp3/3PP3/2N2N2/PPPQ1PPP/R3K2R b KQkq - 4 8", []), ("r3k2r/8/8/8/8/8/8/R3K2R w Kq - 0 1", [])]
    # positions from the Yoshacadémie puzzle collection (Arsenal), solution moves played (history from a FEN)
    src = open(sys.argv[3], encoding="utf-8").read()
    data = json.loads(src[src.index("{"):src.rindex("}") + 1])
    for p in random.Random(3).sample(data["puzzles"], 40):
        try:
            b = chess.Board(p["fen"])
        except Exception:
            continue
        g = chess.pgn.read_game(io.StringIO('[FEN "%s"]\n[SetUp "1"]\n\n%s' % (p["fen"], p["pgn"])))
        coups = []
        for m in (g.mainline_moves() if g else []):
            if m not in b.legal_moves: break
            coups.append(m.uci()); b.push(m)
            if len(coups) >= 9: break
        if not b.is_game_over(): jeux.append((p["fen"], coups))
    return jeux


res = []
rnd = random.Random(11)
for fen, coups in parties():
    b = chess.Board(fen)
    for u in coups: b.push(chess.Move.from_uci(u))
    E = rnd.choice([1200, 1500, 1800, 2100, 2400, 2700]); Eo = E + rnd.choice([-200, 0, 150])
    enc = net.encode(b)
    planes = enc["planes"].numpy().reshape(112, 64)
    rr, extra = net.extra(E, Eo, side)
    bo = net.body(enc, E, Eo, side)
    f0, s0 = net.features_masked(enc, E)
    lp0, w0 = net.heads(enc, bo, f0, s0)
    legal = enc["legal"]
    v = valeurs(b.fen(), legal)
    f, s = net.features(enc, v, E)
    lp, w = net.heads(enc, bo, f, s)
    lpp, beta = T.blunder_penalty(lp, legal, v, E, "classical", cfg["blunder_penalty"])
    t = enc["transform"]
    idx = T.LT.castle_fix(net.net.vt[t:t + 1].cpu(), enc["planes"])[0, enc["mi"]]
    sq = net.net.sqt[t].cpu()[enc["mi"]]
    nz = np.nonzero(planes)
    res.append({"fen": fen, "coups": coups, "E": E, "Eo": Eo,
                "plans": [[int(a), int(c), float(planes[a, c])] for a, c in zip(*nz)],
                "extra": [float(x) for x in extra.view(-1)], "legal": legal,
                "idx": [int(x) for x in idx], "sqf": [int(x) for x in sq[:, 0]], "sqt": [int(x) for x in sq[:, 1]],
                "masque": {"logp": [float(x) for x in lp0], "wdl": [float(x) for x in w0], "top3": T.top_moves(legal, lp0, 3)},
                "valeurs": v, "feats": [[float(y) for y in r] for r in f], "summ": [float(x) for x in s.view(-1)],
                "final": {"logp": [float(x) for x in lp], "wdl": [float(x) for x in w], "beta": beta, "logp_penalise": [float(x) for x in lpp],
                          "coup": legal[int(np.argmax(lpp))]}})
json.dump(res, sys.stdout)
print(len(res), "positions", file=sys.stderr)
