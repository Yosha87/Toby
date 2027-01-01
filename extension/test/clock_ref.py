"""Reference of test/clock.mjs: the engine's own functions (toby2.py) on random inputs. python test/clock_ref.py TOBY_DIR OUT.json"""
import sys, json, random, math; sys.path.insert(0, sys.argv[1]); import toby2, numpy as np
r = random.Random(4); L, W = [], []
for _ in range(600):
    n = r.randint(1, 40); lp = np.array([r.uniform(-16, 0) for _ in range(n)]); lp -= math.log(np.exp(lp).sum()); M = [f"m{i}" for i in range(n)]; v = {m: r.choice((r.randint(-900, 300), 10000, -10000, r.randint(-60, 60))) for m in M}
    a = (r.randint(700, 2900), r.choice(("bullet", "blitz", "rapid", "classical")), r.randint(5, 60), r.choice((None, r.uniform(0, 30), r.uniform(0, 900))), r.choice((None, 0, 2))); q, s = toby2.losing_moves(lp, M, v, a[0], a[1], a[2], a[3], a[4]); L.append([M, lp.tolist(), v, *a, np.asarray(q).tolist(), toby2.network_reads_clock(a[1], a[0])])
    w = [r.random() for _ in range(3)]; w = [x / sum(w) for x in w]; c = [r.choice((None, 0, r.uniform(0, 600))) for _ in range(2)]; W.append([w, a[1], *c, a[4], list(toby2.clock_wdl(w, a[1], *c, a[4]))])
json.dump(dict(L=L, W=W), open(sys.argv[2], "w"))
