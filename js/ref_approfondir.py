"""Reference for test_approfondir.mjs: runs the published Toby package (go infinite, Deepening on, its default) with TOBY2_DUMP on a few
positions and keeps the engine's own numbers (the search's children and the deepened block).
Usage: python ref_approfondir.py PATH_TO_TOBY_EXECUTABLE out.jsonl"""
import subprocess, json, sys, time, os, threading, queue
# Kasparov - Topalov, Wijk aan Zee 1999 (the first 30 half-moves)
moves = ("e2e4 d7d6 d2d4 g8f6 b1c3 g7g6 c1e3 f8g7 d1d2 c7c6 f2f3 b7b5 g1e2 b8d7 e3h6 g7h6 d2h6 c8b7 a2a3 e7e5 e1c1 d8e7 c1b1 a7a6 "
         "e2c1 e8c8 c1b3 e5d4 d1d4 c6c5").split()
cases = [(12, 'Classical', 2400, 2300), (21, 'Classical', 1800, 1900), (30, 'Classical', 2700, 2650), (16, 'Rapid', 2000, 2000)]
exe, dump = sys.argv[1], os.path.abspath(sys.argv[2]); open(dump, 'w').close()
env = dict(os.environ, TOBY2_DUMP=dump)
p = subprocess.Popen([exe], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env, cwd=os.path.dirname(os.path.abspath(exe)))
q = queue.Queue()
threading.Thread(target=lambda: [q.put(l.rstrip()) for l in p.stdout], daemon=True).start()
def send(c): p.stdin.write(c + '\n'); p.stdin.flush()
def wait(pred, t):
    t0 = time.time()
    while time.time() - t0 < t:
        try: l = q.get(timeout=1)
        except queue.Empty: continue
        if 'error' in l.lower() or 'string toby' in l.lower(): print('  >', l[:200], flush=True)
        if pred(l): return l
    return None
send('uci'); wait(lambda l: l == 'uciok', 120)
res = []
for ply, tc, w, b in cases:
    send('ucinewgame'); send(f'setoption name Time Control value {tc}'); send(f'setoption name White Rating value {w}'); send(f'setoption name Black Rating value {b}')
    send('isready'); wait(lambda l: l == 'readyok', 600)
    send('position startpos moves ' + ' '.join(moves[:ply])); t0 = time.time(); send('go infinite')
    ok = wait(lambda l: 'toby deepened' in l, 900)
    send('stop'); wait(lambda l: l.startswith('bestmove'), 120)
    print(ply, tc, 'deepened' if ok else 'NO', round(time.time() - t0, 1), flush=True)
send('quit')
