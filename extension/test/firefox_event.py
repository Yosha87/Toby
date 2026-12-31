"""The games of the same event in a real Firefox: the local server plays Lichess (a player's games, the rounds, the PGNs).
python firefox_event.py FIREFOX GECKODRIVER EXT_DIR WWW_DIR OUT_DIR   (EXT_DIR: dist-firefox with http://localhost/* added to its matches; WWW_DIR: the fake page)"""
import functools, http.server, json, sys, threading, time, urllib.parse
from selenium import webdriver
from selenium.webdriver.common.by import By
from selenium.webdriver.firefox.options import Options
from selenium.webdriver.firefox.service import Service
ff, gd, ext, www, out = sys.argv[1:6]
asked = []
class H(http.server.SimpleHTTPRequestHandler):
    def log_message(self, *a): pass
    def do_GET(self):
        p = self.path
        if not p.startswith(("/broadcast/", "/api/")): return super().do_GET()
        asked.append(p); G = [dict(id=f"game000{n}", round=f"round00{n}", color="white") for n in (1, 2, 3)]
        t, b = ("application/json", json.dumps(dict(games=G))) if p.startswith("/broadcast/") else ("application/json", json.dumps(dict(rounds=[dict(id=g["round"], startsAt=i + 1) for i, g in enumerate(G)]))) if p.startswith("/api/broadcast/") else ("application/x-chess-pgn", '[Event "x"]\n\n1. b3 e5 2. Bb2 Nc6 *')
        self.send_response(200); self.send_header("Content-Type", t); self.end_headers(); self.wfile.write(b.encode())
    def end_headers(self): self.send_header("Cross-Origin-Opener-Policy", "same-origin"); self.send_header("Cross-Origin-Embedder-Policy", "credentialless"); super().end_headers()
srv = http.server.ThreadingHTTPServer(("localhost", 0), functools.partial(H, directory=www)); threading.Thread(target=srv.serve_forever, daemon=True).start()
o = Options(); o.binary_location = ff; o.add_argument("-headless")
d = webdriver.Firefox(options=o, service=Service(gd, service_args=["--allow-system-access"], log_output=out + "/gd.log"))
def go(tc, tour="tour0001"):
    t = [["White", "Doe, John"], ["Black", "Roe, Jane"], ["WhiteElo", "2600"], ["BlackElo", "2600"], ["TimeControl", tc], ["Date", "2026.12.30"], ["WhiteFideId", "123"]]
    d.switch_to.default_content(); d.get(f"http://localhost:{srv.server_port}/analysis/?" + urllib.parse.urlencode(dict(kind="broadcast", moves="e2e4 e7e5", ply=0, tags=json.dumps(t), tour=tour, chapter="game0003")))
    for _ in range(100):
        fr = d.find_elements(By.CSS_SELECTOR, "iframe.toby-ext-panel")
        if fr: d.switch_to.frame(fr[0]); return
        time.sleep(.2)
    raise SystemExit("no panel")
view = lambda: d.execute_script("""const q = s => document.querySelector(s); return { note: q('.plnote').textContent, all: q('.plall').textContent, msg: q('.msg').hidden ? '' : q('.msg').textContent.slice(0, 60),
  rows: [...document.querySelectorAll('tbody tr:not(.provisional):not(.est)')].filter(r => r.cells.length > 1).slice(0, 3).map(r => [r.cells[0], r.cells[1]].map(c => c.textContent.trim()).join(' ')) }""")
def until(ok, what, ms=240):
    t = time.time()
    while time.time() - t < ms:
        v = view()
        if "Toby runs in your browser" in v["msg"]:
            b = d.find_elements(By.XPATH, "//button[contains(., 'Download Toby')]")
            if b: b[0].click()
        if "could not start" in v["msg"]: break
        if ok(v): print(f"ok  {what} ({time.time() - t:.0f} s)", json.dumps(v, ensure_ascii=False), flush=True); return v
        time.sleep(.3)
    d.save_screenshot(out + "/fail.png"); raise SystemExit(f"BAD {what}: {v}")
b3 = lambda v: next((float(r.split()[1]) for r in v["rows"] if r.split()[0] == "b3"), 0.0)
try:
    d.install_addon(ext, temporary=True); d.set_window_size(1180, 900)
    go("180+2"); until(lambda v: b3(v) > 80 and "Doe, John: 2 games (2 in this event)" in v["note"], "blitz: the event's games", 400); assert len(asked) == 4, asked
    go("5400+30"); until(lambda v: 50 < b3(v) < 80, "classical: once each")
    n = len(asked); go("180+2", ""); until(lambda v: len(v["rows"]) == 3 and b3(v) < 20, "no tournament: unchanged"); assert len(asked) == n, asked
    print("all right")
finally: d.quit()
