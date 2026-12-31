"""The players' past games in a real Firefox (selenium, geckodriver), with the site's own packs.
python firefox_players.py FIREFOX GECKODRIVER EXT_DIR WWW_DIR OUT_DIR   (EXT_DIR: dist-firefox with http://localhost/* added to its matches; WWW_DIR: the fake page)"""
import functools, http.server, json, sys, threading, time, urllib.parse
from selenium import webdriver
from selenium.webdriver.common.by import By
from selenium.webdriver.firefox.options import Options
from selenium.webdriver.firefox.service import Service
ff, gd, ext, www, out = sys.argv[1:6]
class H(http.server.SimpleHTTPRequestHandler):
    def log_message(self, *a): pass
    def end_headers(self): self.send_header("Cross-Origin-Opener-Policy", "same-origin"); self.send_header("Cross-Origin-Embedder-Policy", "credentialless"); super().end_headers()
srv = http.server.ThreadingHTTPServer(("localhost", 0), functools.partial(H, directory=www)); threading.Thread(target=srv.serve_forever, daemon=True).start()
o = Options(); o.binary_location = ff; o.add_argument("-headless")
d = webdriver.Firefox(options=o, service=Service(gd, service_args=["--allow-system-access"], log_output=out + "/gd.log"))
def go(white, black, date, start=None):   # start: the round's start in ms, for a game without a date
    t = [["White", white], ["Black", black], ["WhiteElo", "2600"], ["BlackElo", "2830"], ["TimeControl", "900+10"]] + ([["Date", date]] if date else [])
    d.switch_to.default_content(); d.get(f"http://localhost:{srv.server_port}/analysis/?" + urllib.parse.urlencode(dict(kind="broadcast", moves="e2e4", ply=1, tags=json.dumps(t), **(dict(start=start) if start else {}))))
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
try:
    d.install_addon(ext, temporary=True); d.set_window_size(1180, 900)
    go("Doe, John", "Carlsen, Magnus", "2026.12.28")
    on = until(lambda v: len(v["rows"]) == 3 and "2556 games" in v["note"], "on, by default", 400)
    d.execute_script("document.querySelector('.gear').click()"); time.sleep(1); d.switch_to.default_content(); d.save_screenshot(out + "/firefox.png"); d.switch_to.frame(d.find_element(By.CSS_SELECTOR, "iframe.toby-ext-panel"))
    d.execute_script("document.querySelector('#players').click()"); off = until(lambda v: len(v["rows"]) == 3 and v["rows"][0] != on["rows"][0], "off")
    d.execute_script("document.querySelector('#players').click()"); until(lambda v: v["rows"] == on["rows"], "on again")
    go("Doe, John", "Carlsen, Magnus", None, 1798647420000); until(lambda v: v["rows"] == on["rows"] and "2556 games" in v["note"], "no date: the round's")
    d.execute_script("document.querySelector('.plall [data-a=all]').click()"); until(lambda v: "All players: " in v["all"] and "0 %" not in v["all"], "all players: started")
    until(lambda v: "on this computer" in v["all"], "all players: here", 700)
    go("Firouzja, Alireza", "Novikov, Roman", "2026.12.28"); until(lambda v: "Firouzja, Alireza: 2158 games · Novikov, Roman: not found" in v["note"], "another page, from the computer")
    d.execute_script("document.querySelector('.plall [data-a=remove]').click()"); until(lambda v: "Download all" in v["all"], "removed")
finally: d.quit()
