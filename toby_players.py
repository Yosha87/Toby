"""Player history: Toby's prediction mixed with what this player already played in the same position, before the date of the game.

Two ways to say who plays:
  - the interface (Siby, or any program that knows the players) gives one text file per player;
  - or the player's name is typed in the options White Player / Black Player: Toby then downloads the small pack that holds this player
    from toby.tribychess.org (past games from Gaby, gaby.tribychess.org) and keeps it. Nothing is downloaded without a name. The site's
    manifest.json gives two dates: `version`, the base packs (made again once or twice a year), and `recent`, the games added since (once a
    month, small files): only what has a new date is downloaded again. Download All Players takes everything once; an update is then one small file.
    Namesakes: the year of birth or the FIDE id after the name ("Novikov, Roman 2004", "Novikov, Roman 34119474"). A name that several
    players share is not used: Toby lists them instead. Without a game date, today's date is used.
File: UTF-8, one game per line, `YYYYMMDD<TAB>w|b<TAB>e2e4 e7e5 ...`
  - the game's date; unknown day or month: 00 (20190000, 20190500); a game without a year is ignored;
  - the colour the player had in it;
  - its first moves in UCI coordinates from the normal starting position (castling e1g1); more than PLIES half-moves are not read;
  - optionally a fourth column, `e`: a game of the same event, played before the one on the board (an earlier round, even on the same day).
Lines starting with # are comments.

Rules:
  - only games played before the day of the game on the board. A game dated by its year (or month) alone counts from the next year (month);
  - only the YEARS years before that day, each game counting half as much every HALF_LIFE days;
  - p = (n(move) + WEIGHT * p_Toby) / (n + WEIGHT), n being the weighted games in which the player had this position with this colour.
    Unknown position, no file or no date: Toby's own prediction, unchanged;
  - a game of the same event (`e`) counts whatever its date, EVENT times in rapid, blitz and bullet, once in classical.
Measured on the World Rapid Championships 2026: see nn/tactics/RESULTS.md in the development repository."""
import calendar
import datetime
import gzip
import json
import math
import os
import re
import shutil
import threading
import time
import unicodedata
import urllib.error
import urllib.request

import chess

PLIES = 40
YEARS = 10
HALF_LIFE = 548.0   # days (18 months)
WEIGHT = 1.0
EVENT = 10.0   # a game of the same event, rapid and faster
MAX_LINES = 60000
PACKS = os.environ.get("TOBY_PLAYERS_URL", "https://toby.tribychess.org/players/v1/")
LOOK = 7 * 86400   # seconds before the site is asked again whether newer games are there


def parse_day(s):
    """'2019.05.17', '20190517', '2019.??.??' -> (year, month, day), 0 when unknown; None without a year."""
    s = str(s or "").strip()
    p = s.replace("-", ".").replace("/", ".").split(".") if any(c in s for c in ".-/") else [s[:4], s[4:6], s[6:8]]
    v = [int(x) if x.isdigit() else 0 for x in (p + ["", ""])[:3]]
    if not 1400 < v[0] < 2200:
        return None
    m = v[1] if 1 <= v[1] <= 12 else 0
    d = v[2] if m and 1 <= v[2] <= calendar.monthrange(v[0], m)[1] else 0
    return v[0], m, d


def last_day(d):
    """The last day the game may have been played (as an ordinal)."""
    y, m, j = d
    m2 = m or 12
    return datetime.date(y, m2, j or calendar.monthrange(y, m2)[1]).toordinal()


def first_day(d):
    """The first day the game may have been played (as an ordinal)."""
    y, m, j = d
    return datetime.date(y, m or 1, j or 1).toordinal()


def key(board):
    """Pieces and side to move: transpositions meet."""
    return board.board_fen() + (" w" if board.turn else " b")


class History:
    """One player's games: {(colour, position): {move: [last possible day of each game; None = a game of the same event]}}."""

    def __init__(self, lines):
        games, event = [], set()
        for n, l in enumerate(lines):
            if n >= MAX_LINES:
                break
            t = l.rstrip("\r\n").split("\t")
            if l.startswith("#") or len(t) < 3 or t[1] not in ("w", "b"):
                continue
            d, mv, e = parse_day(t[0]), t[2].split()[:PLIES], len(t) > 3 and t[3].strip() == "e"
            if e:
                event.add((tuple(mv), t[1] == "w"))
            if d or e:
                games.append((mv, t[1] == "w", None if e else last_day(d)))
        if event:   # (the same game may also be among the past games: counted once)
            games = [g for g in games if g[2] is None or (tuple(g[0]), g[1]) not in event]
        self.games, self.event = len(games), sum(g[2] is None for g in games)
        self.pos = {}
        games.sort(key=lambda g: g[0])
        board, path, keys = chess.Board(), [], [key(chess.Board())]   # sorted games share their first moves: few moves to replay
        for mv, white, day in games:
            j = 0
            while j < len(path) and j < len(mv) and path[j] == mv[j]:
                j += 1
            while len(path) > j:
                board.pop()
                path.pop()
                keys.pop()
            for u in mv[j:]:
                try:
                    board.push_uci(u)   # refuses an illegal move: the rest of that game is dropped
                except ValueError:
                    break
                path.append(u)
                keys.append(key(board))
            for i in range(0 if white else 1, len(path), 2):
                self.pos.setdefault((white, keys[i]), {}).setdefault(path[i], []).append(day)

    def counts(self, board, today, event=EVENT):
        """{move: weighted games} for the side to move, from the games before `today` (ordinal of the first possible day); event: weight of a
        game of the same event."""
        res = {}
        for u, days in self.pos.get((board.turn, key(board)), {}).items():
            w = sum(event if d is None else 0.5 ** ((today - d) / HALF_LIFE) for d in days if d is None or (d < today and today - d <= 365.25 * YEARS))
            if w > 0:
                res[u] = w
        return res


def mix(legal, logp, counts):
    """Toby's log-probabilities (same order as legal) mixed with the counts -> (log-probabilities, weighted games used)."""
    c = [counts.get(u, 0.0) for u in legal]
    n = sum(c)
    if n <= 0:
        return logp, 0.0
    return [math.log(max((x + WEIGHT * math.exp(float(l))) / (n + WEIGHT), 1e-12)) for x, l in zip(c, logp)], n


def name_key(name):
    """'Carlsen, Magnus' and 'Magnus Carlsen' -> 'carlsen magnus': accents removed, lower case, words sorted."""
    s = "".join(c for c in unicodedata.normalize("NFKD", name) if not unicodedata.combining(c)).lower()
    return " ".join(sorted(re.findall(r"[a-z0-9]+", s)))


def pack_of(name):
    """The pack that holds a player: FNV-1a of the key, 12 bits (4,096 packs)."""
    h = 0x811C9DC5
    for b in name_key(name).encode():
        h = ((h ^ b) * 0x01000193) & 0xFFFFFFFF
    return f"{h & 4095:03x}"


def parse_player(typed):
    """'Novikov, Roman (*2004)', 'Novikov, Roman 34119474' -> (name, year of birth or None, FIDE id or None)."""
    ids = re.findall(r"(?<!\d)\d{5,}(?!\d)", typed)
    years = re.findall(r"(?<!\d)(?:19|20)\d\d(?!\d)", typed)
    name = re.sub(r"[(*)]", " ", re.sub(r"\d{4,}", " ", re.sub(r"(?i)\b(?:fide\W*)?(?:id\W*)?(?=\d{5,})", " ", typed)))
    return " ".join(name.split()), int(years[0]) if years else None, ids[0] if ids else None


def players_named(text, name):
    """The players of a pack with this name: [(FIDE id, Gaby's name, lines of games)]; a player's blocks (base, recent games) are put together.
    Gaby marks namesakes: 'Novikov, Roman (*2004)'."""
    k, res = name_key(name), {}
    for b in ("\n" + text).split("\n@")[1:]:
        head, _, games = b.partition("\n")
        t = head.split("\t")
        if len(t) >= 2 and name_key(re.sub(r"\s*\([^()]*\)\s*$", "", t[1])) == k:
            who = t[1] if t[0] == "0" else t[0]
            res[who] = (t[0], t[1], (res[who][2] + "\n" if who in res else "") + games)
    return list(res.values())


def choose(found, year, fide):
    """The one player meant, or None."""
    if fide:
        same = [p for p in found if p[0] == fide]
        if same or any(p[0] != "0" for p in found):
            return same[0] if len(same) == 1 else None
    if year:
        same = [p for p in found if re.search(rf"\(\*{year}\)\s*$", p[1])]
        if same or any(re.search(r"\(\*\d{4}\)\s*$", p[1]) for p in found):
            found = same
    return found[0] if len(found) == 1 else None


def cache_dir():
    base = os.environ.get("LOCALAPPDATA") if os.name == "nt" else None
    return os.path.join(base, "Toby", "players") if base else os.path.join(os.path.expanduser("~"), ".cache", "toby", "players")


def _get(name, timeout=8):
    """A file of the site; None when it does not exist."""
    try:
        with urllib.request.urlopen(urllib.request.Request(PACKS + name, headers={"User-Agent": "Toby"}), timeout=timeout) as r:
            return r.read()
    except urllib.error.HTTPError as exc:
        if exc.code == 404:
            return None
        raise


def _write(path, data):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = f"{path}.{os.getpid()}.{threading.get_ident()}.tmp"
    with open(tmp, "wb") as f:
        f.write(data)
    os.replace(tmp, path)


def _here(*parts):
    return os.path.join(cache_dir(), *parts)


def _json(path):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def manifest(fresh=False):
    """{'version': ..., 'recent': ...}: from the site at most every LOOK seconds, else the last one kept; {} when there is none."""
    path = _here("manifest.json")
    try:
        if not fresh and time.time() - os.path.getmtime(path) < LOOK and _json(path):
            return _json(path)
    except OSError:
        pass
    try:
        data = _get("manifest.json")
        m = json.loads(data)
        if not re.fullmatch(r"[\w.-]+", str(m["version"])) or not re.fullmatch(r"[\w.-]*", str(m.get("recent") or "")):   # (they name folders)
            raise ValueError("manifest")
    except Exception:  # noqa: BLE001   (no internet: what is on the computer)
        return _json(path) or {}
    try:
        _write(path, data)
    except OSError:
        pass
    return m


def _file(name, folder):
    """A pack as text: from this folder of the computer, else from the site; another folder's (older) copy when the site does not answer."""
    path = _here(folder, name)
    if not os.path.exists(path):
        try:
            data = _get(name)
            if data is None:
                return ""
            try:
                _write(path, data)
            except OSError:
                return gzip.decompress(data).decode("utf-8")
        except Exception:  # noqa: BLE001
            try:
                old = [f for f in sorted(os.listdir(cache_dir()), reverse=True) if os.path.exists(_here(f, name))]
            except OSError:
                old = []
            if not old:
                raise
            path = _here(old[0], name)
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return f.read()


def pack_text(pack):
    """A pack and its recent games. '' : no such pack."""
    a = _json(_here("all.json"))
    m = manifest()
    if a and (not m or m["version"] == a["version"]):   # (everything is here: only the recent games may be asked for, in one file)
        path = _here(a["version"], pack + ".gz")
        base = gzip.open(path, "rt", encoding="utf-8").read() if os.path.exists(path) else ""
        if m.get("recent") and m["recent"] != a.get("recent"):
            try:
                a = take_recent(a, m)
            except Exception:  # noqa: BLE001   (the former ones stay)
                pass
        if a.get("recent"):
            with gzip.open(_here("recent-" + a["recent"] + ".gz"), "rt", encoding="utf-8") as f:
                base += "\n" + ("\n" + f.read() + "\n#").partition(f"\n#{pack}\n")[2].partition("\n#")[0]
        return base
    base = _file(pack + ".gz", m.get("version", "unknown"))
    if m.get("recent"):
        try:
            base += "\n" + _file("recent/" + pack + ".gz", "recent-" + m["recent"])
        except Exception:  # noqa: BLE001
            pass
    return base


def take_recent(a, m):
    data = _get("recent.gz", timeout=60)
    gzip.decompress(data)   # (complete?)
    _write(_here("recent-" + m["recent"] + ".gz"), data)
    new = {"version": a["version"], "recent": m["recent"]}
    _write(_here("all.json"), json.dumps(new).encode())
    tidy(m)
    return new


def tidy(m):
    """Removes the former versions, only among the files and folders this module names."""
    keep = {m["version"], "recent-" + (m.get("recent") or ""), "recent-" + (m.get("recent") or "") + ".gz"}
    for f in os.listdir(cache_dir()):
        p = _here(f)
        if f in keep or not re.fullmatch(r"(recent-)?\d{4}-\d\d-\d\d(\.gz)?", f):
            continue
        shutil.rmtree(p, ignore_errors=True) if os.path.isdir(p) else os.remove(p)


def download_everything(progress):
    """Every pack of the present version (those already here are not downloaded again), then the recent games."""
    from concurrent.futures import ThreadPoolExecutor
    m = manifest(fresh=True)
    if not m:
        raise OSError("the site does not answer")

    def one(i):
        name = f"{i:03x}.gz"
        if os.path.exists(_here(m["version"], name)):
            return
        for t in range(3):
            try:
                data = _get(name, timeout=20)
                break
            except OSError:
                if t == 2:
                    raise
                time.sleep(1 + t)
        if data is not None:
            _write(_here(m["version"], name), data)
    with ThreadPoolExecutor(8) as ex:
        for k, _ in enumerate(ex.map(one, range(4096)), 1):
            progress(k)
    a = {"version": m["version"], "recent": ""}
    if m.get("recent"):
        take_recent(a, m)
    else:
        _write(_here("all.json"), json.dumps(a).encode())
        tidy(m)


class Players:
    """The two players' past games, from the interface's files or from a typed name, read in the background and kept."""

    def __init__(self, say=None):
        self.on, self.date, self._box, self._told = True, None, {}, set()
        self.files, self.names = {True: "", False: ""}, {True: "", False: ""}
        self.say = say or (lambda text: None)   # (one line for the user)

    def set_file(self, white, path):
        path = "" if path in ("", "<empty>") else path
        self.files[white] = path
        if path:
            self._file(path)

    def set_name(self, white, typed):
        typed = "" if typed in ("", "<empty>") else " ".join(typed.split())
        self.names[white] = typed
        if typed and self.on:
            self._name(typed)

    def download_all(self):
        """Every player's pack at once (467 MB): afterwards Toby needs no internet for the names. Started again, it goes on where it stopped."""
        if getattr(self, "_all", None) and self._all.is_alive():
            self.say("players: the download is already running")
            return

        def run():
            st = {"k": 0, "t": time.time()}

            def progress(k):
                st["k"] = k
                if time.time() - st["t"] > 5:
                    st["t"] = time.time()
                    self.say(f"players: {100 * k // 4096} % downloaded")
            try:
                download_everything(progress)
                self.say(f"players: all here, in {cache_dir()}")
            except Exception as exc:  # noqa: BLE001
                self.say(f"players: the download stopped at {100 * st['k'] // 4096} % ({type(exc).__name__}); press the button again to go on")
        self._all = threading.Thread(target=run, daemon=True)
        self._all.start()

    def _run(self, key, sig, work):
        b = {"sig": sig, "h": None, "word": None, "ev": threading.Event(), "at": time.time()}
        self._box.pop(key, None)
        for k in list(self._box)[:max(0, len(self._box) - 5)]:
            del self._box[k]
        self._box[key] = b

        def run():
            try:
                work(b)
            except Exception as exc:  # noqa: BLE001
                b["word"] = f"not available ({type(exc).__name__})"
                b["failed"] = True
            if b["word"] and key[0] == "name":
                self.say(f"player {key[1]}: {b['word']}")
            b["ev"].set()
        threading.Thread(target=run, daemon=True).start()
        return b

    def _file(self, path):
        try:
            st = os.stat(path)
        except OSError:
            self._box.pop(("file", path), None)
            return None
        sig = (st.st_mtime_ns, st.st_size)
        b = self._box.get(("file", path))
        if b is None or b["sig"] != sig:
            def work(b):
                with open(path, encoding="utf-8", errors="replace") as f:
                    b["h"] = History(f)
            b = self._run(("file", path), sig, work)
        return b

    def _name(self, typed):
        b = self._box.get(("name", typed))
        if b is None or (b.get("failed") and time.time() - b["at"] > 60):
            def work(b):
                name, year, fide = parse_player(typed)
                if not name_key(name):
                    b["word"] = "type the name, then the year of birth or the FIDE id if needed"
                    return
                found = players_named(pack_text(pack_of(name)), name)
                p = choose(found, year, fide)
                if p:
                    b["h"] = History(p[2].split("\n"))
                    b["who"] = (p[1], f"FIDE id {p[0]}, {b['h'].games} games" if p[0] != "0" else f"{b['h'].games} games")   # said by _tell, with the date
                elif not found:
                    b["word"] = "not found, Toby plays without past games"
                else:
                    who = "; ".join(f"{n} FIDE id {i}" for i, n, _ in found[:8])
                    b["word"] = f"which one? Add the year of birth or the FIDE id: {who}"
            b = self._run(("name", typed), None, work)
        return b

    def _tell(self, b):
        """One line per player and date, at the first analysis: who was found, and up to when the games count."""
        name, what = b["who"]
        if (name, what, self.date) not in self._told:
            self._told.add((name, what, self.date))
            until = "only those before {}.{:02d}.{:02d} count".format(self.date[0], self.date[1] or 1, self.date[2] or 1) if self.date \
                else "up to today (old game? set Game Date)"
            self.say(f"player {name}: {what}, {until}")

    def apply(self, board, legal, logp, timeout=10.0, fast=False):
        """fast: rapid, blitz or bullet. -> (log-probabilities, a word for the info line); unchanged when nothing applies."""
        if not self.on or not (any(self.files.values()) or any(self.names.values())):   # nobody given: exactly Toby without this option
            return logp, None
        path, typed = self.files[board.turn], self.names[board.turn]
        date = self.date
        if path:
            b = self._file(path)
        elif typed:
            b, date = self._name(typed), date or datetime.date.today().timetuple()[:3]
        else:
            return logp, "no past games for this player"
        if not date:
            return logp, "no game date"
        if b is None or not b["ev"].wait(timeout) or b["h"] is None:
            return logp, "file not readable" if path else (b["word"] or "still loading")
        if not path:
            self._tell(b)
        lp, n = mix(legal, logp, b["h"].counts(board, first_day(date), EVENT if fast else 1.0))
        return lp, f"{n:.2f} weighted games" if n else "position not met"
