"""Frozen Accurate acceptance tests. The original CUDA-reference gates stay intact."""
import json
import logging
import os
import platform
import re
import shutil
import subprocess
import sys
import time
import tempfile
from pathlib import Path
import chess
import chess.engine

REPO = Path(__file__).resolve().parents[2]
ROOT = REPO / '.validation'
ROOT.mkdir(exist_ok=True)
for name in ('reports', 'logs'):
    (ROOT / name).mkdir(exist_ok=True)
package = Path(os.environ.get('TOBY_TEST_PACKAGE', str(REPO / 'dist/macos/Toby Chess')))
foreign_root = Path(tempfile.mkdtemp(prefix='toby-runtime-'))
relocated = foreign_root / 'Foreign user Ä' / 'Toby Accurate with spaces'
relocated.parent.mkdir()
foreign_home = foreign_root / 'home'; foreign_home.mkdir()
foreign_tmp = foreign_root / 'scratch'; foreign_tmp.mkdir()
if relocated.exists():
    shutil.rmtree(relocated)
shutil.copytree(package, relocated, symlinks=True)
blocked = [str(Path.home()), str(REPO / '.build'), str(REPO / 'nets'), str(package)]
brew = shutil.which('brew')
if brew:
    blocked.append(str(Path(brew).absolute().parent.parent))
profile = '(version 1)(allow default)(deny network*)(deny file-read* ' + ' '.join('(subpath ' + json.dumps(p) + ')' for p in blocked) + ')(deny file-write* (subpath ' + json.dumps(str(relocated)) + '))'
(ROOT / 'reports/portability.sb').write_text(profile + '\n')
env = {k: v for k, v in os.environ.items() if not k.startswith(('TOBY', 'PYTHON', 'DYLD', 'VIRTUAL_ENV'))}
env.update(PATH='/usr/bin:/bin', HOME=str(foreign_home), TMPDIR=str(foreign_tmp), PYTORCH_ENABLE_MPS_FALLBACK='0')
messages = []
class Capture(logging.Handler):
    def emit(self, record):
        messages.append(record.getMessage())
logger = logging.getLogger('chess.engine')
logger.setLevel(logging.DEBUG)
logger.addHandler(Capture())
report = {'version': '2.0-macos.2', 'macos': platform.mac_ver()[0], 'architecture': platform.machine(),
          'upstream': {'commit': (REPO / 'macos/UPSTREAM_COMMIT').read_text().strip(), 'repository': 'https://github.com/Yosha87/Toby'}, 'strict_foreign_environment': True, 'readonly_payload': True, 'network_disabled': True, 'fresh_home': True, 'denied_path_roles': ['developer-home', 'build-environment', 'source-network-directory', 'original-runtime-directory'] + (['package-manager-prefix'] if brew else []), 'tests': []}

def open_engine(name, extra_env=None):
    return chess.engine.SimpleEngine.popen_uci(['/usr/bin/sandbox-exec', '-p', profile, str(relocated / name)],
        env=dict(env, **(extra_env or {})), cwd=env['HOME'], timeout=180)

def paths():
    result = []
    for line in messages:
        marker = 'info string toby path '
        if marker in line:
            result.append(json.loads(line.split(marker, 1)[1]))
    return result

def no_errors():
    bad = [m for m in messages if any(w in m for w in ('Toby 2 unavailable', 'Toby 2 failed', 'Toby 2 Accurate is not available', 'Leela unavailable', 'Traceback'))]
    assert not bad, '\n'.join(bad)

e = open_engine('toby-accurate')
try:
    assert 'Accurate' in e.options['Toby 2 Product'].var
    begin = time.monotonic()
    e.ping()
    ready_seconds = time.monotonic() - begin
    assert any('self-check passed' in m for m in messages)
    assert any('to by' not in m and 'lc0 started' in m and '(metal,' in m for m in messages)
    report['accurate_ready_seconds'] = ready_seconds
    boards = [chess.Board(), chess.Board('r1b1k2r/p3ppbp/2pp2pn/4P2q/8/1N3N2/PPP2PPP/R1BQR1K1 b kq - 0 1')]
    for board in boards:
        messages.clear()
        e.configure({'White Rating': 2100, 'Black Rating': 1900, 'Time Control': 'Classical'})
        begin = time.monotonic()
        result = e.play(board, chess.engine.Limit(time=20), info=chess.engine.INFO_ALL)
        no_errors()
        pp = paths()
        assert result.move in board.legal_moves
        assert pp and pp[-1].get('head') == 'on', pp
        assert '1024 nodes metal' in pp[-1].get('leela', ''), pp[-1]
        assert pp[-1].get('values') not in ('masked', 'off'), pp[-1]
        row = {'product': 'Accurate', 'cadence': 'Classical', 'fen': board.fen(), 'bestmove': result.move.uci(),
               'seconds': time.monotonic() - begin, 'path': pp[-1]}
        report['tests'].append(row)
        print('Accurate Classical:', result.move, 'head ON, 1024-node Metal search,', round(row['seconds'], 3), 'seconds', flush=True)
    for mode in ('Rapid', 'Blitz'):
        messages.clear()
        e.configure({'Time Control': mode})
        result = e.play(chess.Board(), chess.engine.Limit(time=5))
        no_errors()
        pp = paths()
        assert pp[-1]['head'] == 'off', pp
        assert result.move in chess.Board().legal_moves
        report['tests'].append({'product': 'Accurate', 'cadence': mode, 'bestmove': result.move.uci(), 'head': 'off (upstream cadence rule)'})
    messages.clear()
    e.configure({'Toby 2 Product': 'Standard', 'Network Device': 'CPU', 'Time Control': 'Classical'})
    e.ping()
    result = e.play(chess.Board(), chess.engine.Limit(time=5))
    no_errors()
    assert result.move in chess.Board().legal_moves
    assert any("'device': 'cpu'" in m for m in messages)
    report['product_and_device_switch'] = 'Accurate/Metal -> Standard/CPU passed'
finally:
    e.quit()
    (ROOT / 'logs/frozen-accurate.log').write_text('\n'.join(messages) + '\n')

for launcher in ('toby-nibbler', 'toby-human', 'toby-accurate-human', 'toby-accurate-nibbler'):
    messages.clear()
    e = open_engine(launcher)
    try:
        e.ping()
        result = e.play(chess.Board(), chess.engine.Limit(time=20))
        no_errors()
        assert result.move in chess.Board().legal_moves
        if launcher in ('toby-accurate-nibbler', 'toby-accurate-human'):
            assert paths()[-1]['head'] == 'on'
        report['tests'].append({'launcher': launcher, 'bestmove': result.move.uci()})
        print('Passed launcher:', launcher, result.move, flush=True)
    finally:
        e.quit()
        (ROOT / 'logs' / (launcher + '-accurate-test.log')).write_text('\n'.join(messages) + '\n')

# A genuine probe failure must report Standard fallback; never claim an active head.
messages.clear()
e = open_engine('toby-accurate', {'TOBY_LC0': '/nonexistent/lc0'})
try:
    e.ping()
    result = e.play(chess.Board(), chess.engine.Limit(time=5))
    assert result.move in chess.Board().legal_moves
    assert any('Standard answers' in m for m in messages)
    assert not any(p.get('head') == 'on' for p in paths())
    report['reported_fallback_on_missing_lc0'] = True
finally:
    e.quit()

external = []
targets = {}
for path in relocated.rglob('*'):
    if path.is_symlink() or not path.is_file():
        continue
    with path.open('rb') as f:
        magic = f.read(4)
    if magic not in (b'\xcf\xfa\xed\xfe', b'\xca\xfe\xba\xbe', b'\xfe\xed\xfa\xcf'):
        continue
    libraries = subprocess.check_output(['/usr/bin/otool', '-L', str(path)], text=True)
    for line in libraries.splitlines()[1:]:
        if '(compatibility version' not in line:
            continue
        library = line.strip().split(' (')[0]
        if library.startswith('/') and not library.startswith(('/usr/lib/', '/System/Library/')):
            external.append((str(path.relative_to(relocated)), library))
    load = subprocess.check_output(['/usr/bin/vtool', '-show-build', str(path)], text=True)
    versions = re.findall(r'\bminos\s+(\d+(?:\.\d+)+)', load)
    if versions:
        targets[str(path.relative_to(relocated))] = max(versions, key=lambda x: tuple(map(int, x.split('.'))))
assert not external, external
highest = max(targets.values(), key=lambda x: tuple(map(int, x.split('.'))))
assert tuple(map(int, highest.split('.'))) <= (14, 0), highest
report['no_external_non_system_libraries'] = True
report['highest_macho_deployment_target'] = highest
subprocess.run(['/usr/bin/codesign', '--verify', '--strict', str(relocated / 'toby')], check=True)
subprocess.run(['/usr/bin/codesign', '--verify', '--strict', str(relocated / 'lc0/lc0')], check=True)
report['passed'] = True
(ROOT / 'reports/frozen-accurate.json').write_text(json.dumps(report, indent=2) + '\n')
print('PASS: Accurate Metal/head, Standard CPU, cadence rules, launchers, relocation and failure fallback', flush=True)

shutil.rmtree(foreign_root)
