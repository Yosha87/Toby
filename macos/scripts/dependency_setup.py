"""Consent-gated, project-local build dependencies for Toby (AGPL-3.0)."""
import configparser
import hashlib
import json
import os
import shlex
import shutil
import subprocess
import sys
import tarfile
import urllib.request
import urllib.error
from pathlib import Path

UV_VERSION = '0.12.23'
UV_URL = 'https://github.com/astral-sh/uv/releases/download/' + UV_VERSION + '/uv-aarch64-apple-darwin.tar.gz'
UV_SHA256 = '50487ae565ccd96e499056b4674d438f4c53170202617b4c759defe0c6a1b544'
PYTHON_VERSION = '3.12.15'
APPLE_TOOLS = ('/usr/bin/git', '/usr/bin/codesign', '/usr/bin/ditto', '/usr/bin/pkgbuild', '/usr/sbin/pkgutil', '/usr/bin/otool')


class Consent:
    def __init__(self, stream=None, reader=None):
        self.stream = sys.stdin if stream is None else stream
        self.reader = input if reader is None else reader

    def require(self, label, details):
        print('\n' + label + '\n' + details, flush=True)
        if not self.stream.isatty():
            raise SystemExit('Interaktive Zustimmung erforderlich; nichts für diesen Schritt heruntergeladen oder installiert.')
        try:
            answer = self.reader('Diesen Schritt erlauben? [j/N] ').strip().casefold()
        except (EOFError, KeyboardInterrupt):
            raise SystemExit('Abgebrochen: keine Zustimmung.')
        if answer not in ('j', 'ja', 'y', 'yes'):
            raise SystemExit('Abgebrochen: Schritt nicht genehmigt.')


def command(args, **kw):
    print('Running:', shlex.join(list(map(str, args))), flush=True)
    return subprocess.run(list(map(str, args)), check=True, **kw)


def apple_issues():
    issues = [p for p in APPLE_TOOLS if not Path(p).is_file()]
    for args in (['/usr/bin/xcode-select', '-p'], ['/usr/bin/xcrun', '--find', 'clang'], ['/usr/bin/xcrun', '--show-sdk-path']):
        if subprocess.run(args, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode:
            issues.append('Apple Command Line Tools / macOS SDK')
            break
    return issues


def ensure_apple(consent):
    if not apple_issues():
        return
    consent.require('Apple-Entwicklerwerkzeuge fehlen oder sind unvollständig.',
                    'Quelle: Apple. Befehl: xcode-select --install. Native Lizenz-/Administratorbestätigungen müssen Sie selbst ausführen.')
    command(['/usr/bin/xcode-select', '--install'])
    try:
        input('Apple-Installation abschließen; dann Enter drücken (Strg-C bricht ab): ')
    except (EOFError, KeyboardInterrupt):
        raise SystemExit('Abgebrochen; nach abgeschlossener Apple-Installation erneut starten.')
    if apple_issues():
        raise SystemExit('Apple-Werkzeuge noch unvollständig. Installation abschließen und erneut starten.')


def fetch(url, path, consent, label=None):
    path = Path(path)
    consent.require(label or ('Download: ' + path.name), 'Quelle: ' + url + '\nZiel: ' + str(path))
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.part')
    request = urllib.request.Request(url, headers={'User-Agent': 'Toby-macOS-port/2.0'})
    with urllib.request.urlopen(request, timeout=120) as response, tmp.open('wb') as out:
        shutil.copyfileobj(response, out)
    tmp.replace(path)


def uv_binary(work, consent):
    local = work / 'bootstrap/bin/uv'
    def supported(path):
        try:
            result = subprocess.run([str(path), '--version'], capture_output=True, text=True, timeout=10)
            return result.returncode == 0 and result.stdout.split()[:2] == ['uv', UV_VERSION]
        except (OSError, subprocess.TimeoutExpired):
            return False
    if local.is_file() and supported(local):
        return local
    found = shutil.which('uv')
    if found and supported(found):
        return Path(found)
    archive = work / 'bootstrap/download/uv.tar.gz'
    fetch(UV_URL, archive, consent, 'uv ' + UV_VERSION + ' projektlokal installieren')
    if hashlib.sha256(archive.read_bytes()).hexdigest() != UV_SHA256:
        raise SystemExit('uv-Prüfsumme stimmt nicht; kein heruntergeladener Code ausgeführt.')
    unpack = archive.parent
    with tarfile.open(archive) as source:
        source.extractall(unpack, filter='data')
    local.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(unpack / 'uv-aarch64-apple-darwin/uv', local)
    local.chmod(0o755)
    return local


def requirements(path):
    return [s.strip() for s in path.read_text().splitlines() if s.strip() and not s.lstrip().startswith('#')]


def versions(python):
    code = 'import importlib.metadata as m,json,sys; print(json.dumps({"venv":sys.prefix!=sys.base_prefix,"version":list(sys.version_info[:2]),"packages":{d.metadata["Name"].lower().replace("_","-"):d.version for d in m.distributions()}}))'
    return json.loads(subprocess.check_output([str(python), '-B', '-c', code], text=True))


def missing_requirements(python, locked):
    data = versions(python)
    if not data['venv']:
        raise SystemExit('Das Build-Python muss eine virtuelle Umgebung sein; System-/globale Python-Installationen werden nicht verändert.')
    if data['version'] != [3, 12]:
        raise SystemExit('Die gepinnten Build-Pakete benötigen eine Python-3.12-venv. Ohne --python eine passende projektlokale Umgebung erstellen.')
    missing = []
    for requirement in locked:
        name, version = requirement.split('==', 1)
        installed = data['packages'].get(name.lower().replace('_', '-'))
        if installed != version:
            missing.append((requirement, installed))
    # Sdist builds use only these explicitly approved local build requirements.
    order = {'packaging': 0, 'setuptools': 1, 'wheel': 2}
    return sorted(missing, key=lambda x: order.get(x[0].split('==')[0], 3))


def check_dependencies(repo, work, python=None):
    missing = apple_issues()
    candidate = Path(python).absolute() if python else work / 'venv/bin/python'
    if not candidate.is_file():
        missing.append('projektlokale Python-Build-Umgebung')
    else:
        missing += [r for r, _ in missing_requirements(candidate, requirements(repo / 'macos/requirements-lock.txt'))]
    if missing:
        print('Fehlend: ' + ', '.join(missing))
        return False
    print('Alle Build-Abhängigkeiten sind vorhanden; nichts installiert.')
    return True


def environment(repo, work, python, consent):
    ensure_apple(consent)
    locked = requirements(repo / 'macos/requirements-lock.txt')
    env = {k: v for k, v in os.environ.items() if k not in ('UV_INDEX', 'UV_INDEX_URL', 'UV_EXTRA_INDEX_URL', 'PIP_INDEX_URL', 'PIP_EXTRA_INDEX_URL')}
    env.update(UV_PYTHON_INSTALL_DIR=str(work / 'python'), UV_CACHE_DIR=str(work / 'uv-cache'))
    target = Path(python).absolute() if python else work / 'venv/bin/python'
    uv = None
    if not target.is_file():
        if python:
            raise SystemExit('Die angegebene Python-Umgebung existiert nicht. Ohne --python eine neue projektlokale Umgebung erstellen.')
        uv = uv_binary(work, consent)
        found = list((work / 'python').glob('cpython-' + PYTHON_VERSION + '-macos-aarch64-*/bin/python3.12'))
        if not found:
            consent.require('Portables CPython ' + PYTHON_VERSION + ' fehlt.',
                            'Quelle: Astral python-build-standalone über uv. Ziel: .build/macos/python. Befehl: uv python install ' + PYTHON_VERSION + ' --no-bin.')
            command([uv, 'python', 'install', PYTHON_VERSION, '--no-bin'], env=env)
            found = list((work / 'python').glob('cpython-' + PYTHON_VERSION + '-macos-aarch64-*/bin/python3.12'))
        if len(found) != 1:
            raise SystemExit('Projektlokales CPython nicht eindeutig gefunden.')
        command([uv, 'venv', '--no-python-downloads', '--python', found[0], work / 'venv'], env=env)
    missing = missing_requirements(target, locked)
    if missing:
        uv = uv or uv_binary(work, consent)
    for requirement, installed in missing:
        install = [uv, 'pip', 'install', '--python', target, '--no-deps', '--no-build-isolation', '--no-config', '--default-index', 'https://pypi.org/simple', requirement]
        consent.require('Python-Paket ' + requirement + ' fehlt in der Build-Umgebung.' if installed is None else
                        'Python-Paket ' + requirement + ' benötigt (aktuell ' + installed + ').',
                        'Quelle: PyPI. Ziel: ' + str(target.parent.parent) + '\nBefehl: ' + shlex.join(list(map(str, install))))
        command(install, env=env)
    if missing_requirements(target, locked):
        raise SystemExit('Nicht alle genehmigten Pakete konnten installiert werden.')
    if uv:
        command([uv, 'pip', 'check', '--python', target], env=env)
    os.environ['PATH'] = str(target.parent) + os.pathsep + os.environ.get('PATH', '')
    return target


def prefetch_lc0(source, consent):
    """The pinned Metal-only build needs Abseil; Meson itself may not download."""
    wrap = source / 'subprojects/abseil-cpp.wrap'
    config = configparser.ConfigParser(interpolation=None)
    config.read(wrap)
    data = config['wrap-file']
    if (source / 'subprojects' / data['directory']).is_dir():
        return
    archive = source / 'subprojects/packagecache' / data['source_filename']
    if not archive.exists():
        try:
            fetch(data['source_url'], archive, consent, 'Abseil C++ für den Lc0-Build herunterladen')
        except (urllib.error.HTTPError, urllib.error.URLError):
            fallback = data.get('source_fallback_url')
            if not fallback:
                raise
            fetch(fallback, archive, consent, 'Abseil-Ersatzquelle nach fehlgeschlagenem Download verwenden')
    if hashlib.sha256(archive.read_bytes()).hexdigest() != data['source_hash']:
        raise SystemExit('Abseil-Prüfsumme stimmt nicht; Meson wird nicht gestartet.')
