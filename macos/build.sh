#!/bin/bash
# Python-free macOS entry point. Toby / this port: AGPL-3.0.
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "$0")" && pwd)"
REPO="$(cd -- "$SCRIPT_DIR/.." && pwd)"
WORK="$REPO/.build/macos"
UV_VERSION=0.12.23
UV_SHA256=50487ae565ccd96e499056b4674d438f4c53170202617b4c759defe0c6a1b544
UV_URL="https://github.com/astral-sh/uv/releases/download/$UV_VERSION/uv-aarch64-apple-darwin.tar.gz"
CHECK_ONLY=0
CUSTOM_PYTHON=""
BUILD_ARGS=("$@")

fail() { printf '%s\n' "$*" >&2; exit 1; }
approve() {
    printf '\n%s\n' "$1" >&2
    [[ -t 0 ]] || fail 'Keine interaktive Zustimmung möglich. Es wurde nichts für diesen Schritt installiert.'
    printf 'Diesen Schritt erlauben? [j/N] ' >&2
    local answer
    IFS= read -r answer || fail 'Abgebrochen: keine Zustimmung.'
    case "$answer" in j|J|ja|Ja|JA|y|Y|yes|Yes|YES) return 0;; *) fail 'Abgebrochen: Installation nicht genehmigt.';; esac
}
apple_ready() {
    /usr/bin/xcode-select -p >/dev/null 2>&1 &&
    /usr/bin/xcrun --find clang >/dev/null 2>&1 &&
    /usr/bin/xcrun --show-sdk-path >/dev/null 2>&1 &&
    [[ -x /usr/bin/git && -x /usr/bin/pkgbuild && -x /usr/bin/codesign && -x /usr/bin/ditto ]]
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --help|-h)
            printf '%s\n' 'Aufruf: bash macos/build.sh [Build-Optionen]' \
              'Fehlende Werkzeuge und Pakete werden nur nach einzelner Zustimmung installiert.' \
              '--check-dependencies: nur prüfen, nichts herunterladen/installieren.' \
              '--python PFAD: vorhandene Build-venv verwenden.' \
              '--package-only, --assets-from, --lc0, --lc0-source, --stockfish, --stockfish-source: siehe macos/docs/BUILD.md.'
            exit 0;;
        --check-dependencies) CHECK_ONLY=1; shift;;
        --python) [[ $# -ge 2 ]] || fail '--python benötigt einen Pfad.'; CUSTOM_PYTHON="$2"; shift 2;;
        *) shift;;
    esac
done

[[ "$(/usr/bin/uname -s)" == Darwin && "$(/usr/bin/uname -m)" == arm64 ]] || fail 'Dieser Build benötigt einen Apple-Silicon-Mac.'
OS_MAJOR="$(/usr/bin/sw_vers -productVersion | /usr/bin/cut -d. -f1)"
[[ "$OS_MAJOR" -ge 14 ]] || fail 'macOS 14 oder neuer ist erforderlich.'

if ! apple_ready; then
    [[ "$CHECK_ONLY" -eq 0 ]] || fail 'Fehlend/unvollständig: Xcode Command Line Tools und macOS-SDK.'
    approve 'Xcode Command Line Tools / macOS-SDK fehlen. Quelle: Apples Installer. Befehl: xcode-select --install. Apples eigene Lizenz-/Administratorbestätigung bleibt zusätzlich erforderlich.'
    /usr/bin/xcode-select --install || fail 'Apple-Installer konnte nicht gestartet werden. Bitte die Entwicklerwerkzeuge über Apple installieren und erneut starten.'
    printf 'Installation im Apple-Fenster abschließen; anschließend hier Enter drücken (Strg-C bricht ab): ' >&2
    IFS= read -r _
    apple_ready || fail 'Die Apple-Werkzeuge sind noch nicht vollständig vorhanden. Nach der Installation erneut starten.'
fi

RUNNER=""
if [[ -n "$CUSTOM_PYTHON" ]]; then
    [[ -x "$CUSTOM_PYTHON" ]] || fail 'Die angegebene Python-Umgebung existiert nicht oder ist nicht ausführbar.'
    RUNNER="$CUSTOM_PYTHON"
else
    for candidate in "$WORK"/python/cpython-3.12.15-macos-aarch64-*/bin/python3.12; do
        if [[ -x "$candidate" ]]; then RUNNER="$candidate"; break; fi
    done
fi

if [[ -z "$RUNNER" ]]; then
    UV="$WORK/bootstrap/bin/uv"
    if [[ ! -x "$UV" ]]; then UV="$(command -v uv || true)"; fi
    if [[ -n "$UV" ]]; then
        FOUND_UV_VERSION="$("$UV" --version 2>/dev/null || true)"
        case "$FOUND_UV_VERSION" in "uv $UV_VERSION"|"uv $UV_VERSION "*) ;; *) UV="";; esac
    fi
    if [[ -z "$UV" ]]; then
        [[ "$CHECK_ONLY" -eq 0 ]] || fail 'Fehlend: uv und projektlokales Python. Installation mit Zustimmung: bash macos/build.sh'
        approve "uv $UV_VERSION fehlt. Quelle: $UV_URL. SHA-256 wird geprüft. Ziel: .build/macos/bootstrap/bin (nur dieses Projekt; keine Shell-Profiländerung)."
        STAGE="$WORK/bootstrap/download"; /bin/mkdir -p "$STAGE" "$WORK/bootstrap/bin"
        /usr/bin/curl --fail --location --proto '=https' --tlsv1.2 --output "$STAGE/uv.tar.gz" "$UV_URL"
        ACTUAL="$(/usr/bin/shasum -a 256 "$STAGE/uv.tar.gz" | /usr/bin/cut -d' ' -f1)"
        [[ "$ACTUAL" == "$UV_SHA256" ]] || fail 'uv-Prüfsumme stimmt nicht; heruntergeladener Code wird nicht ausgeführt.'
        /usr/bin/tar -xzf "$STAGE/uv.tar.gz" -C "$STAGE"
        /bin/cp "$STAGE/uv-aarch64-apple-darwin/uv" "$WORK/bootstrap/bin/uv"
        /bin/chmod 755 "$WORK/bootstrap/bin/uv"
        UV="$WORK/bootstrap/bin/uv"
    fi
    [[ "$CHECK_ONLY" -eq 0 ]] || fail 'Fehlend: projektlokales CPython 3.12.15. Noch nichts installiert.'
    approve 'Portables CPython 3.12.15 fehlt. Quelle: Astral python-build-standalone über uv. Ziel: .build/macos/python. Befehl: uv python install 3.12.15 --no-bin.'
    UV_PYTHON_INSTALL_DIR="$WORK/python" UV_CACHE_DIR="$WORK/uv-cache" "$UV" python install 3.12.15 --no-bin
    for candidate in "$WORK"/python/cpython-3.12.15-macos-aarch64-*/bin/python3.12; do
        if [[ -x "$candidate" ]]; then RUNNER="$candidate"; break; fi
    done
    [[ -n "$RUNNER" ]] || fail 'Portable Python-Installation konnte nicht gefunden werden.'
fi

"$RUNNER" -c 'import sys; sys.exit(0 if sys.version_info >= (3,12) else "Python 3.12 oder neuer erforderlich")'
exec "$RUNNER" "$SCRIPT_DIR/scripts/build.py" "${BUILD_ARGS[@]}"
