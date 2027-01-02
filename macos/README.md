# Toby 2.3 for macOS — Standard and Accurate on Apple Metal

Apple Silicon port of **Toby - The Oracle By Yosha** (version `2.3-macos.2`), by Robert Leisenz.
Upstream baseline: `59a069aa00f746fec18f80a26af9df9d34526084`.
Toby and these local modifications retain the **AGPL-3.0** license. See the original `LICENSE` and `NOTICE.md`.

Download the portable ZIP or PKG from [Toby v2.3-macos.2](https://github.com/roleise/Toby/releases/tag/v2.3-macos.2).
The installer places the complete UCI engine in `/Applications/Toby Chess`.
Python, PyTorch, Stockfish 19, Lc0 0.32.1 and the required network files are included.
It requires Apple Silicon and macOS 14 or newer; actual runtime tests were performed on macOS 27.3.
Intel Macs are not supported by this arm64 build. Earlier macOS releases have not been tested on hardware.
The local executable is ad-hoc signed; the installer is unsigned and not Apple-notarized.

| Engine file | Purpose |
|---|---|
| `toby` | Standard; Auto prefers Metal and uses CPU if Metal is unavailable |
| `toby-metal` / `toby-cpu` | Explicit Metal / CPU for Standard |
| `toby-accurate` | Accurate using Metal and the original Accurate acceptance checks |
| `toby-human` | Standard, sampling human-like moves |
| `toby-accurate-human` | Accurate, sampling human-like moves |
| `toby-nibbler` | Standard with Nibbler display |
| `toby-accurate-nibbler` | Accurate with Nibbler display |

Accurate uses Lc0/BT3 for **Classical** games when the side to move has a FIDE-equivalent rating of **2400 or higher**. Below that threshold and in Rapid, Blitz and Bullet, the default product rule uses the Standard evaluation. Set a GUI startup timeout of at least 60 seconds for the initial network load and three reference searches.
If the original self-check fails, Toby explicitly reports its Standard fallback.

Documentation in an installed package is under `docs/`; in this repository it is under `macos/docs/`:

- `INSTALLATION.md`: installer and setup for Nibbler, HIARCS, RuruChess, ChessRoller, En Croissant and Scid.
- `BUILD.md`: complete source-to-ZIP/PKG build instructions and optional signing.
- `CHANGES.md`: changes relative to the original Windows/Linux source.
- `TESTS.md`: measured Accurate results, checks and their limits.
- `FORK.md`: preparing a GitHub fork and release assets.

This build does not automatically alter any chess application's settings. Add the executable in each GUI.
Keep the full package together if using the portable ZIP. Runtime assets are resolved relative to the executable.

**Accurate on Metal:** Stockfish V3 supplies candidate move evaluations. When the Accurate head is enabled, Lc0's 1,024-node BT3 search supplies additional inputs.

Build from this checkout with `bash macos/build.sh`. Every missing tool/package or network download needs its own explicit terminal confirmation; default is No. No Homebrew or Python is required before this bootstrap. See BUILD.md for Apple installer interaction and noninteractive behavior.
