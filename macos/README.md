# Toby 2.0 for macOS — Standard and Accurate on Apple Metal

Local Apple Silicon port `2.0-macos.2` of **Toby — The Oracle By Yosha**, by Yosha Iglesias.
Original repository: **https://github.com/Yosha87/Toby**.
Upstream baseline: `c86cc50b1b9da18cfe76aa6c46f2d4c292607b0d`.
Toby and these local modifications retain the **AGPL-3.0** license. See the original `LICENSE` and `NOTICE.md`.

The installer places the complete UCI engine in `/Applications/Toby Chess`.
Python, PyTorch, Stockfish 19, Lc0 0.32.1 and the required network files are included.
It requires Apple Silicon and macOS 14 or newer; actual runtime tests were performed on macOS 27.2.1.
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

In Accurate, **Classical** enables the additional Lc0/BT3 search and Accurate head.
Rapid and Blitz leave that head off by the original upstream cadence rule. This is expected, not a Metal failure.
The first Accurate readiness check took about 14 seconds here; a GUI must allow sufficient startup time (60 seconds recommended where configurable).
If the original self-check fails, Toby explicitly reports its Standard fallback.

Documentation in an installed package is under `docs/`; in the fork it is under `macos/docs/`:

- `INSTALLATION.md`: installer and setup for Nibbler, HIARCS, RuruChess, ChessRoller, En Croissant and Scid.
- `BUILD.md`: complete source-to-ZIP/PKG build instructions and optional signing.
- `CHANGES.md`: changes relative to the original Windows/Linux source.
- `TESTS.md`: measured Accurate results, checks and their limits.
- `FORK.md`: preparing a GitHub fork and release assets.

This build does not automatically alter any chess application's settings. Add the executable in each GUI.
Keep the full package together if using the portable ZIP. Runtime assets are resolved relative to the executable.

**Original Accurate architecture:** Stockfish supplies candidate move evaluations; Lc0's 1,024-node BT3 search supplies additional inputs to the Accurate head. Both engines were already part of upstream Accurate. The macOS port replaces the NVIDIA/CUDA execution path with Apple Metal; it does not introduce Lc0 as a replacement for Stockfish.

Build from this checkout with `bash macos/build.sh`. Every missing tool/package or network download needs its own explicit terminal confirmation; default is No. No Homebrew or Python is required before this bootstrap. See BUILD.md for Apple installer interaction and noninteractive behavior.
