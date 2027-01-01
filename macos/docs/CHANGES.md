# Changes relative to upstream Windows/Linux Toby 2.3

Original repository: https://github.com/Yosha87/Toby. Baseline `59a069aa00f746fec18f80a26af9df9d34526084`; local version `2.3-macos.2`. The complete Git diff shows the changes.

| Area | Original Windows/Linux version | macOS port |
|---|---|---|
| Network device | CPU or NVIDIA CUDA | Adds Metal/MPS; Auto prefers Metal on macOS, explicit CPU retained |
| UCI option | Auto / CPU / GPU | Auto / CPU / Metal / GPU; GPU resolves to Metal on a supported Mac |
| Standard precision | CPU fp32; configured CUDA path | Metal fp32 with original B weights |
| Accurate offer/probe | NVIDIA availability / nvidia-smi | Real PyTorch MPS availability probe on macOS; original probe retained for other platforms |
| Accurate Lc0 backend | `cuda-fp16` | `metal`, unmodified Lc0 0.32.1 source |
| GPU batch allocation | CUDA `max_batch=256` | Same max_batch applied to Metal |
| Accurate config | device=cuda, CUDA compute section | device=mps, fp32 Metal compute section; original entries otherwise retained |
| Binary integrity | Platform-specific Lc0 hash | Pins actual bundled macOS Lc0 SHA-256 |
| Startup timeout | 10 seconds | 30 seconds default on macOS |
| Lc0 search timeout | 20 seconds | 30 seconds default on macOS |
| Probe wait | 12 seconds | 60 seconds default on macOS for graph compilation and 3 reference searches |
| Entry/paths | Upstream package layouts | `macos_entry.py`; assets resolved relative to executable |
| Packaging | Windows/Linux frozen packages | arm64 PyInstaller runtime, portable ZIP and `/Applications/Toby Chess` PKG |
| GUI profiles | Upstream Nibbler output support | Standard, Accurate, human-play and Nibbler starter scripts |
| Documentation | Upstream README/BUILD/NOTICE | macOS build, six-GUI installation guide, architecture, measured tests and fork instructions |

## Toby 2.3 evaluation

The upstream `toby2_accurate.json` specifies:

1. Stockfish 19 runs three searches with a shared hash. It spends 100,000 nodes on all legal moves, 200,000 on a free search and 100,000 on the combined candidates from Stockfish and the network.
2. Lc0 0.32.1 searches the BT3 network for **1,024 nodes**. Its visit shares, Q values, visitation masks and root evaluation become additional features.
3. The trained `toby2_lhead.pt` head combines those extra Leela features with the base network's representation and move-value inputs.

The upstream Standard recipe keeps the B network and Stockfish evaluations without the additional Lc0/head path. Source: upstream BUILD.md, nets/toby2_accurate.json, toby2.LeelaInputs/Toby2Search and toby_uci.t2_leela.

## Changes since 2.0 and acceptance rules

- Toby 2.3 uses player history and clock information when provided. The macOS package includes toby_players.py and tests the new options using a local history file.

- B, Accurate-head, level-head, calibration and BT3 bytes/hashes are unchanged.
- Stockfish V3 divides the same 400,000 nodes over three searches. C7 corrects per-move win/draw/loss estimates for all time controls except Bullet. The UCI options include Bullet, Lichess Bullet and Temperature.
- Lc0's 1,024-node search budget and feature extraction are unchanged.
- The three CUDA/A40 reference positions, expected most-visited moves and numerical tolerances are unchanged: maximum visit-share error 0.10, root win/loss error 0.15, same most-visited move.
- Classical enables the head at 2400 FIDE-equivalent or higher for the side to move. Rapid, Blitz and Bullet normally disable it. The original options can override the head rule.
- Probe/search failure still reports its fallback; it is not labelled successful Accurate execution.

The acceptance checks measure numerical tolerances and engine behavior on Apple Silicon. See TESTS.md for the test scope.


## Portable publication paths

Build scripts and reports use portable paths. The upstream CUDA recipe retains its training provenance in the source_model field. Build defaults are relative to the checkout or supplied through environment/CLI options. Test reports record denied-directory roles instead of absolute paths, and subsequent runs use the same redaction. Generic operating-system paths and the documented installation destination remain valid. The original model bytes and numerical test outcomes are unchanged.

## Platform isolation

Windows/Linux retain their original CPU/CUDA device selection, product availability rule and version string. The root Accurate config remains the CUDA product; the macOS-specific configs are under macos/nets and are selected by macos_entry.py for source runs or copied/rebased into the macOS bundle by the build script. The macOS build keeps the original CUDA product file and its Windows build hash intact. Model weights and acceptance tolerances are unchanged.

## Consent-gated build bootstrap

Added a Python-free Bash entry point, per-step default-deny approval for missing build dependencies and downloads, project-local uv/CPython/venv tooling, explicit pinned-package installation without automatic dependencies/build isolation, and consented/hash-checked Abseil prefetch with Meson downloads disabled. Noninteractive/declined approval makes no change for that step. The engine/inference implementation is unchanged.
