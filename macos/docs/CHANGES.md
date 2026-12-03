# Changes relative to upstream Windows/Linux Toby 2.0

Original repository: https://github.com/Yosha87/Toby. Baseline `c86cc50b1b9da18cfe76aa6c46f2d4c292607b0d`; local version `2.0-macos.2`. The complete Git diff shows the changes.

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

## Original Accurate architecture: both engines were planned

**Stockfish was not substituted for Lc0 in the original Accurate implementation. Both were already used together.**

The upstream `toby2_accurate.json` specifies:

1. Stockfish 19 evaluates all legal moves at 150,000 nodes, then the candidate set at 250,000 nodes (single-threaded, cleared hash).
2. Lc0 0.32.1 searches the BT3 network for **1,024 nodes**. Its visit shares, Q values, visitation masks and root evaluation become additional features.
3. The trained `toby2_lhead.pt` head combines those extra Leela features with the base network's representation and move-value inputs.

The upstream Standard recipe keeps the B network and Stockfish evaluations without the additional Lc0/head path. Source: upstream BUILD.md, nets/toby2_accurate.json, toby2.LeelaInputs/Toby2Search and toby_uci.t2_leela.

## Unchanged model and acceptance rules

- B, Accurate-head, level-head, calibration and BT3 bytes/hashes are unchanged.
- Stockfish node budgets and candidate construction are unchanged.
- Lc0's 1,024-node search budget and feature extraction are unchanged.
- The three CUDA/A40 reference positions, expected most-visited moves and numerical tolerances are unchanged: maximum visit-share error 0.10, root win/loss error 0.15, same most-visited move.
- Classical enables the head; Rapid/Blitz normally disable it. The original options can override the head rule.
- Probe/search failure still reports its fallback; it is not labelled successful Accurate execution.

Neither passing these checks nor using Metal establishes bit-identical CUDA output or a statistically validated playing-strength improvement. This is a local macOS port, not a new trained model or an official upstream macOS release.


## Portable publication paths

The published checkout and reports contain no workstation-specific directory references. Build defaults are relative to the checkout or supplied through environment/CLI options. Test reports record denied-directory roles instead of absolute paths, and subsequent runs use the same redaction. Generic operating-system paths and the documented installation destination remain valid. The original model bytes and numerical test outcomes are unchanged.

## Platform isolation

Windows/Linux retain their original CPU/CUDA device selection, product availability rule and version string. The root Accurate config remains the CUDA product; the macOS-specific configs are under macos/nets and are selected by macos_entry.py for source runs or copied/rebased into the macOS bundle by the build script. The CUDA config metadata uses a model basename instead of a training-machine path; the Windows build recipe hash is updated accordingly. Model weights and acceptance tolerances are unchanged.

## Consent-gated build bootstrap

Added a Python-free Bash entry point, per-step default-deny approval for missing build dependencies and downloads, project-local uv/CPython/venv tooling, explicit pinned-package installation without automatic dependencies/build isolation, and consented/hash-checked Abseil prefetch with Meson downloads disabled. Noninteractive/declined approval makes no change for that step. The engine/inference implementation is unchanged.
