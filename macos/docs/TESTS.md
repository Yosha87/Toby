# Accurate/Metal test results

Source baseline: `c86cc50b1b9da18cfe76aa6c46f2d4c292607b0d`, https://github.com/Yosha87/Toby.
Local version: `2.0-macos.2`. Actual test host: Apple Silicon arm64, macOS 27.2.1, portable CPython 3.12.15, PyTorch 2.7.1. Lc0 0.32.1 built from the unmodified upstream tag with Metal. Stockfish 19.
Raw evidence is in `reports/` in the package, `macos/reports/` in the fork. Generated rerun logs are under `.validation/`.

## Original Accurate reference gate

Three complete repetitions of the **original three-position** self-check passed:

| Run | Worst visit-share deviation | Worst root WL deviation | Time |
|---|---:|---:|---:|
| 1 | 0.0137 | 0.0078 | 12.7 s |
| 2 | 0.0137 | 0.0078 | 12.0 s |
| 3 | 0.0137 | 0.0078 | 11.8 s |

Upstream limits remain **0.10** and **0.15** respectively; the most-visited move must match in every reference position. No reference value or tolerance was relaxed. The self-check still runs during normal Accurate initialization, not just during development.
Evidence: `accurate-selfcheck.json`.

## Frozen end-to-end Accurate execution

The tested frozen engine was moved to a directory containing spaces. Its subprocess was denied access to Homebrew, build/source environments, its original binary directory and the previous HIARCS engine installations.

| Test | Result |
|---|---|
| Initial Accurate readyok | Passed; about 14.22 s after ping on this run |
| Classical start position | Legal `e2e4`; 6.27 s; Accurate head **on**, network device **mps**, Stockfish V2, Lc0 **1,024 nodes metal** |
| Classical reference middlegame | Legal `d6e5`; 5.00 s; same complete Accurate path |
| Rapid and Blitz | Legal moves; head off according to upstream cadence rule |
| Accurate/Metal to Standard/CPU switch | Passed |
| Nibbler Standard, human mode and Nibbler Accurate starters | Passed, legal moves; Nibbler Accurate head on |
| Missing Lc0 | Legal Standard fallback, explicitly reported; no false head-on success |
| Relocation / independence | Passed with development/old installations blocked |

Evidence: `frozen-accurate.json`. Subsequent release/installer reruns may have slightly different timings; the included JSON is the authoritative run record.
The UCI path for a true Accurate pass contains product `Toby 2 Accurate`, `device=mps`, `values=Stockfish V2`, `head=on`, and `lc0 1024 nodes metal`.

## Supporting Standard-network comparison

The earlier Standard Metal implementation was checked on six positions, including history, different ratings/cadences, middlegame and endgame, for root policy, root W/D/L and child W/D/L. Same preferred move on CPU and Metal; maximum absolute probability difference approximately **2.09e-6**. Actual tensors were on MPS with unsupported-operation CPU fallback disabled. This validates the base Metal path, not the extra Accurate head by itself.

## Scope and limits

These are functional, numerical-tolerance and packaging acceptance checks, not a full Elo, calibration or human-move accuracy benchmark. CUDA reference features are supplied by upstream; no NVIDIA GPU was used on this Mac to rerun an entire CUDA benchmark. Metal search results need not be bit-identical.
The six listed chess GUIs have installation instructions, but were not all interactively exercised. The common UCI runtime, relevant launchers, actual Accurate execution and package independence were tested. Minimum macOS 14 is a binary deployment requirement; older supported OS versions were not physically tested on this macOS 27.2.1 host.
Installer payload and extracted-runtime verification are recorded separately after packaging; no automatic registration or preference rewriting is part of the installer.

## Final fork-built release validation

The complete portable build procedure with verified local dependency inputs was exercised on the fork checkout. All documented starters, including Accurate Human, passed. Mach-O library references were checked: no external non-system dependency; highest deployment target 14.0. See reports/frozen-accurate-release.json for final-run timings and paths.

## Isolated foreign-environment path check

A moved source checkout without Git metadata derived every build/output path from its own location while invoked from an unrelated working directory. Local dependency/venv folders were excluded. The extracted installer runtime was copied to an unrelated path containing spaces and Unicode and ran with a fresh HOME, no network, read-only package and access to the entire developer home denied. Accurate/Metal (head on) and Standard/CPU produced legal moves. See reports/foreign-environment.json. This simulates path independence on the same Mac; it does not certify every supported OS/hardware or GUI configuration.

## Publication acceptance run

The final platform-isolated PR build was rerun with a fresh HOME, read-only relocated package, network disabled and access to the developer home denied. Accurate Classical head-on, Standard CPU, all starters, product/device switches and the explicit missing-Lc0 fallback passed. The 12 mocked device-policy cases also passed; root CUDA and macOS Metal product configs are separate, with identical model hashes and unchanged self-check data. Latest raw records: frozen-accurate-release.json and platform-device-policy.json.
