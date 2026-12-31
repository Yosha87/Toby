# Toby 2.2 macOS validation

The [tested macOS release](https://github.com/roleise/Toby/releases/tag/v2.2-macos.2) uses upstream tag `v2.2` at `c3d2336b71eefb28a9cc3cb60aa4dcce0b5c775c`. The test host is an Apple Silicon Mac running macOS 27.3. The runtime includes PyTorch 2.7.1, Stockfish 19 and Lc0 0.32.1 with Metal.

## Accurate and Standard

The original three-position self-check requires the same most-visited move in each position, a maximum visit-share deviation of 0.10 and a maximum root win/loss deviation of 0.15. The tests disable PyTorch CPU fallback and inspect each completed UCI search path.

| Time control | FIDE rating of the side to move | Expected Accurate path |
|---|---:|---|
| Classical, either color | 2399 | Stockfish V3, MPS, head off |
| Classical, either color | 2400 | Stockfish V3, MPS, head on, Lc0 Metal with 1,024 nodes |
| Rapid, Blitz, Bullet | 2600 | Stockfish V3, MPS, head off |

The suite also checks legal moves, the new UCI options, switching to Standard/CPU, all eight entry points and explicit Standard fallback when Lc0 is absent.

The portable build passed all seven rating and time-control cases and all eight entry points. The first Accurate readiness check took 16.95 seconds. Lc0 passed all three reference positions. The highest Mach-O deployment target was 14.0.

## Package checks

Run `macos/scripts/test_packages.py` with the build Python to test both artifacts. Each extracted runtime is copied to a path containing spaces and Unicode. The engine runs with a fresh home directory, network access disabled and the relocated package read-only. The suite inspects Mach-O dependencies and minimum deployment targets and verifies the signatures of Toby and Lc0.

The runtime report in `reports/frozen-accurate.json` covers the portable build directory. The final artifact checksums and separate ZIP and expanded PKG results are recorded outside the archives in `.validation/`. See BUILD.md for the commands.

The checks cover the UCI runtime on the test Mac. They do not measure playing strength, certify GUI behavior or establish compatibility on physical machines running earlier macOS versions. The installer is expanded for testing without a system installation.
