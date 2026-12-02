# Complete macOS build instructions

Original Toby: https://github.com/Yosha87/Toby (AGPL-3.0).
This port starts from upstream `c86cc50b1b9da18cfe76aa6c46f2d4c292607b0d` and adds the changes listed in CHANGES.md.
Run the following from the root of **this macOS fork**, which includes the `macos/` directory, modified `toby_uci.py` and `macos_entry.py`.

## Prerequisites

- Apple Silicon Mac, macOS 14+. Actual build/test host: macOS 27.2.1, arm64.
- Xcode Command Line Tools: run `xcode-select --install` if not already installed, then accept the license/install prompts. Check with `xcrun --find clang`.
- A Python 3.12 or newer to run the build script. Its dependency environment uses portable CPython **3.12.15**.
- Git, uv, Meson and Ninja. With Homebrew available: `brew install python@3.12 uv meson ninja`.
- Internet access for the first build and several GB of free storage. The B network alone is 371 MB; the completed payload also contains PyTorch, BT3 and corresponding sources.
- Apple command-line `codesign`, `ditto`, `pkgbuild`, `pkgutil`, `otool`, and `sandbox-exec` are used. Build without sudo.

## Clean build

```bash
git clone <URL-OF-THE-MACOS-FORK> Toby-macos
cd Toby-macos
python3.12 macos/scripts/build.py
```

The placeholder is the eventual fork URL, not Yosha's unchanged upstream. A local checkout of the macOS branch containing these files can be used directly.

The build script performs these steps:

1. Verifies the small network/calibration files against the hashes listed in `HASHES`.
2. If `nets/toby2_b.pt` is absent, downloads the official Toby 2.0 Linux-light archive named in `https://toby.tribychess.org/toby_manifest.json`, checks its archive SHA-256, extracts only B, and checks B's published SHA-256.
3. If BT3 is absent, downloads it from `https://storage.lczero.org/files/networks-contrib/BT3-768x15x24h-swa-2790000.pb.gz` and checks its SHA-256. If direct storage access is refused, it downloads and verifies the official Toby Linux-full archive from the same manifest and extracts only BT3. This fallback downloads approximately 3.7 GB; supplying verified existing assets avoids it.
4. Installs portable CPython 3.12.15 under `.build/macos/python`, creates a venv, and installs the exact versions in `macos/requirements-lock.txt` (including PyTorch 2.7.1, NumPy 2.2.6, chess 1.11.2 and PyInstaller 6.22.3).
5. Downloads Lc0 tag `v0.32.1`, builds its unmodified source with Metal enabled and CUDA/BLAS/ONNX/ISPC/tests disabled, then ad-hoc signs it. Meson fetches the Abseil subproject using its upstream hash-pinned wrap file.
6. Downloads the official Stockfish 19 macOS universal release with its corresponding source; checks the GitHub asset digest if supplied.
7. Freezes the Python engine with PyInstaller as an arm64 onedir runtime. It includes dynamic Toby modules, torch/numpy/chess metadata and the required shared libraries.
8. Adds the network assets, Stockfish, Lc0, launcher scripts, AGPL license, third-party notices, complete corresponding source and documentation. The produced Accurate config pins the exact bundled Lc0 SHA-256.
9. Creates a portable ZIP and an unsigned component PKG installing to `/Applications/Toby Chess`. It writes artifact checksums.

Outputs:

```text
dist/macos/Toby Chess/                         portable directory
dist/macos/Toby-2.0-macOS-Accurate-arm64.zip
dist/macos/Toby-2.0-macOS-Accurate-arm64.pkg
dist/macos/SHA256SUMS.txt
```

No credentials, old Toby installation, hard-coded home directory, or preinstalled Python is required by the **released runtime**. The build host does require developer tools.

## Reuse already downloaded assets and tools

The same build supports these optional overrides. Each supplied Stockfish binary must be accompanied by its matching source, and each supplied Lc0 binary by its source:

```bash
python3.12 macos/scripts/build.py \
  --assets-from dependencies/nets \
  --python build-venv/bin/python \
  --lc0 dependencies/lc0-0.32.1-metal \
  --lc0-source dependencies/lc0-source \
  --stockfish dependencies/stockfish/stockfish-macos-universal \
  --stockfish-source dependencies/stockfish
```

`--python` must refer to a venv containing the exact lockfile dependencies, built with an appropriately portable Python. Using a recent Homebrew Python may raise the minimum macOS requirement; the initial Homebrew Python on the test host required macOS 27, which is why the released engine uses portable CPython.

The actual Lc0 build command is equivalent to:

```bash
export CC=/usr/bin/clang CXX=/usr/bin/clang++ MACOSX_DEPLOYMENT_TARGET=14.0
meson setup lc0-build lc0-source --buildtype=release \
  -Dmetal=enabled -Dplain_cuda=false -Dcudnn=false \
  -Dblas=false -Dopenblas=false -Daccelerate=false -Donnx=false \
  -Dgtest=false -Dispc=false -Dnative_arch=false -Ddefault_backend=metal
meson compile -C lc0-build -j 6
codesign --force --sign - lc0-build/lc0
```

PyInstaller's complete command is generated visibly by `build.py`. It includes `--onedir --name toby --target-arch arm64`, the repository and `toby2net` import paths, hidden imports for all dynamically loaded Toby modules, and `macos_entry.py` as the entry point.

## Validate the actual build

Use the build venv, which contains python-chess:

```bash
.build/macos/venv/bin/python -B macos/scripts/test_runtime.py
```

When using `--python`, substitute that venv's Python. Tests copy the package to a directory with spaces and deny the subprocess access to Homebrew, `.build`, the source network directory and the original binary directory. They verify real Metal execution, Accurate head-on Classical analysis, the original self-check, Rapid/Blitz head-off rules, Standard/CPU switching, launchers and explicit fallback when Lc0 is missing.
Results are written to `.validation/reports/frozen-accurate.json`; UCI logs are under `.validation/logs/`.

To include the new report in the distributable without recompiling the engine:

```bash
cp .validation/reports/frozen-accurate.json macos/reports/frozen-accurate.json
python3.12 macos/scripts/build.py --package-only
```

Inspect the installer without installing it:

```bash
pkgutil --payload-files dist/macos/Toby-2.0-macOS-Accurate-arm64.pkg
pkgutil --expand-full dist/macos/Toby-2.0-macOS-Accurate-arm64.pkg .build/installer-inspection
(cd dist/macos && shasum -a 256 -c SHA256SUMS.txt)
```

The checksum file contains artifact basenames. The expand destination must not already exist. The installer contains no preinstall/postinstall scripts and does not change GUI preferences.

Check all bundled Mach-O libraries with `otool -L`: non-system libraries must be bundled and referenced via `@loader_path`, `@rpath` or another package-relative location. Check deployment targets with `vtool -show-build`; no library may require a newer system than the documented minimum.

## Public signing/notarization

The delivered local build is ad-hoc signed; the PKG is **unsigned and unnotarized**. A GitHub upload does not change that status.
A public notarized release needs the maintainer's own Apple Developer credentials and certificates. Build with the appropriate PyInstaller Developer ID Application signing identity/hardened runtime configuration, verify every nested binary, then build/sign the installer with a Developer ID Installer identity. Submit with `xcrun notarytool submit ... --wait` using a local keychain profile, staple with `xcrun stapler staple`, and validate with `spctl`/`pkgutil --check-signature`.
Never commit signing certificates, passwords, API keys or keychain profiles. The repository and build script do not contain or request such credentials.

## Publishing boundaries

The Git checkout excludes `.build`, `dist`, B and BT3. Publish the PKG/ZIP as GitHub **release assets**, not ordinary Git blobs. Keep the original AGPL license, attribution, link to upstream, changed source, dependencies' notices and the complete corresponding source accessible. See FORK.md.

Before publishing, run `python3 macos/scripts/check_portable_paths.py` to check all Git-publishable text files. System-defined executable/install paths are allowed; developer-machine paths are not.

## Location independence

The repository root is derived from the build script location, not the current directory. Relative override arguments are resolved from the invoking working directory; the examples assume the repository root. The source selector supports both a Git checkout and an extracted source ZIP, excludes local dependency/build environments, and does not embed those directories in the packaged sources. Runtime assets are found beside the executable and not relative to the GUI working directory.

## Platform-specific source runs

The upstream root nets/toby2_accurate.json remains the CUDA product. macOS source runs should use macos_entry.py, which selects the separate configs in macos/nets. Their relative network references resolve to the checkout's nets directory. The frozen macOS bundle places rebased Metal configs directly beside its networks and pins the exact bundled Lc0 binary hash.

After the build has fetched assets and built Lc0, an optional source-mode launch from the repository root is:

```bash
TOBY_LC0=.build/macos/lc0-build/lc0 TOBY2_PRODUCT=Accurate .build/macos/venv/bin/python -u macos_entry.py
```

For validation without GPU hardware, run `python3 macos/scripts/test_platform_policy.py`. It checks Windows/Linux CPU/CUDA selection and the isolated CUDA/Metal configs; it does not replace native Windows/Linux build tests.
