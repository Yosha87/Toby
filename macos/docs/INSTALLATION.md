# Installing and selecting Toby on macOS

## Install once

1. Use an Apple Silicon Mac with macOS 14 or later. This arm64 package cannot run on an Intel Mac.
2. Verify the installer against `SHA256SUMS.txt`, then open `Toby-2.3-macOS-Accurate-arm64.pkg` in macOS Installer.
3. Follow Installer's prompts. It installs `/Applications/Toby Chess` and may request administrator authorization.
4. The local package is unsigned/not notarized. macOS may require an explicit confirmation under System Settings > Privacy & Security. For a public release, follow the signing/notarization steps in BUILD.md.
5. Add Toby inside each chess program as described below. The installer does not overwrite existing engine registrations, preferences or databases.

Alternatively unzip the portable ZIP and keep its entire `Toby Chess` directory together. Replace `/Applications/Toby Chess` in the following paths with the actual location. No pip, Python, Homebrew, old Toby directory, or network download is needed at runtime.

## Common settings

Select the executable itself, not the `.pkg`, ZIP, a `.pt` file, the bundled Stockfish, or `lc0/lc0`.
Pass the executable as one path, with no arguments. In a GUI file/path field do not add literal quotation marks around it; use quotes only in shell commands.
If requested, set protocol **UCI**, leave parameters blank and use `/Applications/Toby Chess` as the working directory. Toby also works from another working directory.

For Accurate analysis use `/Applications/Toby Chess/toby-accurate`. Set **Time Control = Classical**, the actual **White Rating** and **Black Rating**, and the appropriate **Rating Source**. `Network Device = Metal` is selected by that starter.
Standard uses `/Applications/Toby Chess/toby`; `Network Device = Auto` prefers Metal, and `CPU` explicitly selects the processor.
For realistic play rather than selecting the most likely move, use `toby-human` or `toby-accurate-human`.
For a conventional UCI GUI use `Display = Standard`. Nibbler has its own starter and display.
Toby's probabilities and W/D/L are human-model evaluations: do not interpret a GUI's centipawn-style rendering as a Stockfish strength guarantee. GUI support for Toby's extended statistics varies.

Accurate's initial network load plus three reference searches took about 18 seconds in the 2.3 build on the tested Mac. Set the GUI's startup/readiness timeout to at least 60 seconds where that option exists. If a GUI enforces a shorter timeout, first test Standard and consult that GUI's engine settings; the engine's own readyok is not immediate in Accurate.

With **Leela Head = Product**, the additional search runs only in Classical when the side to move has a FIDE-equivalent rating of 2400 or higher. At 2399, or in Rapid, Blitz and Bullet, the head is off. **On** and **Off** override the product rule. Lichess Bullet uses the Lichess Blitz conversion table. Temperature controls sampling in Human mode.

For Accurate analysis use an infinite-analysis mode or allow at least 10 seconds per position. Extremely short move-time budgets can omit the Stockfish values and therefore the Accurate head by upstream design; merely selecting the Accurate starter does not force the head on every time-limited move.

## Player history and clocks

For analysis, supply both White Clock and Black Clock in seconds. Use Base Time and Increment for the game settings. White Player and Black Player request historical data from toby.tribychess.org. For offline use, provide a White History File or Black History File and a Game Date. See the upstream README for the file format.

## Nibbler

1. Open **Engine > Choose engine…**.
2. Select `/Applications/Toby Chess/toby-accurate-nibbler` (or `toby-nibbler` for Standard).
3. Keep the starter's Nibbler display setting. It supplies the Lc0-compatible engine identification and output format Nibbler expects.
4. Set ratings and Classical/Rapid/Blitz/Bullet in engine options. The included `nibbler_scripts` can optionally be copied into the scripts folder shown by Nibbler's **Engine > Custom scripts** controls.
5. Start analysis from **Analysis > Go**. Allow the initial readiness/self-check to finish.

Do not use Nibbler's Lc0 weights/backend menus to replace Toby's bundled weights. Toby manages the B, Accurate-head and BT3 networks itself.
Sources: [Nibbler upstream](https://github.com/rooklift/nibbler), [Lc0's Nibbler setup guide](https://lczero.org/play/gui/nibbler/).

## HIARCS Chess Explorer / Pro

1. Open **Preferences/Settings > Engines** and choose **Add…**.
2. Select `/Applications/Toby Chess/toby-accurate` (or `toby` for Standard).
3. Highlight the new engine and use **Configure…** to set ratings, rating source, Time Control and Display = Standard.
4. Give it a distinct name, e.g. `Toby 2 Accurate Metal`, to distinguish it from existing Toby installations.
5. Select it in Analysis Explorer; for play use a separately added human-mode starter.

Existing Maia/Toby entries remain untouched. Remove old entries only after the new one works.
Source: [HIARCS macOS manual](https://www.hiarcs.com/hce-pro/manuals/mac/HIARCS-Chess-Explorer-Pro.pdf), engine preferences and configuration.

## RuruChess

Use the **macOS build of RuruChess**, not a Windows `.exe`. The public upstream README currently advertises Windows; this section applies to an existing native/development macOS port with external UCI-engine support.

1. In RuruChess's engine settings/manager, add an external/local UCI engine (labels depend on the macOS branch/version).
2. Browse to `/Applications/Toby Chess/toby-accurate`; give the entry a distinct name.
3. Set Display = Standard and configure ratings, rating source and Time Control through the UCI options exposed by that build.
4. Select this entry for the desired analysis role. For play, add `toby-accurate-human` separately.

If a particular Ruru build does not expose custom UCI options or has a short fixed initialization timeout, that GUI needs its own integration change. This installer does not patch RuruChess.
Source: [RuruChess repository](https://github.com/RuruChess/ruru-chess), external UCI engines; native macOS GUI integration has not been interactively tested in this task.

## ChessRoller

1. Open **Settings > Engines** and choose its existing/local engine selection (the first-time dialog offers **Use Existing Engine**).
2. Select `/Applications/Toby Chess/toby-accurate`, not a network file.
3. Configure the entry's UCI options: Display = Standard, ratings, rating source and Time Control.
4. Assign Toby to the Analysis/Kibitzer role you want. For a human-like opponent add `toby-accurate-human` and select it for play.

Use the existing-engine path rather than expecting Toby to appear automatically in ChessRoller's downloadable-engine catalog.
Sources: [ChessRoller release notes](https://chessroller.com/release-notes/), [ChessRoller](https://chessroller.com/).

## En Croissant

1. Open the **Engines** area and its **Add engine** control.
2. Choose a local/custom executable rather than a catalog download; browse to `/Applications/Toby Chess/toby-accurate`.
3. Save the new engine, configure its UCI options with Display = Standard, ratings and Time Control, then select it in an analysis panel.
4. Use `toby` if Standard is preferred; use a human-mode starter for play where supported.

The exact wording of the local-engine choice changes between En Croissant versions. It must refer to the local executable, with parameters blank.
Source: [En Croissant upstream](https://github.com/franciscoBSalgueiro/en-croissant), which documents support for UCI engines; [official docs](https://www.encroissant.org/docs).

## Scid / Scid vs. PC

1. Open **Tools > Analysis Engines** and create a new engine entry.
2. Name: `Toby 2 Accurate Metal`.
3. Command: `/Applications/Toby Chess/toby-accurate`.
4. Parameters: empty. Directory: `/Applications/Toby Chess` (or another existing directory).
5. Select the **UCI** protocol, save and start the analysis engine.
6. Configure its UCI options: Display = Standard, ratings, rating source and Time Control. Use `toby` for a Standard entry.

Do not select the XBoard/WinBoard protocol. If the file picker filters names by extension, allow all files; these macOS executables have no `.exe` extension.
Sources: [Scid analysis implementation/docs](https://scid.sourceforge.net/doxygen/html/analysis_8tcl_source.html), [Scid vs. PC analysis guide](https://scidvspc.sourceforge.net/doc/Analysis.htm).

## Confirming Accurate is really active

The UCI log should contain an Lc0 **self-check passed** line, then a completed Classical analysis path for a player rated at least 2400 FIDE with `"product":"Toby 2 Accurate"`, `"device":"mps"`, `"values":"Stockfish V3"`, `"head":"on"` and `"leela":"lc0 1024 nodes metal, ..."`.
`uciok` or a legal bestmove alone does not establish that Accurate ran. Rapid, Blitz and Bullet normally have `head=off`. A message saying **Standard answers** is an explicit fallback, not an Accurate success.

## Scope of verification and removal

Automated UCI, analysis, Metal, head-on, device/product-switch, relocation and failure-fallback tests are included. Six interactive GUI sessions were not run; the instructions above document UCI integration, not six independently certified GUI tests.
To remove the package, stop all engines, remove their entries in the GUIs and move `/Applications/Toby Chess` to Trash. Keep existing older Toby/Maia directories until all their consumers have been migrated; this package itself does not depend on them.
