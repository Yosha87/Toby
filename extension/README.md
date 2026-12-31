# Toby for Lichess

Install it: https://toby.tribychess.org/lichess

A browser extension that adds Toby 2 (Standard) to Lichess analysis boards, studies and broadcasts:

- a compact panel at the top of the analysis column, right under Stockfish's lines when they are shown (above the moves otherwise),
  with Toby's expected score, the most likely human moves, their probability and Toby's win / draw / loss for each; clicking a move
  plays it on the board;
- each move's win / draw / loss calibrated with the C7 rule (the network's view of the position after the move, mapped to its
  Stockfish-informed view with the move's own Stockfish value; `wdl_correction` in `static/toby2_standard.json`). Before it, the moves' mean flattered the side to move in classical by about
  2 points, and Deepening moved the expected score by 2 to 3 points a few seconds later; now by about half a point;
- a vertical win / draw / loss bar beside the board, next to Lichess's evaluation gauge (Stockfish on the left, Toby on the right),
  or alone in that column when Stockfish's gauge is off;
- colours and controls that follow Lichess's dark or light theme (its own switch style);
- the players' own openings: in studies and broadcasts that name them, Toby's prediction is mixed with what each player already played in the same
  position before the date of the game, or of its round when the game has none (on by default, not with a fixed Elo; past games from [Gaby](https://gaby.tribychess.org), one small file per player, or all of
  them at once, 467 MB, so that they load instantly). In a broadcast, a player's earlier games in the
  same event count more (ten times in rapid and blitz); they are read from Lichess, one request at a time;
- a settings wheel: Elo (fixed, or this game's players), time control (auto or forced), number of moves shown, the bar, the analysis
  in advance;
- every analysis kept in memory, and the next 2 moves of the line analysed in advance once the shown position is done, so that
  going forward is instant; a new position stops the analyses it no longer needs (and keeps the one of that position, if under way);
- light on the computer: the network's body on the graphics card when the browser offers WebGPU (same answers; the processor keeps
  only Stockfish, one core, and the small heads), else on 2 cores; threads that sleep between passes; a short rest before each
  analysis in the background; nothing while the tab is not in front;
- safe on any graphics card: at start, the card runs fixed positions whose answer, computed on the processor, comes with the
  extension (`src/gpu_check.mjs`, `static/gpu_check.json`, written by `node test/make_gpu_check.mjs body.onnx heads.onnx`); more
  than 2 points of probability apart, or a failure during an analysis, and Toby runs on the processor, for 30 days in that browser
  (software adapters such as SwiftShader or llvmpipe are never used);
- one engine for the whole browser, kept between pages: moving to another game (Lichess reloads its page) does not restart Toby,
  and two Lichess tabs share it instead of loading one each; it is freed a minute after the last Lichess page has gone;
- the header lines up with Stockfish's: Toby's expected score, name and gear under Stockfish's evaluation, name and gear (their
  places measured in Lichess's header), its icons at Lichess's size, its progress bar in whole screen pixels as Lichess's;
- **Ctrl+Space** plays Toby's move (Space alone is Stockfish's, in Lichess).

Toby runs only where Lichess allows its own engine (`isCevalAllowed`): never in a game being played, nor in a study that disables
the engine. Standard chess only.

## Elo

- **Fixed Elo**: both players at the Elo typed in.
- **This game**: study and broadcast chapters use the PGN tags (`WhiteElo`, `BlackElo`, `TimeControl`; Lichess ratings converted to
  their FIDE equivalent when `Site` is lichess.org); a finished Lichess game uses the players' Lichess ratings, converted, and the
  game's speed; the free analysis board, or a missing rating, falls back to the fixed Elo.

## Build and install

```bash
npm ci
npm run build
```

The build writes two folders, the same files with a manifest each: `dist/` for Chrome (and Edge, Brave, Opera…), `dist-firefox/`
for Firefox 140+. Chrome: `chrome://extensions`, Developer mode, *Load unpacked*, pick `dist/`. Firefox: `about:debugging`,
*This Firefox*, *Load Temporary Add-on*, pick `dist-firefox/manifest.json` (a temporary add-on is removed when Firefox closes; a
permanent install needs the add-on signed by Mozilla). `npx web-ext lint -s dist-firefox` checks the Firefox build.

The first time, the panel offers to download Toby's network (225 MB, from toby.tribychess.org); it is kept in the browser's cache.
Stockfish 19 lite (single thread) and onnxruntime-web come with the extension.

## Test

`node test/run.mjs [outDir]` loads `dist/` in Chromium and opens a stand-in for a Lichess analysis page (`test/fake_lichess.html`),
served with the same cross-origin isolation headers as Lichess (COOP `same-origin`, COEP `credentialless`),
served locally at `https://lichess.org/analysis` by request interception, in dark and light themes, with Stockfish's gauge on and off,
a broadcast with PGN tags and a flipped board. It downloads the network for real, checks the panel's place, the bar, a click on a move
and that nothing shows where the engine is not allowed, and saves screenshots.
`node test/features.mjs [outDir]` (with `TOBY_FRESH=1` for an empty profile) checks the download screens, the settings, the memory and
the analysis in advance (stepping through positions in memory, then the right arrow held down), and Ctrl+Space.
`node test/history.mjs`, `test/event.mjs`, `test/event_page.mjs`, `test/firefox_event.py`, `test/packs.mjs`, `test/updates.mjs`, `test/players.mjs`, `test/fixed_elo.mjs`, `test/all_players.mjs` and `test/firefox_players.py` check the players' past games (usage at the top of each).
Firefox was checked the same way by hand (Firefox 162 driven by geckodriver, the add-on installed as a temporary one): download,
analysis, bar, dark and light themes, under both COEP `require-corp` and `credentialless`.

**Speed test** (`bench.html`, the *Speed test* link under the settings): runs the network on the processor (WebAssembly) and on the
graphics card (WebGPU), on the same positions, and gives the time per body pass (1 position, and 8 at once), per heads pass, and the
largest difference between the two answers. It must run on a real machine: the test container has no graphics card.

## Files

| File | Role |
|---|---|
| `src/page.js` | runs in the page; reads the position from Lichess's analysis controller (`site.analysis`) and plays a clicked move |
| `src/content.js` | places the panel and the bar, passes the position and the theme |
| `panel.html`, `panel.css`, `src/panel.js` | the panel (an extension page in an iframe): settings, memory of analyses, display |
| `host.html`, `src/host.js` | the engine's home, shared by every Lichess page and kept between them (Chrome: an offscreen document; Firefox: the background page): downloads or reads the network, runs the engine worker, passes the panels' jobs |
| `src/engine.js` | Toby's engine in a worker of its own (the network, and Stockfish in a nested worker), so the panel never freezes |
| `src/gpu_check.mjs`, `static/gpu_check.json` | the graphics card's check at start (positions, tolerance, the processor's answer) |
| `src/history.mjs`, `src/packs.mjs` | the players' past games: reading, counting before the game's date, mixing; downloading and keeping their files |
| `src/event.mjs` | the players' earlier games in the broadcast shown, read from Lichess |
| `src/players.mjs` | Elo, time control and venue from the page |
| `src/toby.mjs`, `src/stockfish_toby.mjs`, `src/elo.mjs` | the JavaScript port of Toby 2 (`js/` of the public repository), with the Stockfish budgets of the lite version (`RECETTE`: 100,000 nodes on every move, 150,000 on a free search of the best 3, 150,000 on those and Toby's 3 most likely moves, one hash) |
| `bench.html`, `src/bench.js`, `src/bench_worker.js` | the speed test, processor vs graphics card |

## Licence and credits

Part of Toby, under AGPL-3.0. The built extension also contains, unmodified: Stockfish 19 lite (npm package `stockfish` 19.0.2, GPL-3.0),
onnxruntime-web 1.31.1 (MIT) and chessops 0.15.2 (GPL-3.0-or-later). Their exact versions are in `package-lock.json`. An independent
project, not affiliated with Lichess. Privacy: https://toby.tribychess.org/privacy

The gear, check and cross icons are glyphs of Lichess's icon font, and the moves use Lichess's chess font (`static/fonts/lichess-chess.woff2`,
by the pgn4web authors, GPLv2+); see Lichess's [COPYING.md](https://github.com/lichess-org/lila/blob/master/COPYING.md).

## Note: cross-origin isolation

Lichess serves its analysis pages with `Cross-Origin-Embedder-Policy` (for its multi-threaded Stockfish). Under that policy Chrome
refuses a worker whose script comes without a COEP header, so the extension declares `cross_origin_embedder_policy: require-corp`
in its manifest; without it, Toby's Stockfish never starts on Lichess. Firefox does not know that key (it is left out of
`dist-firefox/`) and does not need it. It cannot make the background page cross-origin isolated either, so on Firefox the
processor runs the network on 1 thread instead of 2 (the graphics card, when there is one, is used the same way). Firefox puts an
idle background page to sleep after 30 s: each open panel sends a sign of life every 20 s, so the engine stays while Lichess is open.

In Firefox the page script (`page.js`, in the page's world) can run before the content script listens; the content script therefore
asks it for the position once it starts (`tobyExt: 'hello'`).
