<p align="center"><img src="docs/icon.png" width="160" alt="Toby"></p>

# Toby - The Oracle By Yosha

**Toby 2. Better. Faster. Lighter.** The best human-like chess engine, free and open source.

Toby predicts the moves humans play, from beginner to 2900, in classical, rapid and blitz, and what each move is worth for them: win,
draw or loss for players of that level, against that opponent. A UCI engine for ChessBase, Nibbler or any interface that shows several
lines, and best used with Siby.

Toby 1.0 was already the state of the art in human-like chess. Toby 2 is significantly better at every level, from beginners to 2700+.
Leela, fine-tuned on real human games, gives the intuition; Stockfish does the calculation. System 1 and System 2, like a human.

## Centipawns suck: Toby gives useful evaluations

A position is only ever won, drawn or lost. Every other evaluation is practical: true for some players, in some conditions. Stockfish's
evaluations are true for Stockfish against itself: it ignores who is playing, the clock and the risk of a blunder. Toby gives the chances
of winning, drawing and losing for the two players of the game, from their ratings, the time control, over the board or online, and the
moves they are likely to play, blunders included.

## How it works

> **Human thinking = intuition + analysis = System 1 + System 2**

* **Intuition:** a neural network fine-tuned from Leela Chess Zero on real over-the-board games predicts the moves humans play and the
  chances of winning, drawing and losing, for the players' ratings and the time control.
* **Calculation:** Stockfish 19 computes the value of each candidate move; Toby uses it to correct the network, for example to keep
  blunders as frequent as in real games.
* **Accurate** (with an NVIDIA graphics card or an Apple Silicon Mac): in classical games, for players rated 2400 or more, a Leela search
  adds a second look at each move. Everywhere else it is the same as Standard.

Toby is the full version of [Oracle](https://github.com/Yosha87/Oracle) (2024), the proof of concept of this approach. *Yosha Iglesias*

## Results

On 2,201 over-the-board classical games kept out of training, Toby 2 finds the move actually played 65.8 % of the time, Toby 1.0
64.7 %, Maia-3 58.7 %, and Toby 2 is ahead at every level, from beginners to 2700+. Details: https://toby.tribychess.org

## Download

**Toby 2, version 2.3** (January 2027; 2.2, 2.1 and 2.0: December and November 2026): https://toby.tribychess.org

**New in 2.3:** Toby takes the players into account. With the names of the two players (or a file of their games), it knows what each one
already played in the position before the day of the game, and its prediction follows. The games already played in the same event count
more in rapid and blitz. On the women's World Blitz 2026 (112,232 moves), with the names, the earlier rounds and the clocks, it finds 65.0%
of the moves instead of 62.7%, and 74.2% instead of 63.5% in the first ten. Option `Player History`, on by default; without names nothing changes. In blitz from 2150 Elo, Toby also expects
blunders as often as they really happen (it expected about a third too few of the serious ones).

Toby also reads the clocks. Short of time, players miss more and lose won games: the predicted moves follow in bullet, blitz and rapid, and
the win / draw / loss in every time control. In bullet, from move 11, it finds 1.6 (± 0.7) more moves in 100 than version 2.2. Without the
clocks, this part only changes bullet.

**New in 2.2:** steadier evaluations. The position's win / draw / loss is the mean of its moves' win / draw / loss, weighted by how
likely each move is. Each move's own evaluation comes from the network alone (Stockfish is not run move by move), and it drifted:
the shown evaluation could overshoot, then come back when Deepening refined it. 2.2 corrects each move's evaluation towards what
Stockfish would add, at no extra cost. On classical games 2250+ kept out of the fit, the drift fell from +1.6 to -0.4 points of
expected score on average, and from -4.7 to -2.8 online; the predicted results got closer to the real ones.

Stockfish's calculation is also better used, for about the same number of nodes (400,000 per position): it looks at every move, then
searches its best 3 moves freely, then deepens those and Toby's 3 most likely moves, and keeps its memory from one step to the next. On
59 published tactics that Toby missed in a first test, Accurate now sees 25 instead of 5; on 426 that it found, it keeps 397 instead of
423. The prediction of human moves does not change measurably. Accurate takes about 0.1 s more per position (NVIDIA A40).

Accurate's Leela search now runs only from 2400, where it helps a little: over 30,061 moves of classical games, it finds 68.1 % of the moves
played at 2400+ (Standard 68.0 %), and 70.2 % at 2600+ (Standard 69.4 %).

| Package | For |
|---|---|
| Toby-light (0.63 GB) | Windows 10 / 11, 64-bit, any computer |
| Toby-full (3.9 GB) | Windows with an NVIDIA graphics card (Accurate) |
| Toby-linux-light (0.69 GB) | Linux 64-bit (Ubuntu 22.04 or newer, glibc 2.35+), any computer |
| Toby-linux-full (3.7 GB) | Linux with an NVIDIA graphics card (Accurate on RTX 30xx / 40xx, A40, A5000, L4) |

Unzip, then add `Toby/toby.exe` (Linux: `Toby/toby`) as a UCI engine. With Siby: Tools > Add an engine > Toby. Checksums:
[toby_manifest.json](https://toby.tribychess.org/toby_manifest.json).

**macOS (Apple Silicon, macOS 14 or later)**

Robert Leisenz's macOS port supports Standard and Accurate on Apple Metal.
Download the portable ZIP or PKG installer from [Toby v2.3-macos.2](https://github.com/roleise/Toby/releases/tag/v2.3-macos.2).
For build instructions and engine setup, see the [macOS guide](https://github.com/roleise/Toby/blob/v2.3-macos.2/macos/README.md).
The installer is unsigned and not notarized by Apple.

**In the browser**: a JavaScript port of Toby 2 Standard, used by the Lab of [yoshacademie.fr](https://yoshacademie.fr). Sources,
network files and fidelity checks: [js/](js/README.md).

**On Lichess**: Toby for Lichess, a browser extension (Chrome, Firefox) that shows Toby 2 Standard on analysis, study and broadcast
pages. Install: [Firefox](https://addons.mozilla.org/firefox/addon/toby-for-lichess/), [Chrome](https://toby.tribychess.org/lichess). Sources:
[extension/](extension/README.md).

## Running from source (other systems)

On a Mac, use the macOS port above. Elsewhere, Toby 2 Standard runs from this repository on any system with Python 3.11 (tested on
Linux). Accurate needs an NVIDIA graphics card.

1. Clone this repository.
2. Put the network `toby2_b.pt` (371 MB, too large for a GitHub repository) in `nets/`: download any 2.0, 2.1 or 2.2 package from
   https://toby.tribychess.org (the smallest is Toby-light, 0.63 GB) and copy its `Toby/nets/toby2_b.pt`. The other files
   (`toby2_level.pt`, `toby2_level_cal.json`, `toby2_lhead.pt`, the product files) are already in `nets/`. Checksums: [BUILD.md](BUILD.md).
3. Create a Python 3.11 environment, then `pip install -r requirements.txt` (on Linux, the CPU build of PyTorch:
   `pip install torch==2.4.1 --index-url https://download.pytorch.org/whl/cpu`).
4. Install [Stockfish 19](https://stockfishchess.org/download/) and set `TOBY_STOCKFISH` to its path (or put it in `stockfish/`
   next to `toby_uci.py`).
5. Add Toby as a UCI engine with a small launcher script, for example:
   ```
   #!/bin/sh
   export TOBY_STOCKFISH=/path/to/stockfish
   exec /path/to/venv/bin/python /path/to/Toby/toby_uci.py
   ```

Check: `uci` prints `info string toby version 2.3`, and no line says a file is missing.

## Speed

* With an NVIDIA graphics card, in Accurate: final analysis of a position in about 0.7 s (NVIDIA T4), up to 3.7 times faster than Toby 1.0.
* On the processor alone: about 1 s per position; a first, provisional answer from the network in about 0.2 s.
* The first answer after starting takes a few seconds more.

## Options

| Option | Meaning |
|---|---|
| `White Rating`, `Black Rating` | The ratings of the two players. |
| `Rating Source` | FIDE (over the board), Lichess or Chess.com (online): Classical, Rapid or Blitz lists; Lichess Bullet (converted with the Lichess Blitz table, as in Toby 2's training data). |
| `Time Control` | Classical, Rapid, Blitz or Bullet. Bullet: online play. Below 10 s on the clock (without `movetime`), the network answers alone, without Stockfish values. |
| `White Clock`, `Black Clock` | The seconds left on each clock at the position on the board, for analysis; -1 (default): unknown. Both are needed. In a game, Toby takes them from `go wtime btime`. |
| `Base Time`, `Increment` | The game's time control in seconds (base time, increment); 0 / -1 (default): unknown, or the increment taken from the `go` command. Used with the clocks only: 10 s left is worth more with an increment. |
| `Temperature` | Temperature of the drawn move when Toby plays a game (hidden `Mode` = Human), in hundredths; the probabilities shown never change. -1 (default): 1.2 in Bullet, 1.0 otherwise; 0: the most likely move. |
| `Toby 2 Product` | Standard (any computer) or Accurate (NVIDIA graphics card; classical, from 2400; listed only where it can run). |
| `Network Device` | Where the network runs: Auto (default: the product's choice), CPU or GPU. |
| `Network Threads`, `Stockfish Threads` | Processor threads of the network and of Stockfish; 0 (default): automatic. |
| `Move Evaluations` | Toby 2 (default): the win / draw / loss of each move, for these players; Off. |
| `Position Evaluation` | Toby 2 (default): the position's win / draw / loss from the likely moves; Network: the network's own estimate. |
| `Deepening` | On (default): in infinite analysis, refines the win / draw / loss of the most likely moves. |
| `White Player`, `Black Player` | Empty (default), or a player's name: in the opening, Toby also counts what this player already played in the same position. Past games come from [Gaby](https://gaby.tribychess.org), downloaded from toby.tribychess.org. For namesakes, add the year of birth or the FIDE id: `Novikov, Roman 2004`. Empty the box for another game. |
| `Download All Players` | A button: every player's past games at once (467 MB), to work without internet. |
| `Game Date` | The date of the game on the board (`2026.12.28`): only earlier games count. Empty: today, fine for a new game. Fill it in for an old game: otherwise the game itself and the later ones count, and Toby may already know the move played. Toby says which date it uses in its info line. |
| `Player History` | On (default): uses the players above, or the files given by the interface (`White History File`, `Black History File`). No effect without them. |
| `Provisional Lines` | On (default): a first answer from the network, then the full answer (not under a game clock). |
| `Leela Head` | Accurate only: Product (default: on in classical when the player to move is rated 2400 or more), On or Off. |
| `Display` | ChessBase, Nibbler, Standard or Full (for interfaces built for Toby, such as Siby); detected automatically. |
| `MultiPV`, `UCI_ShowWDL` | Number of lines shown (default 500: every listed move) and the win / draw / loss in each line. |

## Limits

* Win / draw / loss: in classical, on average about 2 points too optimistic for the side to move from 2250 up; online rapid and blitz
  predict too many draws. Toby's Stockfish budget can miss a very deep win or a fortress.
* Blunders: in classical, Toby 2 blunders a little less than real players below about 2100, and the correction is slightly too strong
  between 2100 and 2600.
* On Windows and Linux, Accurate needs an NVIDIA graphics card. On Linux it runs on RTX 30xx / 40xx, A40, A5000 and L4 cards; on other cards Toby says so and uses
  Standard.
* Lichess and Chess.com ratings are converted to FIDE with public tables.
* The level estimate of a game review is a fun tool: with the players' ratings it mostly reflects them; without, one game cannot tell
  levels above about 2500 apart.

## Triby

**Siby**, my free chess GUI built around Toby, and **Gaby**, a database of more than 13 million games, are available at
[tribychess.org](https://tribychess.org). Toby, Siby and Gaby: **Triby**, free, open source and without ads.

## Quick start

Unzip a package, then add `toby.exe` (in the `Toby` folder; Linux: `toby`) as a UCI engine in your interface.

**ChessBase:** Engines > Create UCI engine > choose Toby; open its options and set White Rating, Black Rating, Rating Source, Time Control and Display = ChessBase. Start an analysis and wait a few seconds.
In the lines, the score column is the percentage of players of that rating who play the move, and the bar / numbers are its win, draw and loss. When it is Black's turn ChessBase shows the numbers with a minus sign: read the absolute value.

**Nibbler:** Engine > Choose engine > Toby (Toby detects Nibbler by itself). Each line reads `52.9%  d4  (N: 45.67%, P: 34.43%, WDL: 436 235 329)`: expected result of the move, `N` = Toby's probability, `P` = the network's probability before Toby's correction by the move values, `WDL` = win / draw / loss in per mille.
Copy the files of `nibbler_scripts` (Windows packages) into Nibbler's scripts folder (menu Engine > Custom scripts) to set the time control and the ratings in three clicks.

While it thinks: with Provisional Lines on, the network's first answer appears at once, then Toby's final answer.

## Licence and credits

* Toby: **AGPL v3** (`LICENSE`, `NOTICE.md`).
* Shipped in the packages, with their own licences (details in `NOTICE.md`): Stockfish 19 (GPL v3); Toby 2's network, a modified Leela
  Chess Zero network (GPL v3 or later); in the full packages, Leela Chess Zero `lc0` v0.32.1 with the BT3 network and the NVIDIA CUDA
  libraries; PyTorch and NumPy (BSD-3-Clause), python-chess (GPL v3).
* Rating tables: [ChessGoals](https://chessgoals.com/rating-comparison/). Games: The Week in Chess and Lichess (CC0).

## Support

Contributions are welcome: code, games, tests in other interfaces. If you value this work, please consider
[a donation](https://tribychess.org/support).
