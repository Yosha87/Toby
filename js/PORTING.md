# JavaScript port of Toby 2 Standard

Source: Yosha87/Toby repository (`toby2.py`, `toby_uci.py`, `toby2net/`), network `toby2_b.pt` (sha256 3219cfc6…), product `nets/toby2_standard.json`.

## What Toby 2 Standard does for a position (analysis, classical time control, over the board)

`analyser()` in `toby.mjs` (`Toby2Search.run`) and `stockfish_toby.mjs`:

1. **Encoding** (`Toby2Net.encode`, `leela_torch.lc0_history` / `lc0_planes` / `planes_tensor`): lc0 input format **classical (1)**, so **no transform** (t = 0). 112 planes of 8×8:
   - 8 history positions (most recent first), 13 planes each: our 6 pieces, their 6 pieces, repetition. Boards seen from the side to move (ranks reversed for Black), history stopped at the start of the game;
   - 104-107: castling (us O-O-O, us O-O, them O-O-O, them O-O), full planes;
   - 108: full if Black is to move; 109: 50-move rule (raw half-moves); 110: 0; 111: ones.
2. **Context** (`extra`, 36 values): `rating_rbf(E)` (12), `rating_rbf(Eo)` (12), time-control inputs (12) = [clock inputs × 6, time control one-hot (bullet, blitz, rapid, classical), venue one-hot (online, otb)] × 10. E = FIDE Elo of the side to move, Eo = that of the opponent. Without a clock the 6 clock inputs are 0 (unknown clocks).
3. **Body** (ONNX, ~0.6 s in the browser): planes (1,112,8,8) + extra (1,36) → x (1,64,1024). `preparerLot` runs several positions in one batch when the body was exported with a variable batch size.
4. **Heads, values masked** (ONNX): the network's top 3 (stable sort).
5. **Stockfish, every move** (in parallel with the body): hash cleared, then MultiPV over all legal moves, 100,000 nodes, FEN only, **with the fifty-move counter given as 0 when it is under 40** (it changes a short search a lot, the position hardly at all). Values (cp for the side to move, mates ±10000) from the deepest **complete** iteration (every move scored, depth ≥ 8, no bound) within the budget, otherwise the shallowest complete one. An iteration counts as within the budget by the line that completed it: Stockfish prints it again, with the final node count, when the search stops in the middle of the next one.
6. **Stockfish, free search** (`lignes`): MultiPV 3 on the same position, 200,000 nodes, **hash kept** from step 5 (no `ucinewgame`, no `Clear Hash`). Values from the deepest iteration in which the three lines are exact; they replace those of step 5. **Candidates** = network top 3 + these three moves, without duplicates, in that order.
7. **Stockfish, deepening** (`etendre`): MultiPV over the candidates (`searchmoves`, in their order), 100,000 nodes, hash still kept; the last line of each MultiPV rank, as python-chess reads it. These values replace the earlier ones.

   The budgets are `RECETTE` in `toby.mjs` (`toby_uci.T2_NODES`). With **Stockfish lite**, pass `{ recette: RECETTE_LITE }` (100,000 / 150,000 / 150,000): on real games the engine's budgets lowered the lite build's likelihood, these did not. `RECETTE_V2` is the previous recipe: 150,000 nodes on every move, then 250,000 on the network's top 3 + Stockfish's top 2, hash cleared, true counter (the engine: `TOBY2_VALUES=V2`).

8. **Heads with values** (option C): per move [ES(move), ES(best), 1, 0, 0, 0, 0] + the 24 RBFs of the two Elos; summary [ES(best), ES(1st) − ES(2nd), 1, 0, 0, 1]. ES = Expected Score, ES(R, E) = 100·(0.5 + 0.5·(2/(1+exp((−0.00000274·R + 0.00048)·E)) − 1)), with R the Elo of the side to move and E the evaluation in centipawns (capped at ±2000, mates ±10000), here as a fraction (0-1).
9. **Blunder penalty** (classical only, the only group in the product file): log p'(m) = log p(m) − β(E) · (ES(best) − ES(m)) in points (0-100), β = monotone PCHIP over the knots of the product file, flat outside the knots; renormalisation. Only the "knots" form is implemented (the one the product file uses).
10. **Move played** = the most likely one. W/D/L of the position = output of the head (loss, draw, win).

## Also in the port

- **Per-move W/D/L** (`toby2.child_set`, `child_wdl`, `toby_uci.c7_correct`): `coupsEnfants` picks the moves (most likely up to 99% of the mass, at least 3, plus extra moves); `wdlEnfant` runs network B on the child position (values masked, Elos swapped), then the product file's `wdl_correction` with the move's Stockfish value (2.2: C7, `toby_uci.c7_correct`, by time control and venue; bullet gets no correction); `wdlEstime` is a provisional W/D/L from the Stockfish value alone, without the network; `moyenneEnfants` averages them weighted by probability. `analyser()` does not call these: the caller does.
- **Clocks**: `horloge = { base, inc, clk, clko }` (seconds), passed to `contexte`, `preparer` or `analyser(…, { horloge })`, fills the 6 clock inputs as `encode.side_inputs` does. Any value may be unknown (`null` / `undefined`), with the same masks as `encode.side_inputs`: the clocks count only if `clk` and `clko` are both known, and the share of the base also needs the base.
- **Bullet**: accepted as a time control input; as in Python, no blunder penalty and no W/D/L correction.
- **Provisional display**: `analyser(…, { provisoire })` receives the masked-values distribution while Stockfish runs (`toby_uci` `t2_provisional`).
- **Game review**: `lignes` and `noter` in `stockfish_toby.mjs` use the Lab's game review rule (values from the deepest iteration in which every MultiPV rank is exact, as Siby does), not python-chess's rule.

## Not in the port

- Toby 2 Accurate (the Leela head, with an lc0 search on a GPU).
- The early work on the next positions in `Toby2Search.run` (it does not change the output).
- `toby_uci`'s Temperature option: `analyser()` returns the most likely move, with no sampling.

## Other modules

### `niveau.mjs`: playing strength from the moves

Estimates a player's Elo from the moves played, as Siby does: Toby 2's level head (`toby2net/levelgen.py`, `GenService.move`; weights `nets/toby2_level.pt`, served as `toby2_level.f16.bin`) and the calibration `nets/toby2_level_cal.json` (copied into `CALIBRATION`, with its display fields). For each half-move, `passes` / `passesLot` run the body at two anchor Elos (1600, 2400); `creerNiveau(bytes).coup()` then gives the log-likelihood of the move played on the grid 1200..3000 (step 25), with an extra term for the move's ES loss when Stockfish values are given. `estimation()` turns one side's summed curve into an Elo and a spread, either with the game's Elo or from the moves alone. Bullet uses the blitz tables.

### `elo.mjs`: rating conversion

`versFide` converts Lichess / Chess.com ratings to their FIDE equivalent with the tables and rules of `toby_rating_convert.py` (conversion v2, ChessGoals data), as Toby 2.1 uses them (`toby_uci.strength_E`): Lichess bullet uses the blitz table; Chess.com bullet uses its bullet column (below its first FIDE point, the route through Lichess keeps the Lichess bullet column, as `to_fide` does). `lieuDe` gives the venue as `toby_uci.venue` does: online in bullet whatever the source, otherwise online when the rating comes from a platform in rapid or blitz.

### `think_time.mjs`: human thinking time

`sampleThinkTime(state, rng, opts)` draws a human-like thinking time (seconds) for Toby's moves in a game. It has no counterpart in the Python engine. The model mixes an "instant move" (premove, 0.2 s) with a log-normal, depending on the clocks, the move number, the Elo, Toby's distribution (entropy, top-1 probability), the ES gap between Stockfish's two best moves, check and the number of legal moves. The coefficients (`THINK_MODEL`, per time control) were fitted on Lichess games from November 2026 (`%clk` to the second, censored likelihood). On 30% of held-out games, mean times match the real ones within about 5%. Losses on time without a guard, simulated vs real: bullet 24.4% vs 26.0%, blitz 11.0 vs 11.8, rapid 4.0 vs 4.4, classical 10.1 vs 4.4; so in classical the time is capped by default at the clock minus 0.3 s (`opts.flagGuard`). The fitting script and data are not published.

### `convertir.py`: the served files

Builds the files the Lab serves from `toby2_b.pt` and `nets/toby2_level.pt`:

1. `toby2.py onnx`: `toby2_b.body.onnx` (fp32) and `toby2_b.heads.onnx`;
2. body: Gemm → MatMul + Add (MatMulNBits only quantizes MatMul);
3. body: 8-bit symmetric weight quantization in blocks of 32 (onnxruntime MatMulNBits) → `toby2_b.body.b8.onnx`;
4. body: variable batch size → `toby2_b.body.b8lot.onnx` (used by the Lab and `demo.html`);
5. level head → `toby2_level.f16.bin` (flat float16 tensors).

Versions used for the published files: torch 2.15.0, onnx 1.23.2, onnxruntime 1.29.0. It rebuilds the Lab's files bit for bit (same SHA-256):

| File | SHA-256 |
|---|---|
| `toby2_b.heads.onnx` | 1b39b91ee3e4d4a34a4f9241b8dc578a4d433db8d702bedac24da30cb7293075 |
| `toby2_b.body.b8lot.onnx` | 3908b6fc75f24849d7306e3c15b89612871472d6f5386b6ad2dd41d456856894 |
| `toby2_level.f16.bin` | cdb3098b1d3b3bcd5e44de4d2ef88d3f80e745fbedce7508cab1a168e875519e |

### `comparer_sf.mjs`

Runs `analyser()` on the positions of `ref_complet.json` with two (Stockfish command, body) pairs and compares B with A: same move, same candidates, probability differences (max, mean), W/D/L difference, largest cp difference.

## Verification

The `ref_*.py` scripts produce, with Toby's Python code, the reference inputs and outputs on real positions with history; the `test_*.mjs` scripts redo them in JavaScript and compare:

- `test_toby.mjs` (`ref_toby.py`): encoding, context, heads, penalty, with the same Stockfish values injected on both sides (the port is tested independently of Stockfish);
- `test_sf.mjs` (`ref_sf.py`): the Stockfish recipe, its three searches;
- `test_complet.mjs` (`ref_complet.py`): `analyser()` end to end against `Toby2Search.run` + `blunder_penalty`;
- `test_enfants.mjs` (`ref_enfants.py`): per-move W/D/L, raw and corrected (classical);
- `test_niveau.mjs` (`ref_niveau.py`): the level curves and the estimate;
- `test_elo.mjs` (`ref_elo.py`): rating conversion and venue;
- `test_horloge.mjs` (`ref_horloge.py`): the clock encoding, partial clocks included.

## Results

15 December 2026 (fp32 body):

| Check | Result |
|---|---|
| `test_toby.mjs`: encoding, context, heads, penalty (123 positions: games, castling, en passant, promotions, repetitions, 50 moves, 40 positions from the Yoshacadémie puzzle collection (Arsenal)) | 123/123 identical (planes, legal moves, chosen move, top 3); max difference 2.3e-6 on probabilities, 1.7e-6 on W/D/L |
| `test_sf.mjs`: JS Stockfish recipe vs python-chess (same Stockfish 16) | 40/40: same values and depths, passes 1 and 2 |
| `test_complet.mjs`: `analyser()` vs the real `Toby2Search.run` + `blunder_penalty` | 40/40: same move, same candidates, same Stockfish values, same FEN; max difference 1.5e-6 (probabilities), 1.4e-6 (W/D/L) |

21 December 2026:

| Check | Result |
|---|---|
| `test_toby.mjs` (fp32 body), rerun | 123/123 identical; max difference 2.3e-6 on probabilities |
| `test_toby.mjs` with the Lab body (`toby2_b.body.b8lot.onnx`) | 122/123 same move, 117/123 same top 3; probabilities: max difference 0.021, mean 3.9e-4; W/D/L: max difference 0.024 |
| `test_complet.mjs` with the Lab body | 40/40 same move, 38/40 same candidates (same set, different order), 40/40 same Stockfish values; probabilities: max difference 0.024, mean 4.3e-4; W/D/L: max difference 0.014 |
| `comparer_sf.mjs`: Stockfish 19 lite vs full Stockfish 19 (wasm, Node, fp32 body) | 38/40 same move, 17/40 same candidates; probabilities: max difference 0.067, mean 1.9e-3; W/D/L: max difference 0.068 |
| `comparer_sf.mjs`: the Lab (b8lot body + Stockfish 19 lite) vs fp32 body + full Stockfish 19 | 38/40 same move, 15/40 same candidates; probabilities: max difference 0.066, mean 2.0e-3; W/D/L: max difference 0.068 |
| `test_elo.mjs`: `versFide` vs Toby 2.1's `to_fide` + `strength_E` (819 points: Lichess 4 time controls, Chess.com 3, 400 to 3300 by 25) | difference 0; the 12 venues (`lieuDe`, 3 sources × 4 time controls) right |
| `test_horloge.mjs`: `contexte()` vs `Toby2Net.side_inputs` of Toby 2.1 (3600 cases: base, inc, clk, clko each known or not, 4 time controls) | 0 different; max difference 9.5e-7 |

30 December 2026, the three-search recipe (40 positions: 36 from over-the-board classical games, a tactic with and without its game, a fifty-move counter of 57, a single legal move; Stockfish 19):

| Check | Result |
|---|---|
| `test_sf.mjs`: JS recipe vs python-chess | 40/40: same values, order and depths in the three searches |
| `test_complet.mjs` (fp32 body) vs `Toby2Search.run` + `blunder_penalty` | 40/40: same move, same candidates, same Stockfish values; max difference 1.3e-5 (probabilities), 1.3e-6 (W/D/L) |
| `test_complet.mjs` with the 8-bit body (`b8lot`) | 38/40 same move, 38/40 same candidates, 40/40 same Stockfish values; probabilities: max difference 0.12, mean 5.0e-4; W/D/L: max difference 0.006 |
| `comparer_sf.mjs`: Stockfish 19 lite (`RECETTE_LITE`) vs full Stockfish 19 (fp32 body) | 39/40 same move, 21/40 same candidates; probabilities: max difference 0.067, mean 1.2e-3; W/D/L: max difference 0.074 |
| `comparer_sf.mjs`: b8lot body + Stockfish 19 lite vs fp32 body + full Stockfish 19 | 38/40 same move, 21/40 same candidates; probabilities: max difference 0.16, mean 1.5e-3; W/D/L: max difference 0.074 |

The two tables above were made with the earlier recipe (two searches).

In an earlier version of the Lab (from the addition of its game review until 21 December 2026), `etendre` (pass 2) used the Lab's game review rule (last complete iteration) instead of python-chess's rule by mistake: only 11/40 values were identical. Fixed; the game review now uses `noter`.

Note: `ref_complet.py` hangs on exit (python-chess engine not closed); the JSON is complete as soon as "40" is printed.

Browser (`demo.html`, Chromium, 4 threads, 8-bit body + Stockfish 19 lite; measured with `toby2_b.body.b8.onnx`, before `demo.html` moved to `toby2_b.body.b8lot.onnx`):

| Step | Time |
|---|---|
| Loading (files already on disk) | 13 s |
| First move (warm-up) | 2.4 s |
| Following moves: body | 0.35 to 0.45 s |
| Following moves: first search + body in parallel (earlier recipe) | 0.5 to 0.6 s |
| Following moves: second search (earlier recipe) | 0.3 to 0.4 s |
| **Following moves: total** | **0.8 to 1.1 s** |

Known limitation: the browser Stockfish is the "lite" version (small NNUE network). Toby was trained with the values of the full Stockfish: at equal nodes, the values differ slightly, and so do the probabilities (see `comparer_sf.mjs` above). Option: load the full Stockfish 19 as wasm (about +75 MB) for the exact mode.

`ort.env.wasm.wasmPaths` must be an absolute URL (`new URL('ort/', location.href).href`), otherwise onnxruntime-web 1.31 cannot find its module.
