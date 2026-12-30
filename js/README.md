# Toby 2 in JavaScript (browser port)

A JavaScript port of the Toby 2 **Standard** inference pipeline, written for the Lab of the Yoshacadémie website
(https://yoshacademie.fr). It is a port of `toby2.py` / `toby2net/` in this repository, not a fork: same network weights
(converted to ONNX), same input encoding, same Stockfish recipe, same blunder penalty. It runs in the browser with
onnxruntime-web and a Stockfish WebAssembly build, or in Node with onnxruntime-node for the tests.

Toby 2 **Accurate** (Leela on an NVIDIA GPU) is not ported.

## Fidelity

With the same Stockfish as the Python engine, the port gives the same moves and the same move probabilities as Toby 2:

| Check | Result |
|---|---|
| Network, encoding, heads and penalty, fp32 body, 123 positions (`test_toby.mjs`) | 123/123 same move and top 3; probabilities within 2.3e-6 |
| Full pipeline against `Toby2Search.run`, fp32 body, 40 positions (`test_complet.mjs`) | 40/40 same move, candidates and Stockfish values; probabilities within 1.3e-5 |
| Same, with the 8-bit body served to browsers | 38/40 same move; probabilities: max difference 0.12, mean 5.0e-4 |

**Choice of Stockfish.** The port works with any UCI Stockfish (`stockfish_toby.mjs`); the integrator chooses:

- **full Stockfish 19** (WebAssembly build, about 75 MB more to download): the same moves and probabilities as Toby 2, as above;
- **Stockfish 19 lite** (small NNUE): lighter and faster, but Toby 2 was trained with the full Stockfish values. On 40 positions,
  8-bit body + Stockfish 19 lite plays the same move as fp32 body + full Stockfish 19 in 38/40 cases; probabilities differ by at
  most 0.16 (mean 1.5e-3). Pass `{ recette: RECETTE_LITE }` to `analyser()`.

The Lab of yoshacademie.fr uses Stockfish 19 lite.

Details, all results and how to rerun them: [PORTING.md](PORTING.md).

## Network files

Built from `toby2_b.pt` (SHA-256 3219cfc6f01bcd218441f67466475f27b05174fd462c40c8a4053d9753a1b281) and
`nets/toby2_level.pt` by [convertir.py](convertir.py), which rebuilds them bit for bit:

| File | Size (bytes) | SHA-256 |
|---|---|---|
| [toby2_b.body.b8lot.onnx](https://toby.tribychess.org/onnx/2.1/toby2_b.body.b8lot.onnx) (body, 8-bit weights) | 205491214 | 3908b6fc75f24849d7306e3c15b89612871472d6f5386b6ad2dd41d456856894 |
| [toby2_b.heads.onnx](https://toby.tribychess.org/onnx/2.1/toby2_b.heads.onnx) (heads) | 19505506 | 1b39b91ee3e4d4a34a4f9241b8dc578a4d433db8d702bedac24da30cb7293075 |
| `toby2_level.f16.bin` (playing-strength head) | 3482758 | cdb3098b1d3b3bcd5e44de4d2ef88d3f80e745fbedce7508cab1a168e875519e |

## Modules

- `toby.mjs`: the engine (`creerToby`, `analyser`, `historique`, `coupsLegaux`, `jouer`).
- `stockfish_toby.mjs`: Toby's three-search Stockfish recipe for any UCI Stockfish (WebAssembly worker or process).
- `niveau.mjs`: playing-strength estimate from the moves of a game, as in Siby.
- `elo.mjs`: Lichess / Chess.com rating to FIDE equivalent.
- `think_time.mjs`: a human-like thinking time for games against Toby. **It has no counterpart in the Python engine.**
- `entree_navigateur.mjs`, `demo.html`: browser entry point and a minimal demo.
- `ref_*.py`, `test_*.mjs`, `comparer_sf.mjs`: reference outputs from the Python engine and the comparisons (moves, Stockfish recipe, rating conversion, clock inputs).

Identifiers are in French (the Lab imports them by these names); comments and documentation are in English.

## Licence

AGPL-3.0, like the rest of this repository. The network is a modified Leela BT4 network (GPL-3.0). See
[NOTICE.md](../NOTICE.md).
