// Entry point of the browser bundle: window.TobyLab (onnxruntime-web is loaded separately, as the global `ort`).
import { creerToby, analyser, historique, coupsLegaux, jouer } from './toby.mjs';
import { creerStockfish } from './stockfish_toby.mjs';
window.TobyLab = { creerToby, analyser, historique, coupsLegaux, jouer, creerStockfish };
