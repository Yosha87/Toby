// The fixed positions Toby runs on the graphics card when it starts, to check its answer against the processor's
// (static/gpu_check.json, written by test/make_gpu_check.mjs). One position alone, then two at once (the two ways the body is run).
const START = 'rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1';
const RUY = 'e2e4 e7e5 g1f3 b8c6 f1b5 a7a6 b5a4 g8f6 e1g1 f8e7 f1e1 b7b5 a4b3 d7d6 c2c3 e8g8'.split(' ');
export const GPU_CHECK = [
  [[START, RUY.slice(0, 4), 1500, 1500, 'classical', 'otb']],
  [[START, RUY, 2700, 2650, 'classical', 'otb'], [START, RUY.slice(0, 7), 1200, 1250, 'blitz', 'online']],
];
// largest gap allowed, in probability (of a move, or of a win / draw / loss)
export const GPU_TOLERANCE = 0.02;
