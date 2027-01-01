// A stand-in for Lichess's analysis controller (site.analysis) and board, for testing the extension without lichess.org.
// Query string: theme=dark|light, sf=on|off (Lichess's engine shown or not), kind=game|broadcast|free, tags=JSON (broadcast: the PGN tags), allowed=0|1, flip=1, ply=N, tour=ID and chapter=ID (broadcast: the tournament and the game), letters=1 (Lichess's "Piece notation: letter"),
import { Chess } from 'chessops/chess';
import { parseFen, makeFen } from 'chessops/fen';
import { parseUci } from 'chessops/util';
import { makeSan } from 'chessops/san';

const q = new URLSearchParams(location.search);
document.documentElement.className = q.get('theme') === 'light' ? 'light' : 'dark';
if (q.get('letters') === '1') document.body.classList.add('piece-letter');
const kind = q.get('kind') || 'game';
const START = 'rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1';
const LINE = (q.get('moves') || 'e2e4 e7e5 g1f3 b8c6 f1b5 a7a6 b5a4 g8f6 e1g1 f8e7 f1e1 b7b5 a4b3 d7d6 c2c3 e8g8 h2h3').split(' ');   // moves=: another game, in UCI

const nodes = [{ fen: START, uci: null, ply: 0 }];
let pos = Chess.fromSetup(parseFen(START).unwrap()).unwrap();
for (const u of LINE) {
  const san = makeSan(pos, parseUci(u));
  pos.play(parseUci(u));
  nodes.push({ fen: makeFen(pos.toSetup()), uci: u, san, ply: nodes.length });
}
if (q.get('clocks')) q.get('clocks').split(',').forEach((c, i) => { if (nodes[i + 1]) nodes[i + 1].clock = +c; });   // clocks=: after each half-move, in hundredths of a second as Lichess keeps them
nodes.forEach((n, i) => { n.children = nodes[i + 1] ? [nodes[i + 1]] : []; });
const startPly = q.has('ply') ? +q.get('ply') : nodes.length - 1;
const study = kind === 'broadcast' ? {
  relay: q.get('tour') ? { data: { tour: { id: q.get('tour') } }, round: {} } : q.get('start') ? { round: q.get('start') === 'finished' ? { finishedAt: 1 } : { startsAt: +q.get('start') } } : {}, isCevalAllowed: () => true,
  data: { chapter: { id: q.get('chapter') || 'ch1', tags: q.get('tags') ? JSON.parse(q.get('tags')) : [['White', 'Player A'], ['Black', 'Player B'], ['WhiteElo', q.get('elo') || '2731'], ['BlackElo', q.get('elo') || '2690'],
    ['TimeControl', '40/5400+30:1800+30'], ['Site', 'Wijk aan Zee']] } },
} : null;
const ctrl = {
  data: { game: { variant: { key: 'standard' }, speed: q.get('speed') || 'blitz' },
    ...(q.get('tc') ? { clock: { initial: +q.get('tc').split(' ')[0], increment: +q.get('tc').split(' ')[1] } } : {}),   // tc=: 'seconds increment'
    player: { color: 'white', rating: 2210 }, opponent: { color: 'black', rating: 2145 } },
  study, synthetic: kind === 'free', ongoing: false,
  nodeList: nodes.slice(0, startPly + 1), node: nodes[startPly], path: 'x'.repeat(startPly),
  isCevalAllowed: () => q.get('allowed') !== '0',
  getOrientation: () => (q.get('flip') ? 'black' : 'white'),
  playUci(u) {
    const p = Chess.fromSetup(parseFen(this.node.fen).unwrap()).unwrap();
    const san = makeSan(p, parseUci(u));
    p.play(parseUci(u));
    const n = { fen: makeFen(p.toSetup()), uci: u, san, ply: this.node.ply + 1, children: [] };
    this.node.children = [n, ...this.node.children.filter(c => c.uci !== u)];
    this.nodeList = [...this.nodeList.slice(0, this.node.ply + 1), n];
    this.node = n; this.path += 'y';
    draw();
  },
};
window.site = { analysis: ctrl };
// go to a ply of the main line (as Lichess's arrows do)
window.fakeGo = ply => { ctrl.nodeList = nodes.slice(0, ply + 1); ctrl.node = nodes[ply]; ctrl.path = 'x'.repeat(ply); draw(); };

if (q.get('sf') === 'off') {   // Lichess with its engine off (local evaluation disabled, gauge not shown)
  document.querySelector('.eval-gauge').remove();
  document.querySelector('.ceval').remove();
  document.querySelector('.pv_box').remove();
} else document.querySelector('main').classList.add('gauge-on');

const GLYPH = { k: '♚', q: '♛', r: '♜', b: '♝', n: '♞', p: '♟' };
function draw() {
  const board = document.querySelector('.analyse__board');
  board.innerHTML = '';
  const rows = ctrl.node.fen.split(' ')[0].split('/');
  const flip = ctrl.getOrientation() === 'black';
  const cells = [];
  rows.forEach((r, y) => {
    let x = 0;
    for (const ch of r) {
      if (/\d/.test(ch)) { for (let i = 0; i < +ch; i++) cells.push({ x: x++, y, p: null }); }
      else cells.push({ x: x++, y, p: ch });
    }
  });
  if (flip) cells.reverse();
  for (const c of cells) {
    const d = document.createElement('div');
    d.className = ((c.x + c.y) % 2 ? 'd' : 'l') + (c.p ? (c.p === c.p.toUpperCase() ? ' w' : ' b') : '');
    d.textContent = c.p ? GLYPH[c.p.toLowerCase()] : '';
    board.append(d);
  }
  const mv = document.querySelector('.analyse__moves');
  mv.innerHTML = '';
  ctrl.nodeList.slice(1).forEach((n, i) => {
    if (i % 2 === 0) { const ix = document.createElement('index'); ix.textContent = i / 2 + 1; mv.append(ix); }
    const m = document.createElement('move'); m.textContent = n.san; if (n === ctrl.node) m.className = 'active'; mv.append(m);
  });
}
draw();
