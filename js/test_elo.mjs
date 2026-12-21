// node test_elo.mjs ref_elo.json: versFide against Toby 2.1, and the venue (toby_uci.venue)
import fs from 'fs'; import { versFide, lieuDe } from './elo.mjs';
const ref = JSON.parse(fs.readFileSync(process.argv[2], 'utf8')); const ec = {};
for (const [pf, cad, r, f] of ref) ec[pf + ' ' + cad] = Math.max(ec[pf + ' ' + cad] || 0, Math.abs(versFide(r, pf, cad) - f));
const lieu = { 'fide classical': 'otb', 'fide rapid': 'otb', 'fide blitz': 'otb', 'fide bullet': 'online', 'lichess classical': 'otb', 'lichess rapid': 'online',
  'lichess blitz': 'online', 'lichess bullet': 'online', 'chesscom classical': 'otb', 'chesscom rapid': 'online', 'chesscom blitz': 'online', 'chesscom bullet': 'online' };
const lieuxFaux = Object.entries(lieu).filter(([k, v]) => lieuDe(...k.split(' ')) !== v).map(([k]) => k);
console.log(JSON.stringify({ points: ref.length, ecart_max: Math.max(...Object.values(ec)), par_cadence: ec, lieux_faux: lieuxFaux }));
