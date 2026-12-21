"""Reference for Toby 2.1's rating conversion (toby_rating_convert.to_fide, with the rule of toby_uci.strength_E: Lichess bullet -> blitz table).
Usage: python3 ref_elo.py TOBY_REPO > ref_elo.json"""
import sys, json
sys.path.insert(0, sys.argv[1])
from toby_rating_convert import to_fide
out = []
for pf, cads in (('lichess', ('blitz', 'rapid', 'bullet', 'classical')), ('chesscom', ('blitz', 'rapid', 'bullet'))):
    for cad in cads:
        for r in range(400, 3301, 25):
            out.append([pf, cad, r, to_fide(r, pf, 'blitz' if (pf, cad) == ('lichess', 'bullet') else cad)])
json.dump(out, sys.stdout)
