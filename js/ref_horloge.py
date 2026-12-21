"""Reference for the clock encoding (toby2.Toby2Net.side_inputs, the encode.side_inputs path), partial clocks included.
Usage: python3 ref_horloge.py TOBY_REPO > ref_horloge.json"""
import sys, json, itertools
sys.path.insert(0, sys.argv[1]); sys.path.insert(0, sys.argv[1] + '/toby2net')
import toby2
toby2._load_mods()
from toby2 import Toby2Net
out = []
for base, inc, clk, clko in itertools.product((None, 0, 60, 180, 900, 5400), (None, 0, 1, 2, 30), (None, 0, 3.5, 45, 600, 7000), (None, 0, 12, 300, 6000)):
    for cad, venue in (('bullet', 'online'), ('blitz', 'online'), ('rapid', 'otb'), ('classical', 'otb')):
        out.append({'h': [base, inc, clk, clko], 'cad': cad, 'lieu': venue, 'side': [float(x) for x in Toby2Net.side_inputs(base, inc, clk, clko, cad, venue).view(-1)]})
json.dump(out, sys.stdout)
