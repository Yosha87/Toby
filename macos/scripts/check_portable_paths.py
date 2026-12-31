#!/usr/bin/env python3
"""Check publishable source for hard-coded workstation paths (AGPL-3.0)."""
import re
from pathlib import Path
from source_files import publishable_files

repo = Path(__file__).resolve().parents[2]

roots = ['/' + n + '/' for n in ('Users', 'home', 'vol', 'private')]
patterns = roots + ['/' + 'opt/homebrew', '/' + 'opt/toby-build']
bad = []
for path in publishable_files(repo):
    name = str(path.relative_to(repo))
    try:
        text = path.read_text()
    except UnicodeError:
        continue
    for number, line in enumerate(text.splitlines(), 1):
        # The upstream CUDA recipe records training provenance, not a runtime path.
        if name == 'nets/toby2_accurate.json' and re.fullmatch(
                r'\s*"source_model": "/vol' r'/v7/runs/[\w.-]+/[\w.-]+\.pt",', line):
            continue
        if any(p in line for p in patterns) or re.search(r'[A-Za-z]:\\(?:Toby|build|src|Python312)(?:\\|\b)', line):
            bad.append(f'{name}:{number}')
if bad:
    raise SystemExit('Workstation path references: ' + ', '.join(bad))
print('PASS: no hard-coded workstation paths outside upstream model provenance')
