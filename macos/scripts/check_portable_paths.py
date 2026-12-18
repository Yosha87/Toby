#!/usr/bin/env python3
"""Check publishable source for hard-coded workstation paths (AGPL-3.0)."""
import re
import subprocess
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
        if any(p in line for p in patterns) or re.search(r'[A-Za-z]:\\(?:Toby|build|src|Python312)(?:\\|\b)', line):
            bad.append(f'{name}:{number}')
if bad:
    raise SystemExit('Workstation path references: ' + ', '.join(bad))
print('PASS: publishable text contains no hard-coded workstation directory references')
