#!/usr/bin/env python3
"""Check platform isolation without requiring torch/GPU hardware (AGPL-3.0)."""
import ast
import json
import sys
import types
from pathlib import Path

repo = Path(__file__).resolve().parents[2]
tree = ast.parse((repo / 'toby_uci.py').read_text())
functions = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in ('t2_device', '_t2_device_macos')]
code = compile(ast.Module(body=functions, type_ignores=[]), '<device-policy>', 'exec')
saved = sys.modules.get('torch')
results = []
try:
    for platform in ('linux', 'win32', 'darwin'):
        cases = [('Auto', 'cpu', True, 'mps' if platform == 'darwin' else 'cpu'),
                 ('Auto', 'cuda', True, 'mps' if platform == 'darwin' else 'cuda'),
                 ('CPU', 'cuda', True, 'cpu'), ('GPU', 'cuda', False, 'mps' if platform == 'darwin' else 'cpu')]
        for selection, config, cuda, expected in cases:
            sys.modules['torch'] = types.SimpleNamespace(cuda=types.SimpleNamespace(is_available=lambda: cuda),
                backends=types.SimpleNamespace(mps=types.SimpleNamespace(is_available=lambda: True)))
            namespace = {'sys': types.SimpleNamespace(platform=platform), 'opts': {'t2_device': selection},
                         'T2': {'cfg': {'device': config}}, 'out': lambda _: None}
            exec(code, namespace)
            assert namespace['t2_device']() == expected, (platform, selection, config)
            results.append({'platform': platform, 'selection': selection, 'config_device': config, 'expected': expected, 'passed': True})
finally:
    if saved is None:
        sys.modules.pop('torch', None)
    else:
        sys.modules['torch'] = saved
cuda = json.loads((repo / 'nets/toby2_accurate.json').read_text())
metal = json.loads((repo / 'macos/nets/toby2_accurate.json').read_text())
assert cuda['device'] == 'cuda' and cuda['leela']['backend'] == 'cuda-fp16'
assert metal['device'] == 'mps' and metal['leela']['backend'] == 'metal'
assert cuda['leela']['selfcheck'] == metal['leela']['selfcheck']
for key in ('network', 'head'):
    assert cuda[key]['sha256'] == metal[key]['sha256']
report = {'passed': True, 'separate_cuda_and_metal_configs': True, 'unchanged_selfcheck_and_model_hashes': True,
          'tests': results, 'scope': 'Mocked platform/device probes; not Windows/Linux hardware builds.'}
(repo / 'macos/reports/platform-device-policy.json').write_text(json.dumps(report, indent=2) + '\n')
print('PASS: 12 platform/device cases; CUDA/Metal configs isolated; model hashes and acceptance gates unchanged')
