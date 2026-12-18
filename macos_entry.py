import os
import sys
from pathlib import Path

# Assets are relative to the frozen executable, with no installation paths.
root = Path(sys.executable).resolve().parent if getattr(sys, 'frozen', False) else Path(__file__).resolve().parent
os.environ.setdefault('TOBY_STOCKFISH', str(root / 'stockfish' / 'stockfish'))
os.environ.setdefault('TOBY2_WEIGHTS', str(root / 'nets' / 'toby2_b.pt'))
os.environ.setdefault('TOBY2_PRODUCT', 'Standard')
os.environ.setdefault('TOBY2_DEVICE', 'Auto')
os.environ.setdefault('TOBY_LC0', str(root / 'lc0/lc0'))
os.environ.setdefault('TOBY_NET', str(root / 'nets' / 'BT3-768x15x24h-swa-2790000.pb.gz'))
macos_configs = root / 'macos' / 'nets'
if sys.platform == 'darwin' and macos_configs.is_dir():
    os.environ.setdefault('TOBY2_CONFIG_DIR', str(macos_configs))
import toby_uci as toby

if os.environ.get('TOBY_HUMAN') == '1':
    toby.opts['move_choice'] = 'human'
    toby.NAME += ' (Human)'
    original = toby.uci_options
    def options():
        original()
        toby.out('option name Mode type combo default Human var Human var Prediction')
    toby.uci_options = options

if __name__ == '__main__':
    toby.main()
