"""Select portable publication sources, from either a Git checkout or source ZIP."""
import fnmatch
import shutil
import subprocess
from pathlib import Path

EXCLUDED_DIRS = {'.git', '.build', '.validation', 'dist', '__pycache__', '.venv', 'build-venv', 'dependencies'}
EXCLUDED_FILES = {'toby2_b.pt', 'BT3-768x15x24h-swa-2790000.pb.gz', '.DS_Store', '.env'}


def publishable_files(repo):
    repo = Path(repo)
    if (repo / '.git').exists() and shutil.which('git'):
        names = subprocess.check_output(['git', '-C', str(repo), 'ls-files', '-z', '--cached', '--others', '--exclude-standard']).decode().split('\0')
        paths = [repo / name for name in sorted(set(names) - {''})]
    else:
        directories = {'build', 'docs', 'macos', 'nets', 'nn', 'nibbler_scripts', 'toby2net'}
        paths = [p for p in repo.rglob('*') if len(p.relative_to(repo).parts) == 1 or p.relative_to(repo).parts[0] in directories]
    return sorted(p for p in paths if p.is_file()
                  and not any(part in EXCLUDED_DIRS for part in p.relative_to(repo).parts[:-1])
                  and p.name not in EXCLUDED_FILES and not p.name.endswith('.pyc'))
