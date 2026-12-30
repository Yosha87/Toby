"""Verify the ZIP and installer payload without installing anything (AGPL-3.0)."""
import json
import os
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

from build import ARTIFACT, BUNDLE, OUT, REPO, VERSION, sha


def files(root):
    result = {}
    for path in root.rglob('*'):
        if path.name == '.DS_Store':
            continue
        name = str(path.relative_to(root))
        if path.is_symlink():
            result[name] = ('link', os.readlink(path))
        elif path.is_file():
            result[name] = ('file', sha(path), bool(path.stat().st_mode & 0o111))
    return result


def test_runtime(package, label):
    print(f'Testing {label} runtime', flush=True)
    env = dict(os.environ, TOBY_TEST_PACKAGE=str(package), TOBY_TEST_RUN=label)
    subprocess.run([sys.executable, '-B', Path(__file__).with_name('test_runtime.py')], env=env, check=True)


def main():
    archive = OUT / (ARTIFACT + '.zip')
    installer = OUT / (ARTIFACT + '.pkg')
    checksums = {path.name: sha(path) for path in (archive, installer)}
    expected = {name: digest for digest, name in
                (line.split() for line in (OUT / 'SHA256SUMS.txt').read_text().splitlines())}
    assert checksums == expected, checksums
    with zipfile.ZipFile(archive) as z:
        assert z.testzip() is None
    with tempfile.TemporaryDirectory(prefix='toby-packages-') as tmp:
        root = Path(tmp)
        subprocess.run(['/usr/bin/ditto', '-x', '-k', archive, root / 'zip'], check=True)
        subprocess.run(['/usr/sbin/pkgutil', '--expand-full', installer, root / 'pkg'], check=True)
        info = ET.parse(root / 'pkg/PackageInfo').getroot()
        assert info.get('install-location') == '/Applications'
        assert info.get('version') == VERSION.replace('-macos.', '.')
        assert info.get('identifier') == 'org.local.tobychess.macos'
        assert info.find('scripts') is None and not (root / 'pkg/Scripts').exists()
        reference = files(BUNDLE)
        for label, package in [('zip', root / 'zip' / BUNDLE.name),
                               ('pkg', root / 'pkg/Payload' / BUNDLE.name)]:
            actual = files(package)
            changed = [name for name in sorted(reference.keys() | actual.keys())
                       if actual.get(name) != reference.get(name)]
            assert not changed, (label, changed[:20])
            print(f'{label}: {len(actual)} files and links verified', flush=True)
            test_runtime(package, label)
    report = {'version': VERSION, 'passed': True, 'sha256': checksums, 'zip_crc_passed': True,
              'installer_location': '/Applications/Toby Chess', 'installer_scripts': False,
              'files_and_links_verified_per_package': len(reference), 'ignored_metadata': ['.DS_Store'],
              'runtime_reports': ['zip/reports/frozen-accurate.json', 'pkg/reports/frozen-accurate.json']}
    (REPO / '.validation/installer-verification.json').write_text(json.dumps(report, indent=2) + '\n')
    print('PASS: ZIP and PKG payloads and both relocated runtimes')


if __name__ == '__main__':
    main()
