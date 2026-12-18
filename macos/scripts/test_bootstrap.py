"""Consent/bootstrap regression tests; never install system packages (AGPL-3.0)."""
import importlib.util
import io
import json
import os
import pty
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import dependency_setup as deps


class Terminal(io.StringIO):
    def isatty(self):
        return True


class ConsentTests(unittest.TestCase):
    def test_explicit_yes(self):
        for answer in ('j', ' Ja ', 'y', 'YES'):
            deps.Consent(Terminal(), lambda _: answer).require('package', 'details')

    def test_default_and_rejection_deny(self):
        for answer in ('', 'n', 'nein', 'maybe'):
            with self.assertRaises(SystemExit):
                deps.Consent(Terminal(), lambda _: answer).require('package', 'details')

    def test_noninteractive_does_not_read_approval(self):
        with patch('builtins.input') as reader:
            with self.assertRaises(SystemExit):
                deps.Consent(io.StringIO(), reader).require('package', 'details')
            reader.assert_not_called()

    def test_eof_and_interrupt_abort(self):
        for error in (EOFError, KeyboardInterrupt):
            def stop(_):
                raise error()
            with self.assertRaises(SystemExit):
                deps.Consent(Terminal(), stop).require('package', 'details')

    def test_download_denial_prevents_network_and_files(self):
        with tempfile.TemporaryDirectory() as directory, patch.object(deps.urllib.request, 'urlopen') as network:
            path = Path(directory) / 'new-folder/package.zip'
            with self.assertRaises(SystemExit):
                deps.fetch('https://example.invalid/package.zip', path, deps.Consent(Terminal(), lambda _: 'n'))
            network.assert_not_called()
            self.assertFalse(path.parent.exists())

    def test_download_approval_precedes_network(self):
        order = []
        def approve(_):
            order.append('approved')
            return 'ja'
        def network(*args, **kw):
            order.append('network')
            return io.BytesIO(b'package bytes')
        with tempfile.TemporaryDirectory() as directory, patch.object(deps.urllib.request, 'urlopen', side_effect=network):
            path = Path(directory) / 'package.zip'
            deps.fetch('https://example.invalid/package.zip', path, deps.Consent(Terminal(), approve))
            self.assertEqual(order, ['approved', 'network'])
            self.assertEqual(path.read_bytes(), b'package bytes')

    def test_invalid_uv_hash_never_extracts(self):
        def bad_download(url, path, *args):
            path.parent.mkdir(parents=True)
            path.write_bytes(b'wrong binary')
        with tempfile.TemporaryDirectory() as directory, patch.object(deps.shutil, 'which', return_value=None), \
             patch.object(deps, 'fetch', side_effect=bad_download), patch.object(deps.tarfile, 'open') as extract:
            with self.assertRaises(SystemExit):
                deps.uv_binary(Path(directory), deps.Consent(Terminal(), lambda _: 'ja'))
            extract.assert_not_called()

    def test_old_uv_requires_permission_and_is_not_replaced_on_no(self):
        with tempfile.TemporaryDirectory() as directory:
            work = Path(directory)
            binary = work / 'bootstrap/bin/uv';binary.parent.mkdir(parents=True)
            binary.write_text('#!/bin/sh\nprintf "uv 0.0.1\\n"\n');binary.chmod(0o755)
            original = binary.read_bytes()
            with patch.object(deps.shutil, 'which', return_value=None), patch.object(deps.urllib.request, 'urlopen') as network:
                with self.assertRaises(SystemExit):
                    deps.uv_binary(work, deps.Consent(Terminal(), lambda _: 'n'))
                network.assert_not_called()
                self.assertEqual(binary.read_bytes(), original)


class EnvironmentTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.repo = Path(self.temporary.name) / 'project'
        self.work = self.repo / '.build/macos'
        (self.repo / 'macos').mkdir(parents=True)
        self.python = self.work / 'venv/bin/python'
        self.python.parent.mkdir(parents=True)
        self.python.touch()
        self.installed = {}
        self.state = {'venv': True, 'version': [3, 12], 'packages': self.installed}
        self.lock = self.repo / 'macos/requirements-lock.txt'
        self.lock.write_text('torch==2.7.1\npackaging==26.4\n')
        self.calls = []
        self.patches = [patch.object(deps, 'ensure_apple'), patch.object(deps, 'versions', side_effect=lambda _: self.state),
                        patch.object(deps, 'uv_binary', return_value=self.work / 'uv'),
                        patch.object(deps, 'command', side_effect=self.install), patch.dict(os.environ)]
        for p in self.patches:
            p.start(); self.addCleanup(p.stop)

    def install(self, args, **kw):
        self.calls.append([str(a) for a in args])
        if 'install' in args and 'pip' in args:
            name, version = str(args[-1]).split('==')
            self.installed[name] = version

    def test_complete_environment_needs_no_install_consent(self):
        self.installed.update(packaging='26.4', torch='2.7.1')
        with patch.object(deps.Consent, 'require') as consent:
            deps.environment(self.repo, self.work, self.python, deps.Consent())
            consent.assert_not_called()
        self.assertEqual(self.calls, [])

    def test_reject_first_package_no_install(self):
        with self.assertRaises(SystemExit):
            deps.environment(self.repo, self.work, self.python, deps.Consent(Terminal(), lambda _: 'n'))
        self.assertEqual(self.calls, [])

    def test_one_yes_then_no_installs_only_approved_package(self):
        replies = iter(('ja', 'n'))
        with self.assertRaises(SystemExit):
            deps.environment(self.repo, self.work, self.python, deps.Consent(Terminal(), lambda _: next(replies)))
        self.assertEqual(self.installed, {'packaging': '26.4'})
        self.assertEqual(len(self.calls), 1)

    def test_individual_installs_disable_hidden_dependency_resolution(self):
        asked = []
        def approve(prompt):
            asked.append(prompt);return 'ja'
        deps.environment(self.repo, self.work, self.python, deps.Consent(Terminal(), approve))
        installs = [c for c in self.calls if 'install' in c]
        self.assertEqual(len(installs), 2)
        self.assertEqual(len(asked), 2)
        for args in installs:
            self.assertIn('--no-deps', args)
            self.assertIn('--no-build-isolation', args)
            self.assertIn('--no-config', args)
            self.assertEqual(sum('==' in s for s in args), 1)

    def test_mismatch_needs_permission_before_replacing(self):
        self.installed.update(packaging='26.4', torch='1.0')
        with self.assertRaises(SystemExit):
            deps.environment(self.repo, self.work, self.python, deps.Consent(Terminal(), lambda _: ''))
        self.assertEqual(self.installed['torch'], '1.0')
        self.assertEqual(self.calls, [])

    def test_system_python_not_modified(self):
        self.state['venv'] = False
        with self.assertRaises(SystemExit):
            deps.environment(self.repo, self.work, self.python, deps.Consent(Terminal(), lambda _: 'ja'))
        self.assertEqual(self.calls, [])

    def test_incompatible_python_refused_before_install(self):
        self.state['version'] = [3, 14]
        with self.assertRaises(SystemExit):
            deps.environment(self.repo, self.work, self.python, deps.Consent(Terminal(), lambda _: 'ja'))
        self.assertEqual(self.calls, [])

    def test_backend_install_order(self):
        self.lock.write_text('chess==1.11.2\nwheel==0.45.1\nsetuptools==84.2.1\npackaging==26.4\n')
        missing = deps.missing_requirements(self.python, deps.requirements(self.lock))
        self.assertEqual([r.split('==')[0] for r, _ in missing], ['packaging', 'setuptools', 'wheel', 'chess'])

    def test_python_download_denial_stops_before_command(self):
        self.python.unlink()
        with self.assertRaises(SystemExit):
            deps.environment(self.repo, self.work, None, deps.Consent(Terminal(), lambda _: 'n'))
        self.assertEqual(self.calls, [])

    def test_check_dependencies_does_not_install(self):
        with patch.object(deps, 'apple_issues', return_value=[]), patch.object(deps.Consent, 'require') as consent:
            self.assertFalse(deps.check_dependencies(self.repo, self.work, self.python))
            consent.assert_not_called()
        self.assertEqual(self.calls, [])


class AppleAndSubprojectTests(unittest.TestCase):
    def test_apple_denial_never_opens_installer(self):
        with patch.object(deps, 'apple_issues', return_value=['SDK']), patch.object(deps, 'command') as command:
            with self.assertRaises(SystemExit):
                deps.ensure_apple(deps.Consent(Terminal(), lambda _: 'n'))
            command.assert_not_called()

    def test_apple_install_rechecked_after_confirmation(self):
        with patch.object(deps, 'apple_issues', side_effect=[['SDK'], []]), patch.object(deps, 'command') as command, patch('builtins.input', return_value=''):
            deps.ensure_apple(deps.Consent(Terminal(), lambda _: 'ja'))
            self.assertEqual(command.call_args.args[0], ['/usr/bin/xcode-select', '--install'])

    def test_abseil_cache_hash_and_denied_download(self):
        import hashlib
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory)
            (source / 'subprojects').mkdir()
            (source / 'subprojects/abseil-cpp.wrap').write_text('[wrap-file]\ndirectory=abseil\nsource_url=https://example.invalid/abseil.tgz\nsource_fallback_url=https://fallback.example.invalid/abseil.tgz\nsource_filename=abseil.tgz\nsource_hash=' + hashlib.sha256(b'abc').hexdigest() + '\n')
            with patch.object(deps.urllib.request, 'urlopen') as network:
                with self.assertRaises(SystemExit):
                    deps.prefetch_lc0(source, deps.Consent(Terminal(), lambda _: 'n'))
                network.assert_not_called()
            cache = source / 'subprojects/packagecache/abseil.tgz'
            cache.parent.mkdir();cache.write_bytes(b'abc')
            with patch.object(deps.Consent, 'require') as consent:
                deps.prefetch_lc0(source, deps.Consent())
                consent.assert_not_called()
            cache.write_bytes(b'bad')
            with self.assertRaises(SystemExit):
                deps.prefetch_lc0(source, deps.Consent(Terminal(), lambda _: 'ja'))

    def test_subproject_fallback_has_a_separate_approval(self):
        import hashlib
        asked = []
        def approve(_):
            asked.append(True);return 'ja'
        responses = [deps.urllib.error.URLError('source unavailable'), io.BytesIO(b'abc')]
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory);(source / 'subprojects').mkdir()
            (source / 'subprojects/abseil-cpp.wrap').write_text('[wrap-file]\ndirectory=abseil\nsource_url=https://example.invalid/source.tgz\nsource_fallback_url=https://fallback.example.invalid/source.tgz\nsource_filename=source.tgz\nsource_hash=' + hashlib.sha256(b'abc').hexdigest() + '\n')
            with patch.object(deps.urllib.request, 'urlopen', side_effect=responses):
                deps.prefetch_lc0(source, deps.Consent(Terminal(), approve))
            self.assertEqual(len(asked), 2)


@unittest.skipUnless(sys.platform == 'darwin', 'macOS shell/Apple tool checks')
class ShellTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.repo = Path(self.temp.name) / 'Checkout Ä with spaces'
        (self.repo / 'macos').mkdir(parents=True)
        self.wrapper = self.repo / 'macos/build.sh'
        original = Path(__file__).resolve().parents[1] / 'build.sh'
        self.wrapper.write_bytes(original.read_bytes())
        self.env = dict(os.environ, PATH='/usr/bin:/bin')

    def invoke(self, *args):
        return subprocess.run(['/bin/bash', str(self.wrapper), *args], env=self.env, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=30)

    def test_help_requires_no_dependency_or_download(self):
        result = self.invoke('--help')
        self.assertEqual(result.returncode, 0)
        self.assertFalse((self.repo / '.build').exists())

    def test_native_apple_tool_paths_match_installed_toolchain(self):
        sdk = subprocess.run(['/usr/bin/xcrun', '--show-sdk-path'], capture_output=True)
        if sdk.returncode or not Path('/usr/sbin/pkgutil').is_file():
            self.skipTest('Host has no complete Apple toolchain')
        self.assertEqual(deps.apple_issues(), [])

    def test_readonly_check_never_installs(self):
        result = self.invoke('--check-dependencies')
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('Fehlend', result.stderr)
        self.assertFalse((self.repo / '.build').exists())

    def test_noninteractive_never_installs_uv(self):
        result = self.invoke()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('interaktive Zustimmung', result.stderr)
        self.assertFalse((self.repo / '.build').exists())

    def test_interactive_no_never_downloads(self):
        master, slave = pty.openpty()
        try:
            process = subprocess.Popen(['/bin/bash', str(self.wrapper)], stdin=slave, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=self.env, text=True)
            os.close(slave);slave = None
            os.write(master, b'n\n')
            output, _ = process.communicate(timeout=30)
            self.assertNotEqual(process.returncode, 0)
            self.assertIn('nicht genehmigt', output)
            self.assertFalse((self.repo / '.build').exists())
        finally:
            os.close(master)
            if slave is not None:os.close(slave)

    def test_existing_runner_forwards_arguments_with_spaces(self):
        import shlex
        runner = self.repo / '.build/macos/python/cpython-3.12.15-macos-aarch64-none/bin/python3.12'
        runner.parent.mkdir(parents=True)
        capture = self.repo / 'arguments.txt'
        runner.write_text('#!/bin/bash\nprintf "%s\\n" "$@" >> ' + shlex.quote(str(capture)) + '\n')
        runner.chmod(0o755)
        result = self.invoke('--package-only', '--assets-from', 'input folder with spaces')
        self.assertEqual(result.returncode, 0, result.stderr)
        args = capture.read_text().splitlines()
        self.assertIn(str(self.repo / 'macos/scripts/build.py'), args)
        self.assertIn('input folder with spaces', args)
        self.assertFalse((self.repo / '.build/macos/bootstrap').exists())


class BuildIntegrationTests(unittest.TestCase):
    def test_meson_cannot_download_unapproved_subprojects(self):
        spec = importlib.util.spec_from_file_location('bootstrap_build_test', Path(__file__).with_name('build.py'))
        build = importlib.util.module_from_spec(spec);spec.loader.exec_module(build)
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / 'lc0-source';source.mkdir()
            build.WORK = Path(directory) / 'build-work'
            from types import SimpleNamespace
            args = SimpleNamespace(lc0=None, lc0_source=source)
            with patch.object(build.dependencies, 'prefetch_lc0') as prefetch, patch.object(build, 'run') as command:
                build.lc0(args)
                prefetch.assert_called_once()
                setup = command.call_args_list[0].args[0]
                self.assertIn('--wrap-mode=nodownload', setup)


if __name__ == '__main__':
    started = time.monotonic()
    suite = unittest.defaultTestLoader.loadTestsFromModule(sys.modules[__name__])
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    report = {'passed': result.wasSuccessful(), 'tests_run': result.testsRun, 'failures': len(result.failures),
              'errors': len(result.errors), 'skipped': len(result.skipped), 'seconds': time.monotonic() - started,
              'scope': 'Consent/command-order regression tests with mocked installers/network; shell negative cases use an isolated checkout. No system packages installed.'}
    repo = Path(__file__).resolve().parents[2]
    if (repo / 'macos/reports').is_dir():
        (repo / 'macos/reports/bootstrap-consent.json').write_text(json.dumps(report, indent=2) + '\n')
    sys.exit(0 if result.wasSuccessful() else 1)
