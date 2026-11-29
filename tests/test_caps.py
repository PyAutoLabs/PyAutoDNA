"""Stale dependency caps (PyAutoDNA#9). The network is stubbed through the ``fetch`` hook."""
import json
import tempfile
import unittest
from datetime import date
from pathlib import Path

from dna.caps import (SCHEMA, STATES, ROW_REQUIRED, applies, complete, evaluate, exempt, exemptions,
                      repositories, scan, specifiers, validate)

ROOT = Path(__file__).resolve().parents[1]
TODAY = date(2026, 11, 29)


def release(*versions, python='>=3.9'):
    return {'releases': {v: [{'requires_python': python, 'yanked': False}] for v in versions}}


PYPI = {
    'finufft': release('2.4.1', '2.5.1'),
    'scipy': release('1.17.1', '1.18.1'),
    'corner': release('2.2.2', '2.3.0'),
    'astunparse': release('1.6.3'),
    'dynesty': release('2.1.5', '3.2.0'),
    'nufftax': release('0.6.1', '0.7.0rc1'),
    'jax': release('0.12.1', '0.13.0'),
    'newpkg': release('1.0', '2.0'),
    'weird': release('1.0'),
}


def fetch(package):
    if package == 'broken':
        raise OSError('PyPI unreachable')
    return PYPI[package]


PYPROJECT = '''
[project]
name = "autoexample"
dependencies = [
    'finufft>=2.4.0; platform_machine == "AMD64"',
    'finufft>=2.4.0,<2.5; sys_platform == "darwin" and platform_machine == "x86_64"',
    "scipy<=1.17.1",
    "corner==2.2.2",
    "astunparse==1.6.3",
    "dynesty==2.1.5",
    "matplotlib>=3.7",
    "Broken<2",
    'oldpkg<2; python_version < "3.10"',
    'newpkg<2; python_version >= "3.12" and sys_platform == "darwin"',
    "weird===foobar",
]
[project.optional-dependencies]
optional = ["nufftax>=0.6.1,<0.7.0", "autoexample[jax]"]
dev = [
    "nufftax>=0.6.1,<0.7.0",
    'finufft>=2.4.0,<2.5; sys_platform == "darwin" and platform_machine == "x86_64"',
    "SciPy<=1.17.1",
]
'''


class Caps(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.tmp = Path(self.temp.name)
        self.checkouts = self.tmp / 'checkouts'
        self.dna = self.tmp / 'dna'
        (self.dna / 'decisions').mkdir(parents=True)
        (self.dna / 'support.yaml').write_text("python:\n  - {version: '3.13'}\n  - {version: '3.12'}\n")
        (self.dna / 'exemptions.yaml').write_text(
            "schema_version: 1\nexemptions:\n"
            "  - {package: dynesty, repo: '*', reason: Sampler doctrine, review_date: '2027-05-29'}\n"
            "  - {package: finufft, repo: PyAutoArray, reason: Intel macOS wheel, review_date: '2027-02-28',\n"
            "     specifier: '>=2.4.0,<2.5', marker: 'sys_platform == \"darwin\" and platform_machine == \"x86_64\"'}\n"
            "  - {package: corner, repo: PyAutoArray, reason: Lapsed, review_date: '2026-01-01'}\n")
        (self.dna / 'decisions' / 'jax.md').write_text(
            "---\npolicy: jax-cpu\ntitle: JAX CPU policy\nstatus: Recommended\ndeclared_in: PyAutoNerves\n"
            "packages: [jax]\nrecommended: {jax: '>=0.12,<0.13'}\nreview_date: 2026-12-10\n---\n# JAX\n")
        for name in ('PyAutoArray', 'PyAutoNerves'):
            (self.checkouts / name).mkdir(parents=True)
        (self.checkouts / 'PyAutoArray' / 'pyproject.toml').write_text(PYPROJECT)
        (self.checkouts / 'PyAutoNerves' / 'pyproject.toml').write_text(
            '[project]\nname = "autonerves"\ndependencies = ["jax>=0.12.0,<0.13"]\n')
        self.body_map = self.tmp / 'repos.yaml'
        self.body_map.write_text(
            "repos:\n"
            "  PyAutoNerves: {github: PyAutoLabs/PyAutoNerves, category: organ}\n"
            "  PyAutoConf: {github: PyAutoLabs/PyAutoNerves, category: library}\n"
            "  PyAutoArray: {github: PyAutoLabs/PyAutoArray, category: library}\n"
            "  PyAutoFit: {github: PyAutoLabs/PyAutoFit, category: library}\n"
            "  PyAutoPrivate: {github: PyAutoLabs/PyAutoPrivate, category: organ}\n"
            "  Fork: {github: SomeoneElse/PyAutoReduce, category: library}\n"
            "  autolens_workspace: {github: PyAutoLabs/autolens_workspace, category: workspace}\n")

    def tearDown(self):
        self.temp.cleanup()

    def scan(self):
        return scan(self.checkouts, self.dna, self.body_map, fetch=fetch, today=TODAY)

    def row(self, doc, package, repo='PyAutoArray'):
        found = [r for r in doc['rows'] if r['package'] == package and r['repo'] == repo]
        self.assertEqual(len(found), 1, package)
        return found[0]

    def test_specifiers_merge_duplicates_and_keep_markers(self):
        rows = specifiers(self.checkouts / 'PyAutoArray' / 'pyproject.toml')
        by = {r['package']: r for r in rows}
        self.assertNotIn('matplotlib', by)  # no upper bound
        self.assertNotIn('autoexample', by)  # self extra, no specifier
        self.assertEqual([r['package'] for r in rows].count('finufft'), 1)
        self.assertEqual(by['finufft']['specifier'], '<2.5,>=2.4.0')
        self.assertEqual(by['finufft']['markers'], ['sys_platform == "darwin" and platform_machine == "x86_64"'])
        self.assertEqual([r['package'] for r in rows].count('nufftax'), 1)
        self.assertEqual(by['nufftax']['markers'], [])
        self.assertEqual([r['package'] for r in rows].count('scipy'), 1)  # SciPy normalised and merged
        self.assertTrue(by['corner']['pin'])
        self.assertFalse(by['scipy']['pin'])

    def test_evaluate_stale_current_and_pins(self):
        self.assertEqual(evaluate('<=1.17.1', '1.18.1'), 'stale')
        self.assertEqual(evaluate('<=1.17.1', '1.17.1'), 'current')
        self.assertEqual(evaluate('==2.2.2', '2.3.0'), 'stale')
        self.assertEqual(evaluate('==1.6.3', '1.6.3'), 'current')
        self.assertEqual(evaluate('~=1.4', '2.0'), 'stale')
        self.assertEqual(evaluate('<2.1.0,>=2.0.32', '2.1.9'), 'stale')
        self.assertEqual(evaluate('<0.13,>=0.12.0', '0.11.2'), 'current')  # below the floor is not a stale cap
        self.assertEqual(evaluate('==2.2.2', '2.2.1'), 'current')
        self.assertEqual(evaluate('==1.2.*', '1.3.0'), 'stale')
        self.assertEqual(evaluate('==1.2.*', '1.2.5'), 'current')
        self.assertEqual(evaluate('===1.0', '1.1'), 'stale')
        self.assertEqual(evaluate('===1.0', '1.0'), 'current')
        self.assertEqual(evaluate('<2.0', '2.0'), 'stale')
        self.assertEqual(evaluate('<2.0', '1.9'), 'current')
        with self.assertRaises(ValueError):
            evaluate('===foobar', '1.0')

    def test_python_markers_judged_at_the_floor(self):
        from packaging.markers import Marker
        self.assertFalse(applies(Marker('python_version < "3.10"'), '3.12'))
        self.assertFalse(applies(Marker('python_full_version < "3.12.0" and sys_platform == "linux"'), '3.12'))
        self.assertTrue(applies(Marker('python_version < "3.10" or sys_platform == "darwin"'), '3.12'))
        self.assertTrue(applies(Marker('python_version >= "3.12" and sys_platform == "darwin"'), '3.12'))
        self.assertTrue(applies(Marker('(python_version < "3.10" and extra == "x") or python_version == "3.12"'), '3.12'))
        self.assertFalse(applies(Marker('(python_version < "3.10" and extra == "x") or python_version == "3.13"'), '3.12'))
        doc = self.scan()
        self.assertFalse([r for r in doc['rows'] if r['package'] == 'oldpkg'])  # never a false stale
        self.assertEqual(self.row(doc, 'newpkg')['state'], 'stale')

    def test_invalid_arbitrary_equality_is_an_error_row(self):
        doc = self.scan()
        weird = self.row(doc, 'weird')
        self.assertEqual(weird['state'], 'error')
        self.assertIn('foobar', weird['error'])
        self.assertEqual(self.row(doc, 'scipy')['state'], 'stale')  # the scan carried on

    def test_scan_states_and_exemptions(self):
        doc = self.scan()
        self.assertEqual(self.row(doc, 'scipy')['state'], 'stale')
        self.assertEqual(self.row(doc, 'scipy')['compatible_stable'], '1.18.1')
        self.assertEqual(self.row(doc, 'astunparse')['state'], 'current')
        self.assertEqual(self.row(doc, 'nufftax')['state'], 'current')  # pre-release 0.7.0rc1 ignored
        self.assertEqual(self.row(doc, 'nufftax')['latest'], '0.7.0rc1')
        dynesty = self.row(doc, 'dynesty')
        self.assertEqual(dynesty['state'], 'exempt')
        self.assertIn('Sampler doctrine', dynesty['reason'])
        self.assertEqual(self.row(doc, 'finufft')['state'], 'exempt')
        corner = self.row(doc, 'corner')  # lapsed exemption: stale again, with the reason
        self.assertEqual(corner['state'], 'stale')
        self.assertIn('overdue', corner['reason'])
        jax = self.row(doc, 'jax', 'PyAutoNerves')
        self.assertEqual(jax['state'], 'exempt')  # decision front matter counts as an exemption
        self.assertIn('decisions/jax.md', jax['reason'])
        self.assertEqual(doc['python'], '3.12')
        self.assertEqual(doc['counts']['stale'], sum(r['state'] == 'stale' for r in doc['rows']))

    def test_exemptions_cover_only_their_cap(self):
        nerves = self.checkouts / 'PyAutoNerves' / 'pyproject.toml'
        nerves.write_text('[project]\nname = "autonerves"\ndependencies = ["jax>=0.12.0,<0.12.1"]\n')
        self.assertEqual(self.row(self.scan(), 'jax', 'PyAutoNerves')['state'], 'stale')  # not the recommended range
        nerves.write_text('[project]\nname = "autonerves"\ndependencies = ["jax>=0.12,<0.13.0"]\n')
        self.assertEqual(self.row(self.scan(), 'jax', 'PyAutoNerves')['state'], 'exempt')  # same range, other spelling
        page = self.dna / 'decisions' / 'jax.md'
        page.write_text(page.read_text().replace('status: Recommended', 'status: Superseded by a later page'))
        self.assertEqual(self.row(self.scan(), 'jax', 'PyAutoNerves')['state'], 'stale')  # inactive decision
        array = self.checkouts / 'PyAutoArray' / 'pyproject.toml'
        array.write_text('[project]\nname = "a"\ndependencies = [\'finufft>=2.4.0,<2.5; sys_platform == "linux"\']\n')
        self.assertEqual(self.row(self.scan(), 'finufft')['state'], 'stale')  # not the Intel macOS line
        entries = exemptions(self.dna)
        mac = ['sys_platform == "darwin" and platform_machine == "x86_64"']
        self.assertIsNotNone(exempt('finufft', 'PyAutoArray', entries, TODAY, '>=2.4.0,<2.5', mac)[0])
        self.assertEqual(exempt('finufft', 'PyAutoArray', entries, TODAY, '>=2.4.0,<2.5', []), (None, None))
        self.assertEqual(exempt('finufft', 'PyAutoArray', entries, TODAY, '>=2.4.0,<2.6', mac), (None, None))
        self.assertEqual(exempt('finufft', 'PyAutoArray', entries, TODAY, '>=2.4.0,<2.5',
                                mac + ['sys_platform == "linux"']), (None, None))

    def test_exemption_scope(self):
        entries = exemptions(self.dna)
        self.assertEqual(exempt('Dynesty', 'PyAutoFit', entries, TODAY)[0][:16], 'Sampler doctrine')
        self.assertEqual(exempt('finufft', 'PyAutoFit', entries, TODAY), (None, None))  # repo-scoped
        self.assertEqual(exempt('jax', 'PyAutoArray', entries, TODAY, '>=0.12,<0.13'), (None, None))  # declared_in scope
        seeded = {(e['package'], e['repo']) for e in exemptions(ROOT)}
        for package in ('dynesty', 'nautilus-sampler', 'zeus-mcmc', 'ultranest', 'emcee', 'getdist'):
            self.assertIn((package, '*'), seeded)
        self.assertLessEqual({('finufft', 'PyAutoArray'), ('nufftax', 'PyAutoArray'), ('jax', 'PyAutoNerves')}, seeded)

    def test_pypi_error_is_an_error_row_never_current(self):
        calls = []

        def flaky(package):
            calls.append(package)
            return fetch(package)
        doc = scan(self.checkouts, self.dna, self.body_map, fetch=flaky, today=TODAY)
        broken = self.row(doc, 'broken')
        self.assertEqual(broken['state'], 'error')
        self.assertIn('PyPI unreachable', broken['error'])
        self.assertIsNone(broken['compatible_stable'])
        self.assertEqual(calls.count('broken'), 2)  # one retry
        self.assertEqual(calls.count('scipy'), 1)  # merged, one lookup per package

    def test_repository_dedupe_and_firewall(self):
        repos, withheld = repositories(self.body_map)
        self.assertEqual([r['name'] for r in repos], ['PyAutoNerves', 'PyAutoArray', 'PyAutoFit'])
        self.assertEqual(withheld, 2)  # PyAutoPrivate (not allowlisted) and a fork outside PyAutoLabs
        doc = self.scan()
        self.assertEqual(doc['withheld'], 2)
        self.assertNotIn('PyAutoPrivate', json.dumps(doc))  # hidden names stay hidden, as on the board
        self.assertNotIn('SomeoneElse', json.dumps(doc))
        self.assertEqual(sorted(doc['sources']), ['PyAutoArray', 'PyAutoNerves'])
        self.assertIn({'repo': 'PyAutoFit', 'reason': 'no checkout'}, doc['not_scanned'])
        self.assertNotIn('autolens_workspace', json.dumps(doc))  # workspaces are out of scope

    def test_same_commit_checkouts_scan_once(self):
        import os
        import subprocess
        env = dict(os.environ, GIT_AUTHOR_DATE='2026-01-01T00:00:00Z', GIT_COMMITTER_DATE='2026-01-01T00:00:00Z',
                   GIT_AUTHOR_NAME='t', GIT_AUTHOR_EMAIL='t@t', GIT_COMMITTER_NAME='t', GIT_COMMITTER_EMAIL='t@t')
        for name in ('PyAutoNerves', 'PyAutoArray'):  # e.g. a PyAutoConf clone redirected to PyAutoNerves
            path = self.checkouts / name
            (path / 'pyproject.toml').write_text(PYPROJECT)
            for args in (['init', '-q'], ['add', '.'], ['commit', '-qm', 'same']):
                subprocess.run(['git', *args], cwd=path, check=True, env=env)
        doc = self.scan()
        self.assertEqual(list(doc['sources']), ['PyAutoNerves'])
        self.assertIn({'repo': 'PyAutoArray', 'reason': 'same commit as PyAutoNerves'}, doc['not_scanned'])

    def test_schema(self):
        doc = self.scan()
        validate(json.loads(json.dumps(doc)))
        schema = json.loads((ROOT / 'schemas' / 'caps.schema.json').read_text())
        self.assertEqual(schema['properties']['schema']['const'], SCHEMA)
        self.assertEqual(set(schema['required']), {'schema', 'date', 'python', 'sources', 'not_scanned', 'rows'})
        rows = schema['properties']['rows']['items']
        self.assertEqual(set(rows['required']), ROW_REQUIRED)
        self.assertEqual(tuple(rows['properties']['state']['enum']), STATES)
        for row in doc['rows']:
            self.assertLessEqual(set(row), set(rows['properties']))
        for bad in (dict(doc, schema='dna_caps/0'),
                    dict(doc, rows=[dict(doc['rows'][0], state='fine')]),
                    dict(doc, rows=[dict(self.row(doc, 'broken'), error='')]),
                    dict(doc, rows=[{k: v for k, v in self.row(doc, 'dynesty').items() if k != 'reason'}]),
                    dict(doc, counts=dict(doc['counts'], stale=doc['counts']['stale'] + 1))):
            with self.assertRaises(ValueError):
                validate(bad)

    def run_cli(self, out):
        from unittest import mock
        from dna.cli import main
        with mock.patch('dna.upstream.urlopen', side_effect=OSError('offline')), \
                mock.patch('dna.caps.time.sleep'), mock.patch('builtins.print'), \
                mock.patch('sys.stderr'):
            try:
                return main(['--root', str(self.dna), 'caps', '--checkout-root', str(self.checkouts),
                             '--body-map', str(self.body_map), '--out', str(out)])
            except SystemExit as exit:
                return exit.code

    def test_partial_run_writes_nothing(self):
        out = self.tmp / 'site' / 'caps.json'
        self.assertEqual(self.run_cli(out), 2)  # PyAutoFit has no checkout (a failed clone)
        self.assertFalse(out.exists())
        with self.assertRaisesRegex(ValueError, 'no checkout for PyAutoFit'):
            complete(self.scan())
        empty = dict(self.scan(), sources={}, not_scanned=[], rows=[], counts={s: 0 for s in STATES})
        with self.assertRaisesRegex(ValueError, 'no pyproject'):
            complete(empty)

    def test_cli_and_board_count(self):
        from dna.board import render_caps
        (self.checkouts / 'PyAutoFit').mkdir()
        (self.checkouts / 'PyAutoFit' / 'pyproject.toml').write_text('[project]\nname = "f"\ndependencies = ["scipy<=1.17.1"]\n')
        out = self.tmp / 'site' / 'caps.json'
        self.assertEqual(self.run_cli(out), 0)
        doc = json.loads(out.read_text())
        self.assertTrue(doc['rows'])
        self.assertTrue(all(r['state'] == 'error' for r in doc['rows']))  # offline: never "not stale"
        html = render_caps(out)
        self.assertIn('Stale caps', html)
        self.assertIn(f"0 stale, 0 exempt, {len(doc['rows'])} could not be checked", html)
        self.assertIn('3 pyprojects checked for Python 3.12; 2 withheld (', html)  # nothing else missing
        self.assertIn('No caps check recorded', render_caps(self.tmp / 'missing.json'))

    def test_board_splits_missing_pyprojects_from_withheld(self):
        from dna.board import render_caps
        doc = self.scan()
        doc = dict(doc, not_scanned=[{'repo': 'PyAutoBrain', 'reason': 'no pyproject.toml'},
                                     {'repo': 'PyAutoMind', 'reason': 'no pyproject.toml'},
                                     {'repo': 'PyAutoConf', 'reason': 'same commit as PyAutoNerves'}])
        path = self.tmp / 'caps.json'
        path.write_text(json.dumps(doc))
        html = render_caps(path)
        self.assertIn('2 pyprojects checked for Python 3.12; 2 repositories have no pyproject; '
                      '1 repository not scanned (same commit); 2 withheld (', html)
        self.assertNotIn('repositories not scanned', html)

    def test_marker_fallback_keeps_the_line(self):
        from unittest import mock
        from packaging.markers import Marker
        marker = Marker('python_version < "3.10"')
        with mock.patch.object(marker, '_markers', [object()]):  # a shape this code does not know
            self.assertTrue(applies(marker, '3.12'))
        with mock.patch.object(marker, '_markers', None):
            self.assertTrue(applies(marker, '3.12'))
        self.assertFalse(applies(marker, '3.12'))

if __name__ == '__main__':
    unittest.main()
