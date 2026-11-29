"""Stale dependency caps: upper-bounded or pinned specifiers checked against PyPI (PyAutoDNA#9).

``caps`` reads the ``pyproject.toml`` of each PyAuto library and organ checkout under one
``--checkout-root`` and evaluates every upper-bounded (``<``, ``<=``, ``~=``) or pinned
(``==``, ``===``) specifier against the newest stable PyPI release for the shared Python floor.
A cap is stale when that release falls outside the specifier because of an upper bound or pin.
A recorded reason in ``exemptions.yaml`` or a decision page's front matter makes a stale cap
``exempt``. A PyPI failure is an ``error`` row, never "not stale". The output is ``caps.json``
(schema ``dna_caps/1``, documented in ``schemas/caps.schema.json``).

Scope is library and organ pyprojects only. The repo list comes from the PyAutoMind body map
(``repos.yaml``) when given, else from DNA's own public allowlist; either way only repositories
in ``dna.inventory.PUBLIC_REPOSITORIES`` are scanned (the public-feed firewall).
"""
import subprocess
import time
import tomllib
from datetime import date
from pathlib import Path

import yaml
from packaging.markers import Marker
from packaging.requirements import Requirement
from packaging.specifiers import SpecifierSet
from packaging.utils import canonicalize_name
from packaging.version import InvalidVersion, Version

from .inventory import PUBLIC_REPOSITORIES
from .schema import now

SCHEMA = 'dna_caps/1'
STATES = ('stale', 'current', 'exempt', 'error')
CATEGORIES = ('library', 'organ')
FILE = 'pyproject.toml'
UPPER = {'<', '<=', '~=', '==', '==='}
ORG = 'PyAutoLabs'


def _canon_slug(github):
    return (github or '').strip().removesuffix('.git').rstrip('/').split('github.com/')[-1].lower()


def repositories(body_map=None, allow=PUBLIC_REPOSITORIES):
    """``(repos, withheld)``: library and organ repos, deduped by resolved name and URL.

    ``repos`` is ``[{'name', 'github'}]``. ``withheld`` counts body-map entries outside the public
    allowlist (owner PyAutoLabs and a name in ``allow``); like the board, the feed never names
    them. Without a body map the allowlist itself is the list.
    """
    if body_map is None:
        entries = [(name, f'{ORG}/{name}') for name in sorted(allow)]
    else:
        data = yaml.safe_load(Path(body_map).read_text()) or {}
        entries = [(name, spec.get('github') or f'{ORG}/{name}')
                   for name, spec in (data.get('repos') or {}).items()
                   if isinstance(spec, dict) and spec.get('category') in CATEGORIES]
    repos, withheld, seen = [], 0, set()
    for name, github in entries:
        resolved = github.rstrip('/').split('/')[-1].removesuffix('.git')
        keys = {_canon_slug(github), resolved.lower(), name.lower()}
        if keys & seen:
            continue
        seen |= keys
        owner = _canon_slug(github).split('/')[0]
        if resolved not in allow or owner != ORG.lower():
            withheld += 1
            continue
        repos.append({'name': resolved, 'github': github})
    return repos, withheld


def applies(marker, python):
    """False only when the marker's ``python_version`` / ``python_full_version`` terms rule out
    ``python``; every other variable is unknown here, so the line is kept.

    This walks packaging's private marker tree (``Marker._markers``: tuples of ``Variable`` /
    ``Op`` / ``Value`` nodes joined by ``'and'`` / ``'or'``, with ``serialize()``), stable from
    packaging 22 to 26 while pyproject allows ``packaging>=23``. Any other shape falls back to
    "applies": the line is kept and judged, never silently dropped.
    """
    from packaging.markers import Marker, default_environment
    parts = python.split('.')
    env = dict(default_environment(), python_version='.'.join(parts[:2]),
               python_full_version='.'.join((parts + ['0', '0'])[:3]))

    def atom(item):
        names = {getattr(x, 'value', None) for x in item if type(x).__name__ == 'Variable'}
        if not names or not names <= {'python_version', 'python_full_version'}:
            return None
        return Marker(' '.join(x.serialize() for x in item)).evaluate(env)

    def tree(items):
        groups, group = [], []
        for item in items:
            if item == 'or':
                groups.append(group); group = []
            elif item != 'and':
                group.append(tree(item) if isinstance(item, list) else atom(item))
        groups.append(group)
        values = [False if False in g else True if all(v is True for v in g) else None for g in groups]
        return True if True in values else False if all(v is False for v in values) else None
    try:
        return tree(marker._markers) is not False
    except Exception:  # an unexpected internal shape in a future packaging release
        return True


def specifiers(pyproject, python=None):
    """Capped requirements in one pyproject, merged per package and specifier.

    Covers ``project.dependencies`` and every optional-dependency group. Duplicate lines with
    the same specifier merge into one row; their markers are kept (an empty list means the
    cap applies unconditionally). Names are PEP 503 normalised. Uncapped lines are skipped, and so
    are lines whose Python markers rule out ``python`` when it is given.
    """
    project = tomllib.loads(Path(pyproject).read_text()).get('project', {})
    lines = list(project.get('dependencies', []))
    for group in (project.get('optional-dependencies') or {}).values():
        lines.extend(group)
    merged = {}
    for text in lines:
        req = Requirement(text)
        if req.url or not any(s.operator in UPPER for s in req.specifier):
            continue
        if python and req.marker and not applies(req.marker, python):
            continue
        spec = str(SpecifierSet(str(req.specifier)))
        key = (canonicalize_name(req.name), spec)
        row = merged.setdefault(key, {'package': key[0], 'specifier': spec,
                                      'pin': any(s.operator in ('==', '===') for s in req.specifier),
                                      'markers': set(), 'unconditional': False})
        if req.marker:
            row['markers'].add(str(req.marker))
        else:
            row['unconditional'] = True
    rows = []
    for row in merged.values():
        markers = [] if row.pop('unconditional') else sorted(row['markers'])
        rows.append(dict(row, markers=markers))
    return sorted(rows, key=lambda r: (r['package'], r['specifier']))


def evaluate(specifier, compatible_stable):
    """``'stale'`` when the newest stable release is excluded by an upper bound or pin.

    A release excluded only by a lower bound or ``!=`` is not a stale cap (``'current'``).
    """
    version = Version(compatible_stable)
    spec = SpecifierSet(specifier)
    if version in spec:
        return 'current'
    upper = lower = False
    for clause in spec:
        if version in clause:
            continue
        try:
            bound = Version(clause.version.removesuffix('.*'))
        except InvalidVersion:
            raise ValueError(f'cannot compare {compatible_stable} with {clause}') from None
        if clause.operator in ('<', '<='):
            upper = True
        elif clause.operator in ('==', '===', '~='):
            if version > bound:
                upper = True
            else:
                lower = True
        elif clause.operator in ('>', '>='):
            lower = True
    return 'stale' if upper and not lower else 'current'


def _review(value):
    return value.isoformat()[:10] if isinstance(value, date) else str(value)


#: Decision statuses (first word) under which a page's recommended range is a deliberate cap.
#: Today's only policy page reads "Recommended 2026-11-11 (human-approved) ...".
ACTIVE_STATUSES = {'recommended', 'accepted', 'active', 'adopted', 'declared'}


def active(status):
    words = str(status).split()
    return bool(words) and words[0].strip('.:,;').lower() in ACTIVE_STATUSES


def exemptions(root):
    """Recorded reasons for deliberate caps: ``exemptions.yaml`` plus decision front matter."""
    out = []
    path = Path(root) / 'exemptions.yaml'
    if path.exists():
        data = yaml.safe_load(path.read_text()) or {}
        if data.get('schema_version') != 1:
            raise ValueError('exemptions.yaml: unsupported schema_version')
        for i, entry in enumerate(data.get('exemptions') or []):
            missing = {'package', 'repo', 'reason', 'review_date'} - set(entry or {})
            if missing:
                raise ValueError(f'exemptions.yaml entry {i}: missing {sorted(missing)}')
            unknown = set(entry) - {'package', 'repo', 'reason', 'review_date', 'specifier', 'marker'}
            if unknown:
                raise ValueError(f'exemptions.yaml entry {i}: unknown {sorted(unknown)}')
            review = _review(entry['review_date'])
            date.fromisoformat(review)
            out.append({'package': canonicalize_name(entry['package']), 'repo': str(entry['repo']),
                        'reason': str(entry['reason']).strip(), 'review_date': review, 'source': 'exemptions.yaml',
                        'specifier': str(SpecifierSet(str(entry['specifier']))) if entry.get('specifier') else None,
                        'marker': str(Marker(str(entry['marker']))) if entry.get('marker') else None})
    decisions = Path(root) / 'decisions'
    if decisions.is_dir():
        from .policy_docs import load_decisions
        for doc in load_decisions(decisions):
            policy = doc['policy']
            if not policy or not active(policy['status']):
                continue
            for package in policy['packages']:
                out.append({'package': canonicalize_name(package), 'repo': policy['declared_in'],
                            'reason': f"decision {doc['name']}: {policy['title']}",
                            'review_date': policy['review_date'], 'source': f"decisions/{doc['path'].name}",
                            'specifier': str(SpecifierSet(str(policy['recommended'][package]))), 'marker': None})
    return out


def _covers(entry, specifier, markers):
    if entry.get('specifier') and SpecifierSet(entry['specifier']) != SpecifierSet(specifier or ''):
        return False
    if entry.get('marker') and (not markers or {str(Marker(m)) for m in markers} != {entry['marker']}):
        return False
    return True


def exempt(package, repo, entries, today, specifier=None, markers=()):
    """``(reason, overdue)``: a current exemption's reason, else an overdue one's (or None).

    An entry with a ``specifier`` covers only that exact specifier set; one with a ``marker``
    covers only a row whose lines all carry that marker. Decision pages always give a specifier.
    """
    package = canonicalize_name(package)
    matches = [e for e in entries if e['package'] == package and e['repo'] in ('*', repo)
               and _covers(e, specifier, markers)]
    current = [e for e in matches if date.fromisoformat(e['review_date']) >= today]
    if current:
        e = current[0]
        return f"{e['reason']} (review by {e['review_date']}; {e['source']})", None
    if matches:
        e = matches[0]
        return None, f"exemption review overdue since {e['review_date']}: {e['reason']} ({e['source']})"
    return None, None


def check(package, python, fetch=None, attempts=2, pause=1.0):
    """``(availability, error)``: one PyPI lookup, retried once. No fallback to an older copy."""
    from .upstream import available
    error = None
    for attempt in range(attempts):
        try:
            return available(package, python, fetch), None
        except Exception as exc:  # network, HTTP, JSON or metadata failure: all become an error row
            error = f'{type(exc).__name__}: {exc}'[:300]
            if attempt + 1 < attempts and fetch is None:
                time.sleep(pause)
    return None, error


def _sha(path):
    try:
        return subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=path, capture_output=True,
                              text=True, timeout=10, check=True).stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        return None


def floor_python(root):
    """The shared Python floor: the lowest version in ``support.yaml``."""
    data = yaml.safe_load((Path(root) / 'support.yaml').read_text())
    return min((str(r['version']) for r in data['python']), key=Version)


def scan(checkout_root, root='.', body_map=None, python=None, fetch=None, today=None):
    """Build the ``dna_caps/1`` document for every library and organ checkout."""
    checkout_root, root = Path(checkout_root), Path(root)
    today = today or date.today()
    python = python or floor_python(root)
    repos, withheld = repositories(body_map)
    not_scanned = []
    entries = exemptions(root)
    sources, rows, by_sha, cache = {}, [], {}, {}
    for repo in repos:
        name, path = repo['name'], checkout_root / repo['name']
        if not path.is_dir():
            not_scanned.append({'repo': name, 'reason': 'no checkout'})
            continue
        sha = _sha(path)
        if sha and sha in by_sha:
            not_scanned.append({'repo': name, 'reason': f'same commit as {by_sha[sha]}'})
            continue
        if sha:
            by_sha[sha] = name
        if not (path / FILE).is_file():
            not_scanned.append({'repo': name, 'reason': f'no {FILE}'})
            continue
        sources[name] = sha
        for spec in specifiers(path / FILE, python):
            package = spec['package']
            if package not in cache:
                cache[package] = check(package, python, fetch)
            avail, error = cache[package]
            row = {'repo': name, 'file': FILE, 'package': package, 'specifier': spec['specifier'],
                   'pin': spec['pin'], 'markers': spec['markers'],
                   'latest': avail and avail.get('latest'),
                   'compatible_stable': avail and avail.get('compatible_stable')}
            if error:
                row.update(state='error', error=error)
            elif not row['compatible_stable']:
                row.update(state='error', error=f'no stable release on PyPI for Python {python}')
            else:
                try:
                    state = evaluate(spec['specifier'], row['compatible_stable'])
                except ValueError as exc:
                    state = 'error'
                    row['error'] = str(exc)
                if state == 'error':
                    row['state'] = state
                elif state == 'stale':
                    reason, overdue = exempt(package, name, entries, today, spec['specifier'], spec['markers'])
                    if reason:
                        row.update(state='exempt', reason=reason)
                    else:
                        row.update(state='stale', **({'reason': overdue} if overdue else {}))
                else:
                    row['state'] = state
            rows.append(row)
    counts = {state: sum(r['state'] == state for r in rows) for state in STATES}
    doc = {'schema': SCHEMA, 'date': now(), 'python': python, 'sources': sources,
           'not_scanned': sorted(not_scanned, key=lambda r: r['repo']), 'withheld': withheld,
           'counts': counts, 'rows': rows}
    validate(doc)
    return doc


ROW_REQUIRED = {'repo', 'file', 'package', 'specifier', 'latest', 'compatible_stable', 'state'}
ROW_FIELDS = ROW_REQUIRED | {'pin', 'markers', 'reason', 'error'}
TOP_REQUIRED = {'schema', 'date', 'python', 'sources', 'not_scanned', 'rows'}


def validate(doc):
    """Normative check of a ``dna_caps/1`` document; ``schemas/caps.schema.json`` describes it."""
    if doc.get('schema') != SCHEMA:
        raise ValueError(f'caps: schema must be {SCHEMA}')
    missing = TOP_REQUIRED - set(doc)
    if missing:
        raise ValueError(f'caps: missing {sorted(missing)}')
    if not isinstance(doc['sources'], dict) or not isinstance(doc['not_scanned'], list):
        raise ValueError('caps: sources must be a mapping and not_scanned a list')
    for item in doc['not_scanned']:
        if set(item) != {'repo', 'reason'}:
            raise ValueError('caps: not_scanned entries are {repo, reason}')
    if 'counts' in doc and doc['counts'] != {s: sum(r.get('state') == s for r in doc['rows']) for s in STATES}:
        raise ValueError('caps: counts do not match the rows')
    if not isinstance(doc.get('withheld', 0), int):
        raise ValueError('caps: withheld is a count')
    for row in doc['rows']:
        if ROW_REQUIRED - set(row) or set(row) - ROW_FIELDS:
            raise ValueError(f'caps: bad row fields {sorted(set(row))}')
        if row['state'] not in STATES or row['file'] != FILE or row['repo'] not in doc['sources']:
            raise ValueError(f"caps: bad row {row['repo']}/{row['package']}")
        if (row['state'] == 'error') != bool(row.get('error')):
            raise ValueError('caps: error rows, and only error rows, carry an error')
        if row['state'] == 'exempt' and not row.get('reason'):
            raise ValueError('caps: exempt rows need a reason')
    return doc


def complete(doc):
    """Refuse to publish a partial record: a run that read no pyproject, or that is missing the
    checkout of a listed repository, would read as "no stale caps". The CLI writes no file then."""
    missing = sorted(r['repo'] for r in doc['not_scanned'] if r['reason'] == 'no checkout')
    if missing:
        raise ValueError(f"caps: no checkout for {', '.join(missing)}; caps.json not written")
    if not doc['sources']:
        raise ValueError('caps: no pyproject.toml was read; caps.json not written')
    return doc
