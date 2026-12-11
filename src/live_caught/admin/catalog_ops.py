"""Catalog operations shared by the local API and command line."""
import collections
import difflib
import json
import os
from pathlib import Path
import re
import tempfile
import threading
import unicodedata
import uuid
from .validate import validate

LOCK = threading.RLock()

class AdminError(Exception):
    def __init__(self, status, payload):
        self.status, self.payload = status, payload
        super().__init__(str(payload))

class Records(list):
    def __init__(self):
        super().__init__()
        self.errors = []

def load(path):
    rows = Records()
    for n, line in enumerate(Path(path).read_text(encoding='utf-8').splitlines(), 1):
        if not line.strip():
            continue
        def hook(pairs):
            duplicates = [k for k, c in collections.Counter(k for k, _ in pairs).items() if c > 1]
            if duplicates:
                rows.errors.append(f'{Path(path).name} line {n}: duplicate key(s) {duplicates}')
            return dict(pairs)
        rows.append(json.loads(line, object_pairs_hook=hook))
    return rows

def atomic_write(path, text):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp = tempfile.mkstemp(dir=path.parent, prefix='.' + path.name)
    try:
        with os.fdopen(fd, 'w', encoding='utf-8') as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        os.replace(temp, path)
    finally:
        if os.path.exists(temp):
            os.unlink(temp)

def check(works, artists):
    try:
        errors, _ = validate(works, artists)
    except (TypeError, AttributeError, ValueError) as exc:
        raise AdminError(400, {'errors': ['Malformed catalog fields: ' + str(exc)]}) from exc
    if errors:
        raise AdminError(400, {'errors': errors})

def _titles(title):
    if isinstance(title, str):
        return [title]
    if not isinstance(title, dict):
        return []
    return [s for v in title.values() for s in (v if isinstance(v, list) else [v]) if isinstance(s, str)]

def _norm(s):
    return re.sub(r'[\W_]+', '', unicodedata.normalize('NFKC', s).casefold())

class Catalog:
    def __init__(self, root):
        self.root = Path(root)
        self.directory = self.root / 'catalog'

    def records(self):
        return load(self.directory / 'works.jsonl'), load(self.directory / 'artists.jsonl')

    def display(self, work, artists):
        names = {a['id']: a['name'] for a in artists}
        return {**work, 'artist_names': [names[a].get('ko') or names[a]['original'] for a in work.get('artists', {}) if a in names]}

    def works(self, q=''):
        works, artists = self.records()
        query = _norm(q)
        return [self.display(w, artists) for w in works if not query or any(query in _norm(t) for t in _titles(w.get('title'))) or query in _norm(' '.join(self.display(w, artists)['artist_names']))]

    def get_work(self, identifier):
        for w in self.works():
            if w['id'] == identifier:
                return w
        raise AdminError(404, {'error': 'Work not found'})

    def dup_check(self, title, artists=None, exclude=None):
        titles = [_norm(t) for t in _titles(title) if _norm(t)]
        candidates = []
        for w in self.works():
            if w['id'] == exclude:
                continue
            score = max((difflib.SequenceMatcher(None, t, _norm(v)).ratio() for t in titles for v in _titles(w['title'])), default=0)
            if score >= .85:
                candidates.append({'id': w['id'], 'title': w['title'], 'artists': w['artist_names'], 'score': round(score + (.1 if set(artists or {}) & set(w.get('artists', {})) else 0), 6)})
        return sorted(candidates, key=lambda c: (-c['score'], c['id']))

    def write(self, area, data, identifier=None):
        if not isinstance(data, dict):
            raise AdminError(400, {'errors': ['Request must be an object']})
        with LOCK:
            works, artists = self.records()
            records = works if area == 'works' else artists
            old = next((r for r in records if r['id'] == identifier), None) if identifier else None
            if identifier and old is None:
                raise AdminError(404, {'error': 'Record not found'})
            fields = {k: v for k, v in data.items() if k not in ('force', 'artist_names')}
            if identifier and fields.get('id', identifier) != identifier:
                raise AdminError(400, {'errors': ['id cannot change']})
            record = {**(old or ({'id': str(uuid.uuid4()), 'artists': {}, 'sources': {}, 'externalLinks': {}} if area == 'works' else {'id': str(uuid.uuid4())})), **fields}
            if area == 'works' and (old is None or record.get('title') != old.get('title')):
                duplicates = self.dup_check(record.get('title'), record.get('artists'), identifier)
                if duplicates and not data.get('force', False):
                    raise AdminError(409, {'duplicates': duplicates})
            if old is None:
                records.append(record)
            else:
                records[records.index(old)] = record
            check(works, artists)
            atomic_write(self.directory / (area + '.jsonl'), ''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in records))
            return self.display(record, artists) if area == 'works' else record

    def artists(self, q=''):
        _, artists = self.records()
        return [a for a in artists if not q or any(_norm(q) in _norm(v) for v in a['name'].values())]

    def unrecovered(self):
        return load(self.directory / 'unrecovered_urls.jsonl')
