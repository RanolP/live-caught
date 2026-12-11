"""Append-only human verdicts on catalog field values."""
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path

from .catalog_ops import AdminError, Catalog, LOCK, check, load


def leaves(value, path=()):
    if isinstance(value, dict) and value:
        for key, child in value.items():
            yield from leaves(child, (*path, key))
    elif isinstance(value, list) and value:
        for index, child in enumerate(value):
            yield from leaves(child, (*path, index))
    else:
        yield path, value


def value_sha(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':')).encode('utf-8')).hexdigest()


class Reviews:
    def __init__(self, root):
        self.catalog = Catalog(root)
        self.path = Path(root) / 'catalog/reviews.jsonl'

    def record(self, target):
        if not isinstance(target, str):
            raise AdminError(400, {'error': 'target must be work:<id> or artist:<id>'})
        kind, _, identifier = target.partition(':')
        if kind not in ('work', 'artist') or not identifier:
            raise AdminError(400, {'error': 'target must be work:<id> or artist:<id>'})
        works, artists = self.catalog.records()
        record = next((r for r in (works if kind == 'work' else artists) if r['id'] == identifier), None)
        if record is None:
            raise AdminError(404, {'error': 'Review target not found'})
        return {k: v for k, v in record.items() if k != 'id'}

    def latest(self):
        return {(r['target'], tuple(r['path'])): r for r in (load(self.path) if self.path.exists() else []) if r['verdict'] in ('trusted', 'untrusted')}

    def rejected(self, target):
        rows = [r for r in (load(self.path) if self.path.exists() else []) if r['target'] == target and r['path'] == [] and r['verdict'] in ('rejected', 'restored')]
        row = rows[-1] if rows else None
        return {'note': row['note'], 'at': row['at']} if row and row['verdict'] == 'rejected' else None

    def set(self, target, path, verdict, note=''):
        if verdict not in ('trusted', 'untrusted', 'rejected', 'restored'):
            raise AdminError(400, {'error': 'verdict must be trusted, untrusted, rejected or restored'})
        if not isinstance(path, list) or not all(type(p) in (str, int) for p in path):
            raise AdminError(400, {'error': 'path must be a list of keys and indices'})
        if verdict in ('rejected', 'restored') and path != []:
            raise AdminError(400, {'error': 'record verdict requires path []'})
        if not isinstance(note, str):
            raise AdminError(400, {'error': 'note must be a string'})
        with LOCK:
            value = self.record(target)
            for key in path:
                if isinstance(value, dict) and isinstance(key, str) and key in value:
                    value = value[key]
                elif isinstance(value, list) and type(key) is int and 0 <= key < len(value):
                    value = value[key]
                else:
                    raise AdminError(404, {'error': 'Review path not found'})
            check(*self.catalog.records())
            at = datetime.now(timezone.utc).isoformat()
            rows = [{'target': target, 'path': list(p), 'value_sha': value_sha(v), 'verdict': verdict, 'note': note, 'at': at} for p, v in leaves(value, tuple(path))]
            if verdict in ('rejected', 'restored'):
                rows = [{'target': target, 'path': [], 'verdict': verdict, 'note': note, 'at': at}]
            with self.path.open('a', encoding='utf-8') as stream:
                stream.write(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in rows))
                stream.flush()
                os.fsync(stream.fileno())
            return {'written': len(rows), **self.get(target)}

    def leaf_status(self, target, path, value, latest):
        row = latest.get((target, path))
        if row is not None and row['verdict'] in ('trusted', 'untrusted') and row['value_sha'] == value_sha(value):
            return {'status': row['verdict'], 'value': value, 'note': row['note'], 'at': row['at']}
        return {'status': 'unreviewed', 'value': value, 'note': None, 'at': None}

    def get(self, target):
        record, latest = self.record(target), self.latest()

        def tree(value, path=()):
            if isinstance(value, dict) and value:
                children = {k: tree(v, (*path, k)) for k, v in value.items()}
                nodes = children.values()
            elif isinstance(value, list) and value:
                children = [tree(v, (*path, i)) for i, v in enumerate(value)]
                nodes = children
            else:
                return self.leaf_status(target, path, value, latest)
            statuses = [node['status'] for node in nodes]
            status = 'trusted' if all(s == 'trusted' for s in statuses) else 'untrusted' if 'untrusted' in statuses else 'unreviewed' if all(s == 'unreviewed' for s in statuses) else 'partial'
            return {'status': status, 'children': children}

        return {'target': target, 'tree': tree(record), 'rejected': self.rejected(target)}

    def queue(self, status='untrusted', limit=None):
        if status not in ('untrusted', 'unreviewed', 'rejected'):
            raise AdminError(400, {'error': 'status must be untrusted, unreviewed or rejected'})
        if limit is not None and (type(limit) is not int or limit < 0):
            raise AdminError(400, {'error': 'limit must be a nonnegative integer'})
        if limit == 0:
            return {'items': []}
        latest = self.latest()
        result = []
        for kind, records in zip(('work', 'artist'), self.catalog.records()):
            for record in records:
                target = kind + ':' + record['id']
                rejection = self.rejected(target)
                if rejection and status == 'rejected':
                    result.append({'target': target, 'path': [], 'value': None, 'status': 'rejected', **rejection})
                    if limit is not None and len(result) >= limit:
                        return {'items': result}
                if rejection or status == 'rejected':
                    continue
                for path, value in leaves({k: v for k, v in record.items() if k != 'id'}):
                    state = self.leaf_status(target, path, value, latest)
                    if state['status'] == status:
                        result.append({'target': target, 'path': list(path), 'value': value, **state})
                        if limit is not None and len(result) >= limit:
                            return {'items': result}
        return {'items': result}
