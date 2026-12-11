"""Append-only research hints, independent of review verdicts."""
from datetime import datetime, timezone
import json
import os
from pathlib import Path
from uuid import uuid4

from .catalog_ops import AdminError, LOCK, load
from .reviews import Reviews


class Hints:
    def __init__(self, root):
        self.root = root
        self.path = Path(root) / 'catalog/hints.jsonl'

    def list(self, target=None, status='open'):
        if status not in ('open', 'done', 'all'):
            raise AdminError(400, {'error': 'status must be open, done or all'})
        if target:
            Reviews(self.root).record(target)
        items = {}
        for row in load(self.path) if self.path.exists() else []:
            if 'target' in row:
                items[row['id']] = {**row, 'resolved_at': None, 'result': None}
            elif row['id'] in items:
                items[row['id']].update(row)
        return {'items': [r for r in reversed(list(items.values())) if (not target or r['target'] == target) and (status == 'all' or (r['resolved_at'] is None) == (status == 'open'))]}

    def append(self, row):
        with self.path.open('a', encoding='utf-8') as stream:
            stream.write(json.dumps(row, ensure_ascii=False) + '\n')
            stream.flush()
            os.fsync(stream.fileno())

    def add(self, target, text):
        with LOCK:
            Reviews(self.root).record(target)
            if not isinstance(text, str) or not text.strip():
                raise AdminError(400, {'error': 'text must be a non-empty string'})
            row = {'id': str(uuid4()), 'target': target, 'text': text.strip(), 'at': datetime.now(timezone.utc).isoformat()}
            self.append(row)
            return {**row, 'resolved_at': None, 'result': None}

    def resolve(self, identifier, result):
        if not isinstance(result, str):
            raise AdminError(400, {'error': 'result must be a string'})
        with LOCK:
            item = next((r for r in self.list(status='all')['items'] if r['id'] == identifier), None)
            if item is None:
                raise AdminError(404, {'error': 'Hint not found'})
            Reviews(self.root).record(item['target'])
            row = {'id': identifier, 'resolved_at': datetime.now(timezone.utc).isoformat(), 'result': result}
            self.append(row)
            return {**item, **row}
