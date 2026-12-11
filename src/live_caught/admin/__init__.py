"""Local backstage admin operations."""
from importlib import import_module
from pathlib import Path
from .catalog_ops import load
from .catalog_ops import AdminError, Catalog
from .gt import GroundTruth
from .reviews import Reviews
from .hints import Hints


def dispatch(root, method, path, data=None, q='', query=None):
    parts = path.strip('/').split('/')
    if parts and parts[0] == 'api':
        parts = parts[1:]
    data = {} if data is None else data
    query = query or {}
    if parts == ['reviews', 'queue'] and method == 'GET':
        limit = query.get('limit')
        return Reviews(root).queue(query.get('status', 'untrusted'), int(limit) if limit is not None else None)
    if parts == ['reviews']:
        reviews = Reviews(root)
        if method == 'GET':
            return reviews.get(query.get('target'))
        if method == 'POST':
            return reviews.set(data.get('target'), data.get('path'), data.get('verdict'), data.get('note', ''))
    if parts == ['hints']:
        hints = Hints(root)
        if method == 'GET':
            return hints.list(query.get('target'), query.get('status', 'open'))
        if method == 'POST':
            return hints.add(data.get('target'), data.get('text'))
    if len(parts) == 3 and parts[0] == 'hints' and parts[2] == 'resolve' and method == 'POST':
        return Hints(root).resolve(parts[1], data.get('result'))
    if len(parts) == 1 and parts[0] in ('research', 'dupe_candidates', 'relations') and method == 'GET':
        return load(Path(root) / 'catalog' / (parts[0] + '.jsonl'))
    catalog = Catalog(root)
    if parts == ['works', 'dup-check'] and method == 'POST':
        return {'duplicates': catalog.dup_check(data.get('title'), data.get('artists'))}
    if parts[0] in ('works', 'artists'):
        area = parts[0]
        if len(parts) == 1 and method == 'GET':
            return catalog.works(q) if area == 'works' else catalog.artists(q)
        if len(parts) == 2 and area == 'works' and method == 'GET':
            return catalog.get_work(parts[1])
        if len(parts) == 1 and method == 'POST':
            return catalog.write(area, data)
        if len(parts) == 2 and method == 'PATCH':
            return catalog.write(area, data, parts[1])
    if parts == ['unrecovered'] and method == 'GET':
        return catalog.unrecovered()
    if parts[0] == 'gt':
        gt = GroundTruth(root)
        if len(parts) == 1 and method == 'GET':
            return gt.list()
        if len(parts) == 2 and method == 'GET':
            return gt.get(parts[1])
        if len(parts) == 2 and method == 'PUT':
            return gt.put(parts[1], data)
        if len(parts) == 3 and parts[2] in ('media', 'wave') and method == 'GET':
            return getattr(gt, parts[2])(parts[1])
    if parts[0] == 'tuning':
        try:
            tuning = import_module('live_caught.admin.tuning')
        except ImportError as exc:
            raise AdminError(501, {'error': 'Tuning module unavailable'}) from exc
        if parts == ['tuning', 'params'] and method == 'GET':
            return tuning.list_params()
        if parts == ['tuning', 'runs']:
            if method == 'GET':
                return tuning.list_runs()
            if method == 'POST':
                return {'run_id': tuning.start_run(data.get('params', {}), data.get('split', 'dev'))}
        if len(parts) == 3 and parts[1] == 'runs' and method == 'GET':
            return tuning.get_run(parts[2])
    raise AdminError(404, {'error': 'Route not found'})
