"""Operate the backstage admin in-process; emit JSON on stdout."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from live_caught.admin import AdminError, dispatch


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, default=ROOT)
    areas = parser.add_subparsers(dest='area', required=True)
    for area, operations in {'works': ['search', 'get', 'create', 'update', 'dup-check'], 'artists': ['search', 'create', 'update'], 'gt': ['list', 'get', 'put'], 'tuning': ['params', 'run', 'runs', 'show'], 'unrecovered': []}.items():
        group = areas.add_parser(area)
        if not operations:
            continue
        subs = group.add_subparsers(dest='operation', required=True)
        for operation in operations:
            command = subs.add_parser(operation)
            if operation == 'search':
                command.add_argument('query', nargs='?', default='')
                command.add_argument('--q')
            if operation in ('get', 'update', 'put', 'show'):
                command.add_argument('identifier')
            if operation in ('create', 'update', 'dup-check', 'put', 'run'):
                command.add_argument('payload', nargs='?', help='JSON object, @file, or - for stdin')
                command.add_argument('--json', dest='json_payload', help='JSON object, @file, or - for stdin')
                command.add_argument('--force', action='store_true')
            if operation == 'run':
                command.add_argument('--split', default='dev')
    reviews = areas.add_parser('reviews').add_subparsers(dest='operation', required=True)
    reviews.add_parser('get').add_argument('target')
    command = reviews.add_parser('set')
    command.add_argument('target')
    command.add_argument('path_json')
    command.add_argument('verdict', choices=('trusted', 'untrusted', 'rejected', 'restored'))
    command.add_argument('--note', default='')
    command = reviews.add_parser('queue')
    command.add_argument('--status', choices=('untrusted', 'unreviewed', 'rejected'), default='untrusted')
    command.add_argument('--limit', type=int)
    hints = areas.add_parser('hints').add_subparsers(dest='operation', required=True)
    command = hints.add_parser('list')
    command.add_argument('--target')
    command.add_argument('--status', choices=('open', 'done', 'all'), default='open')
    command = hints.add_parser('add')
    command.add_argument('target')
    command.add_argument('text')
    command = hints.add_parser('resolve')
    command.add_argument('identifier')
    command.add_argument('result')
    args = parser.parse_args()
    try:
        operation = getattr(args, 'operation', 'list')
        raw = getattr(args, 'json_payload', None) or getattr(args, 'payload', None)
        if raw == '-':
            raw = sys.stdin.read()
        elif raw and raw.startswith('@'):
            raw = Path(raw[1:]).read_text(encoding='utf-8')
        data = json.loads(raw) if raw else {}
        if not isinstance(data, dict):
            raise ValueError('Request must be an object')
        if getattr(args, 'force', False):
            data['force'] = True
        method = {'create': 'POST', 'update': 'PATCH', 'dup-check': 'POST', 'put': 'PUT', 'run': 'POST'}.get(operation, 'GET')
        path = '/' + args.area
        if args.area == 'tuning':
            path += '/' + {'params': 'params', 'run': 'runs', 'runs': 'runs', 'show': 'runs/' + getattr(args, 'identifier', '')}[operation]
            if operation == 'run':
                data = {'params': data.get('params', data), 'split': args.split}
        elif operation == 'dup-check':
            path += '/dup-check'
        elif hasattr(args, 'identifier'):
            path += '/' + args.identifier
        query = {}
        if args.area == 'reviews':
            if operation == 'set':
                method = 'POST'
                data = {'target': args.target, 'path': json.loads(args.path_json), 'verdict': args.verdict, 'note': args.note}
            elif operation == 'get':
                query = {'target': args.target}
            else:
                path += '/queue'
                query = {'status': args.status, 'limit': args.limit}
        if args.area == 'hints':
            if operation == 'list':
                query = {'target': args.target, 'status': args.status}
            elif operation == 'add':
                method, data = 'POST', {'target': args.target, 'text': args.text}
            else:
                method, path, data = 'POST', '/hints/' + args.identifier + '/resolve', {'result': args.result}
        result = dispatch(args.root, method, path, data, getattr(args, 'q', None) or getattr(args, 'query', ''), query)
        code = 0
    except AdminError as exc:
        result = exc.payload
        code = 3 if exc.status == 409 else 4 if exc.status == 501 else 1
    except (ValueError, TypeError, AttributeError, OSError) as exc:
        result, code = {'error': str(exc)}, 1
    print(json.dumps(result, ensure_ascii=False))
    return code

if __name__ == '__main__':
    sys.exit(main())
