"""Regressions for catalog writes and the shared admin entry point."""
import json
from pathlib import Path
import shutil
import subprocess
import sys

import pytest
from live_caught.admin import AdminError, dispatch
from live_caught.admin.catalog_ops import Catalog, load
from live_caught.admin.gt import GroundTruth

ROOT = Path(__file__).resolve().parents[1]

@pytest.fixture
def root(tmp_path):
    shutil.copytree(ROOT / 'catalog', tmp_path / 'catalog')
    for name in ('reviews.jsonl', 'hints.jsonl'):
        (tmp_path / 'catalog' / name).unlink(missing_ok=True)
    return tmp_path


def test_dup_check_finds_korean_title_typo(root):
    candidates = Catalog(root).dup_check({'original': None, 'ko': ['언해피 리플레인 ']})
    assert any(c['id'].startswith('819d9d50') for c in candidates)


def test_invalid_shared_source_rejected_without_changing_file(root):
    catalog = Catalog(root)
    works, _ = catalog.records()
    source = next(iter(next(w for w in works if w.get('sources'))['sources'].values()))
    path = root / 'catalog/works.jsonl'
    before = path.read_bytes()
    with pytest.raises(AdminError) as caught:
        catalog.write('works', {'title': {'original': 'a unique title 12345'}, 'sources': {'original': source}})
    assert caught.value.status == 400
    assert path.read_bytes() == before


def test_force_creation_and_patch_preserve_order_and_resolve_artists(root):
    catalog = Catalog(root)
    works, artists = catalog.records()
    data = {'title': works[0]['title'], 'artists': {artists[0]['id']: ['vocal']}, 'force': True}
    created = catalog.write('works', data)
    assert created['artist_names']
    changed = catalog.write('works', {'externalLinks': {'spotify': 'https://example.com'}}, created['id'])
    assert changed['externalLinks']['spotify'] == 'https://example.com'
    stored = load(root / 'catalog/works.jsonl')
    assert [w['id'] for w in stored[:-1]] == [w['id'] for w in works]
    assert stored[-1]['id'] == created['id']
    assert 'force' not in stored[-1] and 'artist_names' not in stored[-1]


def test_rename_duplicate_and_malformed_roles_leave_file_unchanged(root):
    catalog = Catalog(root)
    works, _ = catalog.records()
    path = root / 'catalog/works.jsonl'
    before = path.read_bytes()
    with pytest.raises(AdminError) as caught:
        catalog.write('works', {'title': works[0]['title']}, works[-1]['id'])
    assert caught.value.status == 409
    with pytest.raises(AdminError):
        catalog.write('works', {'artists': ['not a map']}, works[-1]['id'])
    assert path.read_bytes() == before


def test_gt_path_and_format_rejection_preserve_confirmed_file(root):
    gt = GroundTruth(root)
    data = {'video_id': 'sample', 'format': 'live_sing_range/1', 'status': 'confirmed', 'split': 'dev', 'setlist': [],
            'ranges': [{'start': 0, 'end': 5, 'label': 'Not Singing'}, {'start': 5, 'end': 9, 'label': 'Unknown Song'}]}
    gt.put('sample', data)
    assert gt.get('sample') == data
    with pytest.raises(AdminError):
        gt.put('sample', {**data, 'video_id': 'other'})
    # A human's labels are never replaced by an empty, overlapping or unknown-song timeline.
    for ranges in ([], data['ranges'][::-1], [{'start': 0, 'end': 5, 'label': 'no such song'}]):
        with pytest.raises(AdminError):
            gt.put('sample', {**data, 'ranges': ranges})
    with pytest.raises(AdminError):
        gt.get('../sample')
    assert gt.get('sample') == data


def test_cli_duplicate_conflict_uses_exit_three(root):
    result = subprocess.run([sys.executable, str(ROOT / 'scripts/admin.py'), '--root', str(root), 'works', 'create', json.dumps({'title': {'original': '언해피 리플레인 '}})], capture_output=True, text=True)
    assert result.returncode == 3
    assert any(c['id'].startswith('819d9d50') for c in json.loads(result.stdout)['duplicates'])


def test_raw_duplicate_keys_are_not_lost_in_validation(root):
    path = root / 'catalog/works.jsonl'
    path.write_text(path.read_text().replace('"sources": {', '"sources": {"collision": "a", "collision": "b",', 1))
    with pytest.raises(AdminError) as caught:
        Catalog(root).write('artists', {'name': {'original': 'new artist'}})
    assert any('duplicate key(s)' in e for e in caught.value.payload['errors'])


def test_changing_reviewed_value_resets_only_that_leaf(root):
    from live_caught.admin.reviews import Reviews
    identifier = '2605b4e3-80e1-426e-9503-bdccdff4056c'
    target = 'work:' + identifier
    reviews = Reviews(root)
    reviews.set(target, ['sources'], 'trusted', 'verified')
    before = reviews.path.read_bytes()
    work = Catalog(root).get_work(identifier)
    Catalog(root).write('works', {'sources': {**work['sources'], 'original': 'https://www.youtube.com/watch?v=review-test'}}, identifier)
    children = reviews.get(target)['tree']['children']['sources']['children']
    assert children['original'] == {'status': 'unreviewed', 'value': 'https://www.youtube.com/watch?v=review-test', 'note': None, 'at': None}
    assert children['karaoke_ky']['status'] == 'trusted'
    assert children['karaoke_ky']['note'] == 'verified'
    assert reviews.path.read_bytes() == before
    assert any(row['target'] == target and row['path'] == ['sources', 'original'] for row in reviews.queue('unreviewed')['items'])


def test_judging_parent_marks_every_descendant_leaf(root):
    from live_caught.admin.reviews import Reviews, leaves
    reviews = Reviews(root)
    target = 'work:2605b4e3-80e1-426e-9503-bdccdff4056c'
    result = reviews.set(target, [], 'trusted')
    assert result['tree']['status'] == 'trusted'
    assert 'id' not in result['tree']['children']
    record = reviews.record(target)
    rows = load(reviews.path)
    assert result['written'] == len(rows)
    assert {tuple(row['path']) for row in rows} == {path for path, _ in leaves(record)}
    reviews.set(target, ['title'], 'untrusted', 'check title')
    assert reviews.get(target)['tree']['status'] == 'untrusted'
    assert all(row['note'] == 'check title' for row in reviews.queue('untrusted')['items'])
    assert len(reviews.queue('untrusted', 1)['items']) == 1
    for path in (['id'], ['title', 'ko', -1], ['missing']):
        with pytest.raises(AdminError):
            reviews.set(target, path, 'trusted')
    artist = Catalog(root).records()[1][0]
    assert reviews.set('artist:' + artist['id'], [], 'trusted')['tree']['status'] == 'trusted'


def test_record_rejection_survives_value_edit_and_restores(root):
    from live_caught.admin.reviews import Reviews
    reviews = Reviews(root)
    identifier = '2605b4e3-80e1-426e-9503-bdccdff4056c'
    target = 'work:' + identifier
    assert reviews.set(target, [], 'rejected', 'Not a song')['written'] == 1
    assert 'value_sha' not in load(reviews.path)[0]
    Catalog(root).write('works', {'title': {'original': 'Rejection test title'}}, identifier)
    assert reviews.get(target)['rejected']['note'] == 'Not a song'
    assert reviews.queue('rejected')['items'][0]['target'] == target
    assert not any(r['target'] == target for r in reviews.queue('unreviewed')['items'])
    with pytest.raises(AdminError):
        reviews.set(target, ['title'], 'rejected')
    assert reviews.set(target, [], 'restored')['rejected'] is None


def test_hint_cli_open_resolve_and_missing_target(root):
    def cli(*args):
        result = subprocess.run([sys.executable, str(ROOT / 'scripts/admin.py'), '--root', str(root), 'hints', *args], capture_output=True, text=True)
        return result.returncode, json.loads(result.stdout)
    target = 'work:' + Catalog(root).records()[0][0]['id']
    code, item = cli('add', target, '  keyword  ')
    assert code == 0 and item['text'] == 'keyword'
    assert cli('list', '--status', 'open')[1]['items'] == [item]
    assert cli('resolve', item['id'], 'Researched')[0] == 0
    assert cli('list', '--status', 'open')[1]['items'] == []
    assert cli('list', '--status', 'done')[1]['items'][0]['result'] == 'Researched'
    assert cli('add', 'work:missing', 'keyword')[0] == 1
    with pytest.raises(AdminError) as caught:
        dispatch(root, 'POST', '/hints', {'target': target, 'text': ' '})
    assert caught.value.status == 400


def test_research_endpoints_preserve_file_rows(root):
    """Research evidence and duplicate pairs must reach reviewers without dropped fields."""
    for name in ('research', 'dupe_candidates', 'relations'):
        assert dispatch(root, 'GET', '/api/' + name) == load(root / 'catalog' / (name + '.jsonl'))
        with pytest.raises(AdminError):
            dispatch(root, 'POST', '/api/' + name, {})


def test_same_video_under_two_url_forms_is_one_source():
    """youtu.be/X and watch?v=X hid duplicate works from the catalog check until 2026-12-28."""
    from live_caught.admin.validate import validate
    ids = ('11111111-1111-4111-8111-111111111111', '22222222-2222-4222-8222-222222222222')
    urls = ('https://youtu.be/dQw4w9WgXcQ', 'https://www.youtube.com/watch?v=dQw4w9WgXcQ')
    works = [{'id': i, 'title': {'original': i}, 'artists': {}, 'sources': {'original': u}} for i, u in zip(ids, urls)]
    errors, _ = validate(works, [])
    assert any('url on several works' in e for e in errors)
