"""remote/rooms2.py on a constructed set of rooms: a clean set passes and makes the larger lists; overlap, a missing file and
wrong depth units are each caught."""
import json

import numpy as np
import pytest
from PIL import Image

from research_reset.match import data
from research_reset.match.remote import rooms2

H, W = 48, 64


def write_photo(root, name, depth_mm):
    (root / 'frames').mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.full((H, W, 3), 120, np.uint8)).save(root / ('frames/%s_rgb.jpg' % name))
    Image.fromarray(np.full((H, W), depth_mm, np.uint16)).save(root / ('frames/%s_d.png' % name))


def row(root, group, k, absolute, depth_mm=2000, split='train'):
    name = '%s_%d' % (group, k)
    write_photo(root, name, depth_mm)
    image, depth = 'frames/%s_rgb.jpg' % name, 'frames/%s_d.png' % name
    if absolute:
        image, depth = str(root / image), str(root / depth)
    return {'id': name, 'split': split, 'group': group, 'video': 'v' + group, 'sky': 'Up', 'gt': 'lidar', 'image': image,
            'depth': depth, 'K': [[500.0, 0, 32.0], [0, 500.0, 24.0], [0, 0, 1]], 'E': [[1, 0, 0, 0]] * 3, 'valid': 1.0}


def lines(rows):
    return ''.join(json.dumps(r) + '\n' for r in rows)


@pytest.fixture
def world(tmp_path, monkeypatch):
    old, base, new, first = tmp_path / 'old', tmp_path / 'base', tmp_path / 'new/arkit_vga', tmp_path / 'first'
    for d in (old, base / 'arkit', base / 'hypersim', new, first):
        d.mkdir(parents=True, exist_ok=True)
    old_rows = [row(old, g, k, False, split=s) for g, s in (('1', 'train'), ('2', 'train'), ('9', 'dev')) for k in range(3)]
    (old / 'frames.jsonl').write_text(lines(old_rows))
    base_rows = [row(old, g, k, True) for g in ('1', '2') for k in range(3)]
    hold = [row(old, '8', k, True, split='confirm') for k in range(2)]
    (base / 'arkit/frames.jsonl').write_text(lines(base_rows))
    (base / 'arkit/holdout.jsonl').write_text(lines(hold))
    (base / 'hypersim/frames.jsonl').write_text('{"id": "h1", "group": "ai_1_1"}\n')
    (base / 'hypersim/holdout.jsonl').write_text('')
    (base / 'summary.json').write_text(json.dumps({'arkit': {'photos': 6, 'scenes': 2, 'held_out_scenes': ['8']},
                                                   'hypersim': {'photos': 1, 'scenes': 1, 'held_out_scenes': []}}))
    (first / 'frames.jsonl').write_text(lines([row(first, '5', 0, False)]))
    new_rows = [row(new, g, k, False) for g in ('3', '4') for k in range(30)]
    (new / 'frames.jsonl').write_text(lines(new_rows))
    (new.parent / 'status_arkit.json').write_text(json.dumps({'finished': True, 'failed': 1, 'bytes': 123}))
    monkeypatch.setattr(rooms2, 'NEW', new)
    monkeypatch.setattr(rooms2, 'BASE', base)
    monkeypatch.setattr(rooms2, 'FIRST_ROUND', first)
    monkeypatch.setattr(rooms2, 'MERGED', tmp_path / 'merged')
    monkeypatch.setitem(data.SOURCES, 'arkit', old)
    return {'new': new, 'rows': new_rows, 'base': base, 'tmp': tmp_path}


def test_a_clean_set_passes_and_makes_the_larger_lists(world):
    report = rooms2.verify()
    assert report['passed'], report['problems']
    assert report['rooms'] == 2 and report['photos'] == 60 and all(v == 0 for v in report['overlap_with'].values())
    assert rooms2.make() == 0
    made = rooms2.read(rooms2.MERGED / 'arkit/frames.jsonl')
    assert len(made) == 6 + 60 and len({r['group'] for r in made}) == 4
    assert all(__import__('os').path.isabs(r['image']) and __import__('os').path.isfile(r['image']) for r in made)
    assert json.loads((rooms2.MERGED / 'summary.json').read_text())['arkit']['photos'] == 66
    assert rooms2.read(rooms2.MERGED / 'arkit/holdout.jsonl') == rooms2.read(world['base'] / 'arkit/holdout.jsonl')   # sealed set unchanged
    assert (rooms2.MERGED / 'hypersim/frames.jsonl').read_text() == (world['base'] / 'hypersim/frames.jsonl').read_text()


@pytest.mark.parametrize('shared', ['9', '8', '1', '5'])          # development, confirmation, earlier training, first round
def test_a_shared_visit_is_caught(world, shared):
    rows = world['rows']
    rows[0]['group'] = shared
    (world['new'] / 'frames.jsonl').write_text(lines(rows))
    report = rooms2.verify()
    assert not report['passed'] and any('share a visit' in p for p in report['problems'])
    with pytest.raises(AssertionError):
        rooms2.make()


def test_a_missing_file_is_caught(world):
    (world['new'] / world['rows'][3]['depth']).unlink()
    report = rooms2.verify()
    assert not report['passed'] and any('missing file' in p for p in report['problems'])


def test_depth_in_the_wrong_units_is_caught(world):
    for r in world['rows']:
        write_photo(world['new'], r['id'], 2)                       # metres written as if millimetres: 2 mm
    report = rooms2.verify()
    assert not report['passed'] and any('units' in p for p in report['problems'])


def test_the_list_changing_after_verify_is_caught(world):
    assert rooms2.verify()['passed']
    rows = world['rows'][:-1]
    frozen = world['new'] / 'frames.jsonl.frozen'
    frozen.write_text(lines(rows))
    with pytest.raises(AssertionError):
        rooms2.make()
