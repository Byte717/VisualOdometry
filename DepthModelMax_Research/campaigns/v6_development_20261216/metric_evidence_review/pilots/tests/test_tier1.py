"""Pre-registered Tier-1 go/no-go rule, scene-balanced subset, detection reuse."""
import json
import math

import numpy as np
import pytest

from pilots.pb import priors as PR, stages as S, tier1 as T1


def _views(nf=3, per=20):
    return [{'view_id': f'{f}{i}', 'family': f} for f in 'ABC'[:nf] for i in range(per)]


def _inst(view_ids, entry, log_extent, valid=True):
    return [{'view_id': v, 'family': v[0], 'entry_id': entry, 'valid': valid, 'log_extent': log_extent + 0.01 * (k % 3 - 1)} for k, v in enumerate(view_ids)]


def test_wilson_upper_bound():
    assert T1.wilson_upper(0, 0) == 1.0
    assert T1.wilson_upper(5, 100) == pytest.approx(0.1118, abs=2e-3) and T1.wilson_upper(50, 100) > 0.5 > 0.4


def test_decision_proceeds_only_when_availability_and_two_categories_pass():
    table, th = PR.load_table(), json.loads((PR.PB.parent / 'thresholds.json').read_text())['HB1']
    views = _views()
    ids = [v['view_id'] for v in views]
    person, door = math.log(1.70), math.log(2.03)
    inst = _inst(ids[:30], 'person_adult_standing_height', person) + _inst(ids[20:50], 'door_height_us_customary', door)
    d = T1.decide(views, inst, table, th)
    assert d['S1'] and d['S2'] and d['decision'] == 'PROCEED' and d['n_categories_pass'] == 2
    only_one = T1.decide(views, _inst(ids[:30], 'person_adult_standing_height', person), table, th)
    assert only_one['S1'] and not only_one['S2'] and only_one['decision'] == 'STOP'
    biased = T1.decide(views, _inst(ids[:30], 'person_adult_standing_height', person + 0.3) + _inst(ids[20:50], 'door_height_us_customary', door), table, th)
    assert biased['categories']['person_adult_standing_height']['pass'] is False and biased['decision'] == 'STOP'          # |bias| 0.3 > 0.10
    sparse = T1.decide(views, _inst(ids[:3], 'person_adult_standing_height', person) + _inst(ids[:3], 'door_height_us_customary', door), table, th)
    assert not sparse['S1'] and sparse['decision'] == 'STOP'                                                                  # 5 % availability, below 0.25
    excluded = T1.decide(views, _inst(ids, 'chair_total_height', math.log(0.9)), table, th)
    assert excluded['n_views_with_external_instance'] == 0                                                                    # categories without a verified external source never count


def test_invalid_instances_do_not_count_as_available():
    table, th = PR.load_table(), json.loads((PR.PB.parent / 'thresholds.json').read_text())['HB1']
    views = _views()
    d = T1.decide(views, _inst([v['view_id'] for v in views], 'person_adult_standing_height', 0.5, valid=False), table, th)
    assert d['n_views_with_external_instance'] == 0 and d['decision'] == 'STOP'


def test_balanced_subset_is_deterministic_one_view_per_group_and_capped():
    rows = [{'id': f'{f}_{g}_{k}', 'family': f, 'gkey': f'{f}:{g}'} for f, ng in (('a', 50), ('b', 10)) for g in range(ng) for k in range(3)]
    s1, s2 = S.balanced_subset(rows, 24), S.balanced_subset(list(reversed(rows)), 24)
    assert [r['id'] for r in s1] == [r['id'] for r in s2]                                  # independent of row order
    assert sum(r['family'] == 'a' for r in s1) == 24 and sum(r['family'] == 'b' for r in s1) == 10
    assert len({r['gkey'] for r in s1}) == len(s1)                                         # one view per scene group
    assert S._suffix(0, 24) == '_bal24' and S._suffix(5, 0) == '_smoke5' and S._suffix() == ''
