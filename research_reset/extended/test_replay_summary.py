"""Regression coverage for named development panels with an explicit control."""

from .replay import summarize


def test_named_development_panel_uses_registered_reference():
    rows = [dict(panel='orthogonal_dev_seed_11117', family='ARKitScenes', tokens=1200,
                 arm=arm, scene=scene, aligned_abs_rel=error, pixels=100, gt_pixels=100)
            for arm, error in [('initial', .08), ('R158', .07), ('ordinary', .06), ('candidate', .05)]
            for scene in ('a', 'b')]
    summary, contrasts = summarize(rows, 'E046', extra_references=('ordinary',), primary_reference='R158')
    assert len(summary) == 4
    assert {r['ref'] for r in contrasts if r['arm'] == 'candidate'} == {'R158', 'initial', 'ordinary'}
