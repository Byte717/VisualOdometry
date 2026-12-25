"""Twin entry for A1 task second_chance: run.py --root R --bundle B --out O."""
import argparse
import contextlib
import gzip
import io
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def printed(mod, *argv):
    """Run a saved script's main and read the JSON it prints."""
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        mod.main(len(argv), *argv)
    return json.loads(buf.getvalue())


def computed(i, point, method, **kw):
    return dict(id=i, status='computed', point=point, method=method, ambiguity=kw.pop('ambiguity', ''),
                cannot_reason='', **kw)


def cannot(i, reason):
    return dict(id=i, status='cannot', point=None, method='', ambiguity='', cannot_reason=reason)


def main(argc: int, *argv: str) -> int:
    ap = argparse.ArgumentParser()
    for k in ('--root', '--bundle', '--out'):
        ap.add_argument(k, required=True)
    a = ap.parse_args(argv[1:])
    os.environ['A1_ROOT'] = root = os.path.abspath(a.root)
    os.environ['A1_BUNDLE'] = os.path.abspath(a.bundle)
    out = os.path.abspath(a.out)
    os.makedirs(out, exist_ok=True)
    sys.dont_write_bytecode = True
    sys.path.insert(0, HERE)
    import const_fit
    import fiord_drop4
    import tumref_avg4
    ra = os.path.join(root, 'research_autonomy')

    log = [json.loads(l) for l in open(os.path.join(ra, 'experiments', 'R3_explore', 'judge_log.jsonl')) if l.strip()]
    n_check = sum(str(r.get('note', '')).startswith('check') for r in log)

    drop = printed(fiord_drop4, 'fiord_drop4')['drop4']
    # the four views: the FIORD view names on the PANEL.md lines that name them
    ids = {json.loads(l)['id'] for l in gzip.open(os.path.join(ra, 'experiments', 'R2', 'gate1_records', 'fiord.jsonl.gz'), 'rt')}
    text = open(os.path.join(ra, 'experiments', 'R2', 'PANEL.md')).read()
    named = set()
    for line in text.splitlines():
        found = set(re.findall(r'(?:Kitchen_In|Building_In|Hall_In|Bridge_Out)_\d+', line))
        if fiord_drop4.DROP <= found:
            named = found
    assert named == fiord_drop4.DROP and named <= ids, named

    fit = printed(const_fit, 'const_fit')['normal, norm.jsonl enorm (v0)']['L1 families equal (places, views within)']
    tum = printed(tumref_avg4, 'tumref_avg4')['uncut/U']['gain_avg4_over_MA_pct']

    no_off = 'No raw per-view photo-to-laser offset measurement for the four views is stored.'
    no_pub = 'The published per-photo TUM-Ref errors of [1] are stored neither on this Mac nor on iLab.'
    items = [
        computed('L327.2', len(log), 'Lines (one JSON record per look) of experiments/R3_explore/judge_log.jsonl.'),
        computed('L327.3', n_check, 'judge_log.jsonl records whose note starts with "check".'),
        computed('L356.4', round(drop['gain'], 4), 'Table 1 gain (ensemble/U over metricanything_pointmap/U, |e_med|, '
                 'places equal, sets equal) without the four FIORD views; place redraws, 20 seeds x B=1000.',
                 lo=round(drop['lo'], 3), hi=round(drop['hi'], 3), lo_sd=round(drop['lo_sd'], 3),
                 hi_sd=round(drop['hi_sd'], 3), n_seeds=20, B=1000, exact_interval=False),
        computed('L356.w2', len(named), 'FIORD views named in side analysis 3 of experiments/R2/PANEL.md, all in the records.'),
        cannot('L356.1', no_off),
        cannot('L356.2', no_off),
        computed('L478.2', round(fit, 6), 'L1 fit of the constant (families equal, places equal, views equal, v0 stop '
                 'views), the rule that reproduces .0407, applied to enorm of the iLab norm.jsonl.'),
        computed('L592.4', round(tum, 4), 'Uncut TUM-Ref, camera U: e of the average = mean of the four members\' '
                 'signed e_med; gain = 100(1 - mean|e_avg|/mean|e_MA|), photos equal.'),
        cannot('L590.8', no_pub),
        cannot('L590.w3', no_pub),
    ]
    with open(os.path.join(out, 'recomputed.json'), 'w') as f:
        json.dump(dict(group='second_chance', task='second_chance', items=items), f, indent=1)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
