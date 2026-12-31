"""Stage 20's reading (PREREG, fixed before any cell ran): decoder transplantation on frozen trunks.

    python stage20_decision.py EXPERIMENTS_FOLDER

Cells are runs xplant_<decoder>_on_<trunk>__long (decoder, trunk in {ours, copy}); the copy's decoder is scored with both read-outs
(its own: xplant_copy_on_<t>__long; the fitted reference: reference_fit_xplant_copy_on_<t>__long) and the lower raw AbsRel is taken, as in
the verdict.  S = mean over the two development sets of scale-aligned AbsRel, camera guessed (U); raw likewise.
Rules: decoder matters if S(ours dec, t) - S(copy dec, t) >= 0.003 on both trunks t (the copy's decoder better);  trunk matters if
S(d, ours trunk) - S(d, copy trunk) >= 0.003 for both decoders d (the copy's trunk better);  our decoder is not limiting if
|S(ours, t) - S(copy, t)| < 0.0015 on both trunks;  otherwise the split does not explain the gap.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

SETS = ('arkit_dev_U', 'hypersim_dev_U')


def score(folder: Path, run: str) -> dict:
    result = json.loads((folder / run / 'result.json').read_text())
    assert result.get('status') == 'complete', run
    return {k: sum(result['splits'][s][k] for s in SETS) / 2 for k in ('absrel', 'absrel_si')}


def cell(folder: Path, decoder: str, trunk: str) -> dict:
    name = 'xplant_%s_on_%s__long' % (decoder, trunk)
    got = {'own': score(folder, name)}
    if decoder == 'copy':
        got['fit'] = score(folder, 'reference_fit_' + name)
    best = min(got, key=lambda k: got[k]['absrel'])
    return {'readout': best, 'S': got[best]['absrel_si'], 'raw': got[best]['absrel'], 'all': got}


def main(argc: int, *argv: str) -> int:
    folder = Path(argv[1])
    table = {(d, t): cell(folder, d, t) for d in ('ours', 'copy') for t in ('ours', 'copy')}
    S = lambda d, t: table[(d, t)]['S']
    decoder_gap = {t: S('ours', t) - S('copy', t) for t in ('ours', 'copy')}
    trunk_gap = {d: S(d, 'ours') - S(d, 'copy') for d in ('ours', 'copy')}
    decoder_matters = all(v >= 0.003 for v in decoder_gap.values())
    trunk_matters = all(v >= 0.003 for v in trunk_gap.values())
    not_limiting = all(abs(v) < 0.0015 for v in decoder_gap.values())
    reading = [name for name, hit in (('decoder matters (the copy\'s decoder is better on both trunks)', decoder_matters),
                                       ('trunk matters (the copy\'s trunk is better under both decoders)', trunk_matters),
                                       ('our decoder is not limiting', not_limiting)) if hit] or ['the split does not explain the gap']
    out = {'cells': {'%s_on_%s' % k: v for k, v in table.items()}, 'ours_minus_copy_decoder_by_trunk': decoder_gap,
           'ours_minus_copy_trunk_by_decoder': trunk_gap, 'reading': reading}
    print(json.dumps(out, indent=1))
    return 0


if __name__ == '__main__':
    argv = sys.argv
    exit(main(len(argv), *argv))
