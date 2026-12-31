"""A model larger than the MoGe-2 copy gets no green on the progress screen, however well it scores."""
from research_reset.match.remote import progress


def run(dev, params):
    return {0: {'dev': dev, 'shape': dev / 2, 'known': dev, 'arkit': dev, 'hyp': dev, 'nyu': None, 'nyu_known': None,
                'params': params}}


def test_bigger_models_are_not_called_better():
    res = {'moge_s_blur_all_still_rooms': run(.21, 35_000_000), 'detail12_moge5_blur_all_still_rooms': run(.19, 23_000_000),
           'detail12_moge5_blur_vitb_all_still_rooms': run(.17, 88_000_000)}
    progress.COLOUR = False
    try:
        lines = progress.results_lines(res)
    finally:
        progress.COLOUR = True
    big = [x for x in lines if '0.170' in x]
    small = [x for x in lines if '0.190' in x]
    assert big and 'bigger model' in big[0] and 'better' not in big[0]
    assert small and 'better' in small[0]
    assert progress.size_of({0: {'params': None}}) == 0
