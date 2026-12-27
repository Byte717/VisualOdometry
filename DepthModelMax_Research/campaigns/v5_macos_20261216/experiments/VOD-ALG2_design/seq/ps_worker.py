"""Out-of-process solver for one (pair, matrix): optional drift-corrected target W~ (seq_t.w_tilde) and the unchanged
tying.ps_tie. Runs in a fresh process so the float64 eigh/SVD transients (about 1.4 GB for 4096-wide inputs) and the
allocator's retained pages do not add to the pair process's RSS. Input/output are .pt files in the private scratch dir."""
import os
import resource
import sys


def main(argc: int, *argv: str) -> int:
    import torch
    torch.set_num_threads(int(os.environ.get('OMP_NUM_THREADS', '2')))
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from seq_t import w_tilde, T
    d = torch.load(argv[1], weights_only=False)
    Wa, Wb, Ca, Cb = d['Wa'], d['Wb'], d['Ca'], d['Cb']
    out = dict(info=[])
    if d['tc_a'] is not None:
        Wt, lam = w_tilde(Wa, d['tc_a'], Ca, d['epsw'])
        Wtb, lamb = w_tilde(Wb, d['tc_b'], Cb, d['epsw'])
        for u, W0, W1, C, lm in (('a', Wa, Wt, Ca, lam), ('b', Wb, Wtb, Cb, lamb)):
            E = W1 - W0
            out['info'].append(dict(app=u, lam=lm, rel_change=float(E.norm() / W0.norm()),
                                    white_change=float(((E @ C) * E).sum() / ((W0 @ C) * W0).sum())))
        Wa, Wb = Wt, Wtb
    del d['tc_a'], d['tc_b']
    if d['rank'] == T.UNTIE:
        out['untied'] = (Wa.float(), Wb.float())
    else:
        t = T.ps_tie(Wa, Wb, int(d['rank']), Ca, Cb, T.PS_EPS)
        cast = lambda x: x.to(torch.float32).contiguous()
        out['Ws'] = cast(t.Ws)
        out['la'] = None if t.lora_a is None else (cast(t.lora_a[0]), cast(t.lora_a[1]))
        out['lb'] = None if t.lora_b is None else (cast(t.lora_b[0]), cast(t.lora_b[1]))
        out['J'], out['J_total'] = t.info['J'], t.info['J_total']
    out['rss_max_gb'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9
    torch.save(out, argv[2] + '.tmp')
    os.replace(argv[2] + '.tmp', argv[2])
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
