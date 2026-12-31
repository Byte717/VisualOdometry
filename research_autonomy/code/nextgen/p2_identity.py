"""X38 P2(a) weight identity (Y2; P2_RULES.md v3 section 6; lead's decision on P2 review F1, 2026-12-29). The raw weights ('model') and the EMA
('ema' -> shadow) of a train_student.py checkpoint, or the EMA of an exported ema_model.pt, against the initial weights (a MoGe checkpoint's
'model'). Every tensor is compared in float64; an element passes when
    |theta - theta0| <= 2^-8 max(|theta0|, 1e-6)        (half a bf16 step relative to theta0; the floor covers weights at 0)
A tensor missing from, or extra to, the initial state fails ('module.' / '_orig_mod.' prefixes and 'n_averaged' are ignored, as in evaluate.py).
Printed per state: tensors, elements, max |d|, max relative |d| (and in units of the tolerance), the worst tensor, elements over tolerance,
tensors exactly equal. PASS = every state passes.
usage: python p2_identity.py <checkpoint.pt> <initial model.pt> [--out=<json>]        exit 0 = PASS, 1 = FAIL, 2 = usage"""
import hashlib
import json
import os
import sys

import torch

TOL, FLOOR = 2.0 ** -8, 1e-6


def clean(sd: dict) -> dict:
    out = {}
    for k, v in sd.items():
        for p in ('module.', '_orig_mod.'):
            k = k[len(p):] if k.startswith(p) else k
        if k != 'n_averaged':
            out[k] = v
    return out


def states(ck: dict) -> dict:
    if ck.get('ema') is True:                                    # train_student.export_ema: the EMA weights only
        return {'ema': ck['model']}
    out = {'model': ck['model']}
    if isinstance(ck.get('ema'), dict):
        out['ema'] = ck['ema']['shadow']
    return out


def compare(sd: dict, ref: dict) -> dict:
    sd, ref = clean(sd), clean(ref)
    missing, extra = sorted(set(ref) - set(sd)), sorted(set(sd) - set(ref))
    o = dict(tensors=0, elements=0, max_abs=0.0, max_rel=0.0, worst=None, over=0, exact_tensors=0, missing=missing, extra=extra)
    for k in sorted(set(ref) & set(sd)):
        a, b = sd[k].detach().double(), ref[k].detach().double()
        if a.shape != b.shape:
            o['extra'].append(f'{k}: shape {tuple(a.shape)} vs {tuple(b.shape)}')
            continue
        d = (a - b).abs()
        r = d / b.abs().clamp_min(FLOOR)
        o['tensors'] += 1
        o['elements'] += d.numel()
        o['exact_tensors'] += int(bool((d == 0).all()))
        o['over'] += int((r > TOL).sum())
        if d.numel() and float(r.max()) > o['max_rel']:
            o['max_rel'], o['worst'] = float(r.max()), k
        o['max_abs'] = max(o['max_abs'], float(d.max()) if d.numel() else 0.0)
    o['max_rel_in_tol'] = o['max_rel'] / TOL
    o['pass'] = not missing and not o['extra'] and o['over'] == 0 and o['tensors'] > 0
    return o


def sha(path: str) -> str:
    h = hashlib.sha256()
    with open(path, 'rb') as fh:
        for b in iter(lambda: fh.read(1 << 22), b''):
            h.update(b)
    return h.hexdigest()


def opt(argv, k, d=None): return next((a.split('=', 1)[1] for a in argv if a.startswith(f'--{k}=')), d)


def main(argc: int, *argv: str) -> int:
    paths = [a for a in argv[1:] if not a.startswith('--')]
    if len(paths) != 2:
        print(__doc__)
        return 2
    ck = torch.load(paths[0], map_location='cpu', weights_only=True)
    ref = torch.load(paths[1], map_location='cpu', weights_only=True)
    ref = ref['model'] if isinstance(ref.get('model'), dict) else ref
    res = dict(checkpoint=os.path.abspath(paths[0]), checkpoint_sha256=sha(paths[0]), init=os.path.abspath(paths[1]), init_sha256=sha(paths[1]),
               step=ck.get('step'), tolerance=f'|d| <= 2^-8 max(|theta0|, {FLOOR})', states={n: compare(sd, ref) for n, sd in states(ck).items()})
    res['pass'] = all(v['pass'] for v in res['states'].values())
    for n, v in res['states'].items():
        print(f'{n}: {v["tensors"]} tensors, {v["elements"]} elements; max |d| {v["max_abs"]:.3e}, max relative {v["max_rel"]:.3e} '
              f'({v["max_rel_in_tol"]:.3g} x tolerance) at {v["worst"]}; {v["over"]} over tolerance; {v["exact_tensors"]} tensors exactly equal; '
              f'missing {len(v["missing"])}, extra {len(v["extra"])}: {"PASS" if v["pass"] else "FAIL"}')
    print(f'identity (step {res["step"]}): {"PASS" if res["pass"] else "FAIL"}')
    if opt(argv, 'out'):
        json.dump(res, open(opt(argv, 'out'), 'w'), indent=1)
    return 0 if res['pass'] else 1


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
