"""Decompose the P2(a) probe's step-0 gap between the teacher's prediction on a training-style view and its own stored label (Y2, X38).

usage: python p2a_gap.py --config configs/p2a_selfdistill_vitb.json --workspace W --out J [--set k=json ...] [--n 40] [--device cuda]

The probe (train_student.py Trainer.probe) compares the model on a full-frame view of the photo (probe.area px, probe.tokens tokens,
fp32) with the stored label warped to that view. The stored label went through: (L) the teacher on the photo at its stored size,
label tokens (3600 = the top of MoGe-2's range, label.py's default), fp32, MoGe's infer (own focal and shift, metric scale, mask > 0.5);
(R) shards.resize_log_depth to 512 px on the long side; (H) float16 storage; (W) augment.apply's warp to the view. Per photo, on the
view grid, with d(a, b) = mean |a - b| of log depth over the pixels valid in every map compared:
  total      d(M_fp32(view, probe tokens), W(stored))                      = the probe's target_abs_log at step 0
  fp16       d(W(stored), W(R(L) in fp32))
  resample   d(W(R(L)), W(L))                                              512-px label vs the label at the photo size
  input_res  d(M_fp32(view, label tokens), W(L))                           the photo at its size vs the view (same tokens)
  tokens     d(M_fp32(view, probe tokens), M_fp32(view, label tokens))
  bf16       d(M_train(view, probe tokens), M_fp32(view, probe tokens))    M_train = the student's training forward (bf16 encoder)
Each d is also split into a global part |median(a - b)| (a log-scale offset) and the rest d(a - median, b) (shape).
Further views (the same chain's total, and the teacher on the view against the warped full-size label): a centred crop and a rotated
'warp' crop at area_frac 0.5, and the extremes of the training view range (area, tokens). Also checks that (L) -> (R) -> (H) reproduces
the stored label (else the label weights or settings differ from the ones assumed here)."""
import argparse
import json
import math
import statistics as st
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import augment  # noqa: E402
import shards  # noqa: E402
import train_student as T  # noqa: E402


def d_split(a, b, m):
    """(mean |a - b|, |median(a - b)|, mean |a - b - median|) over mask m."""
    if not m.any():
        return (math.nan,) * 3
    x = (a - b)[m]
    med = float(np.median(x))
    return float(np.abs(x).mean()), abs(med), float(np.abs(x - med).mean())


def main(argc: int, *argv: str) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--config', required=True)
    ap.add_argument('--workspace', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--set', action='append', default=[])
    ap.add_argument('--n', type=int, default=40)
    ap.add_argument('--label-tokens', type=int, default=3600)
    ap.add_argument('--device')
    a = ap.parse_args(argv[1:])
    cfg = T.load_config(a.config, a.set + ['probe.n=0', 'checkpoint_every=0', 'data.num_workers=0'])
    tr = T.Trainer(cfg, Path(a.workspace), a.device)
    dev = tr.device
    teacher = tr.eval_model.to(dev).eval()                       # fp32 copy of the initial weights (as the probe)
    train_fwd = tr.base.eval()                                   # the student's training forward (MoGe mixed precision on CUDA)
    ptok, parea = int(cfg['probe']['tokens']), float(cfg['probe']['area'])
    aug0 = {**cfg['augment'], 'area_frac': [1.0, 1.0], 'flip': 0.0, 'jitter': False}
    lo_area, hi_area = cfg['augment']['image_area']
    lo_tok, hi_tok = cfg['augment']['tokens']
    teach_name = cfg['target']['mode'].split(':', 1)[1]

    def view_hw(area, W0, H0):
        r = W0 / H0
        return max(14, int(round((area / r) ** 0.5))), max(14, int(round((area * r) ** 0.5)))

    @torch.no_grad()
    def predict(model, img_u8, tokens):
        x = torch.from_numpy(np.ascontiguousarray(img_u8)).permute(2, 0, 1).float()[None].to(dev) / 255
        ld, ok, lt = T.metric_log_depth(model(x, num_tokens=int(tokens)))
        return ld[0].float().cpu().numpy(), ok[0].cpu().numpy()

    rows = []
    n = min(a.n, len(tr.data.items[0]))
    for i in range(n):
        rec = tr.data.load(0, i)
        rgb = rec['image']
        H0, W0 = rgb.shape[:2]
        tgt = tr.data.target_for(0, rec, 0)
        lab = next(v for k, v in rec['labels'].items() if k.startswith(teach_name + '_'))
        with torch.no_grad():                                    # (L): label.py's call (models.py MoGeLike.predict)
            x = torch.from_numpy(rgb).to(dev).permute(2, 0, 1).float() / 255
            o = teacher.infer(x, num_tokens=a.label_tokens, apply_mask=False, use_fp16=False)
            dn = o['depth'].float().cpu().numpy()
            vn = np.isfinite(dn) & (dn > 0) & (o['mask'].float().cpu().numpy() > 0.5)
        Ln = np.where(vn, np.log(np.where(vn, dn, 1.0)), 0.0).astype(np.float32)
        R32, vR = shards.resize_log_depth(Ln, vn, shards.label_size(H0, W0))
        R16 = R32.astype(np.float16).astype(np.float32)
        both = vR & lab['valid']
        repro = dict(valid_agree=float((vR == lab['valid']).mean()), max_abs=float(np.abs(R16 - lab['logd'])[both].max()) if both.any() else math.nan,
                     mean_abs=float(np.abs(R16 - lab['logd'])[both].mean()) if both.any() else math.nan)
        neg_n = np.zeros_like(vn)
        targets = {'stored': tgt, 'R32': {**tgt, 'logd': R32, 'valid': vR, 'neg': np.zeros_like(vR)},
                   'L': {**tgt, 'logd': Ln, 'valid': vn, 'neg': neg_n}}
        row = {'key': rec['key'], 'hw_photo': [H0, W0], 'repro': repro}

        def warp_all(area, augc, seed):
            hw = view_hw(area, W0, H0)
            vs = {k: augment.apply(rgb, t, hw, np.random.default_rng(seed), augc) for k, t in targets.items()}
            boxes = {k: tuple(np.round(v['box'], 9)) for k, v in vs.items()}
            if len(set(boxes.values())) != 1:
                raise RuntimeError(f'{rec["key"]}: views differ between label variants: {boxes}')
            return vs, hw

        # full-frame probe view: the whole chain
        vs, hw = warp_all(parea, aug0, 0)
        img = vs['stored']['image']
        m25, ok25 = predict(teacher, img, ptok)
        m36, ok36 = predict(teacher, img, a.label_tokens)
        mb, okb = predict(train_fwd, img, ptok)
        W = {k: (v['logd'], v['valid']) for k, v in vs.items()}
        common = ok25 & ok36 & okb & W['stored'][1] & W['R32'][1] & W['L'][1]
        row['probe_view'] = {'hw': list(hw), 'common_frac': float(common.mean()),
                             'total': d_split(m25, W['stored'][0], common), 'fp16': d_split(W['stored'][0], W['R32'][0], common),
                             'resample': d_split(W['R32'][0], W['L'][0], common), 'input_res': d_split(m36, W['L'][0], common),
                             'tokens': d_split(m25, m36, common), 'bf16': d_split(mb, m25, common),
                             'total_probe_mask': d_split(m25, W['stored'][0], ok25 & W['stored'][1]),
                             'train_fwd_vs_stored': d_split(mb, W['stored'][0], okb & W['stored'][1])}
        # crops and the training range extremes: the teacher (training forward) against the warped stored and full-size labels
        extra = {'crop_centred_0.5': (parea, {**aug0, 'area_frac': [0.5, 0.5], 'crop': 'centred'}, 1, ptok),
                 'crop_warp_0.5': (parea, {**aug0, 'area_frac': [0.5, 0.5], 'crop': 'warp'}, 1, ptok),
                 'range_low': (lo_area, aug0, 0, lo_tok), 'range_high': (hi_area, aug0, 0, hi_tok),
                 'range_low_area_high_tokens': (lo_area, aug0, 0, hi_tok)}
        for name, (area, augc, seed, tok) in extra.items():
            vs, hw = warp_all(area, augc, seed)
            img = vs['stored']['image']
            mf, okf = predict(teacher, img, tok)
            mt, okt = predict(train_fwd, img, tok)
            c = okf & okt & vs['stored']['valid'] & vs['L']['valid']
            row[name] = {'hw': list(hw), 'tokens': tok, 'box': [float(b) for b in vs['stored']['box']], 'common_frac': float(c.mean()),
                         'fp32_vs_stored': d_split(mf, vs['stored']['logd'], c), 'fp32_vs_L': d_split(mf, vs['L']['logd'], c),
                         'train_fwd_vs_stored': d_split(mt, vs['stored']['logd'], c)}
        rows.append(row)
        pv = row['probe_view']
        print(f"{i:3d} {rec['key'][:28]:28s} photo {W0}x{H0} repro max {repro['max_abs']:.4f} agree {repro['valid_agree']:.4f} | total {pv['total'][0]:.4f} "
              f"fp16 {pv['fp16'][0]:.4f} resample {pv['resample'][0]:.4f} input_res {pv['input_res'][0]:.4f} tokens {pv['tokens'][0]:.4f} "
              f"bf16 {pv['bf16'][0]:.4f}", flush=True)

    def agg(sel):
        out = {}
        for sec in ['probe_view', 'crop_centred_0.5', 'crop_warp_0.5', 'range_low', 'range_high', 'range_low_area_high_tokens']:
            keys = [k for k, v in sel[0][sec].items() if isinstance(v, tuple)]
            out[sec] = {k: {'mean_abs': st.mean(r[sec][k][0] for r in sel), 'scale_offset': st.mean(r[sec][k][1] for r in sel),
                            'shape': st.mean(r[sec][k][2] for r in sel)} for k in keys}
        out['repro'] = {'max_abs': max(r['repro']['max_abs'] for r in sel), 'valid_agree_min': min(r['repro']['valid_agree'] for r in sel)}
        return out

    res = {'n': len(rows), 'device': torch.cuda.get_device_name(dev) if dev.type == 'cuda' else str(dev), 'bf16_train_forward': tr.bf16,
           'probe': {'area': parea, 'tokens': ptok}, 'label_tokens': a.label_tokens, 'teacher': teach_name, 'code': T.code_digest(),
           'all': agg(rows), 'first8': agg(rows[:8]), 'rows': rows}
    Path(a.out).write_text(json.dumps(res, indent=1))
    print(json.dumps({'all': res['all'], 'first8': res['first8']['probe_view']}, indent=1))
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
