"""X38 P2(b) shifted-B control, the training-pool offset k (Y2; P2_RULES.md v3 sections 6-7; lead's decision on P2 review F2, 2026-12-29).
k = the median over the training pool's photos of o_i, the per-photo log-scale offset of L's stored labels over B's:
    o_i = median over the pixels valid in both labels of (logd_L - logd_B)      (camera U labels, the 512-px grid both share; ln units)
The pool is the trainer's own (train_student.StudentData with the given config: split train, the web shard span, the exclusion lists, the dev
manifest's exclusions, both labels present, the first max_photos in hash order), so no dev photo enters. Its digest is printed and must equal the
P2 runs' run_info.json pool_digest. p2_closure.py --k=<this json> then scores B+k: B's per-photo signed e on the dev tier shifted by k.
CPU only; reads labels, not images. Environment: NG and NG_DEV_MANIFEST as for train.sbatch.
usage: python p2_offset.py --config=configs/p2b_vitl_to_vitb.json --out=<json> [--L=moge2] [--B=moge2_vitb] [--cam=U] [--min-px=64] [--max=<n>]
       writes <json> (k, quantiles, counts, pool digest, config sha256) and <json minus .json>.photos.json.gz (key, o_i per photo)."""
import gzip
import hashlib
import io
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import train_student as T  # noqa: E402


def label(reader, key: str, name: str):
    """(logd float32, valid bool) of one stored label, read straight from its tar (as ShardReader.load, without the image)."""
    sid = reader.shard[key]
    at = reader.lab.get(sid, {}).get(name, {}).get(f'{key}.npz')
    if at is None:
        return None
    with np.load(io.BytesIO(reader._read(reader.root / 'labels' / name / f'shard-{sid:06d}.tar', *at)), allow_pickle=False) as z:
        return z['logd'].astype(np.float32), z['valid'].astype(bool)


def offsets(cfg: dict, L: str, B: str, cam: str = 'U', min_px: int = 64, limit=None):
    """{'keys', 'o', 'skipped' {reason: n}, 'pool', 'digest', 'report'} over the first source's pool (the P2 configs have one source)."""
    data = T.StudentData(cfg, None)
    reader, keys = data.readers[0], data.items[0]
    use = keys[:int(limit)] if limit else keys
    out_k, out_o, skipped = [], [], {}
    for key in use:
        a, b = label(reader, key, f'{L}_{cam}'), label(reader, key, f'{B}_{cam}')
        why = None if a is not None and b is not None else 'missing_label'
        if why is None and a[0].shape != b[0].shape:
            why = 'grid_mismatch'
        if why is None:
            m = a[1] & b[1] & np.isfinite(a[0]) & np.isfinite(b[0])
            if m.sum() < min_px:
                why = 'too_few_common_pixels'
        if why:
            skipped[why] = skipped.get(why, 0) + 1
            continue
        out_k.append(key)
        out_o.append(float(np.median(a[0][m].astype(np.float64) - b[0][m].astype(np.float64))))
    return dict(keys=out_k, o=np.array(out_o), skipped=skipped, pool=len(keys), digest=data.digest(), report=data.report)


def summary(res: dict, L: str, B: str, cam: str, cfg_path: str) -> dict:
    o = res['o']
    q = np.percentile(o, [5, 25, 50, 75, 95]).tolist() if o.size else None
    return dict(k=float(np.median(o)) if o.size else None, L=L, B=B, cam=cam, photos=int(o.size), pool=res['pool'], pool_digest=res['digest'],
                skipped=res['skipped'], mean=float(o.mean()) if o.size else None, sd=float(o.std(ddof=1)) if o.size > 1 else None,
                quantiles_5_25_50_75_95=q, config=os.path.abspath(cfg_path), config_sha256=hashlib.sha256(open(cfg_path, 'rb').read()).hexdigest(),
                pool_report=res['report'], definition='k = median_i o_i, o_i = median over pixels valid in both labels of (logd_L - logd_B)')


def opt(argv, k, d=None): return next((a.split('=', 1)[1] for a in argv if a.startswith(f'--{k}=')), d)


def main(argc: int, *argv: str) -> int:
    cfg_path, out = opt(argv, 'config'), opt(argv, 'out')
    if not cfg_path or not out:
        print(__doc__)
        return 2
    L, B, cam = opt(argv, 'L', 'moge2'), opt(argv, 'B', 'moge2_vitb'), opt(argv, 'cam', 'U')
    t0 = time.time()
    cfg = T.load_config(cfg_path)
    res = offsets(cfg, L, B, cam, int(opt(argv, 'min-px', '64')), opt(argv, 'max'))
    s = summary(res, L, B, cam, cfg_path) | dict(seconds=round(time.time() - t0, 1))
    json.dump(s, open(out, 'w'), indent=1)
    with gzip.open(out[:-5] + '.photos.json.gz' if out.endswith('.json') else out + '.photos.json.gz', 'wt') as fh:
        json.dump({'keys': res['keys'], 'o': [round(float(x), 6) for x in res['o']]}, fh)
    print(f'k = {s["k"]} (median of {s["photos"]} per-photo offsets of {L}_{cam} over {B}_{cam}; pool {s["pool"]}, digest {s["pool_digest"][:16]}; '
          f'skipped {s["skipped"]}); quantiles 5/25/50/75/95 {s["quantiles_5_25_50_75_95"]}; {s["seconds"]} s')
    return 0 if s['photos'] else 1


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
