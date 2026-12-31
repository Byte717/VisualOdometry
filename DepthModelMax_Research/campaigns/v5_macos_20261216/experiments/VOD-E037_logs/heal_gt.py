"""VOD-E037 (Amendment 37): heal with teacher targets whose focal and metric scale are corrected by train-frame GT.

Usage (repository root, globalEnv):
    python -B .../VOD-E037_logs/heal_gt.py --gt-mode correct|identity run <the usual `heal run` arguments>

research_reset/vodepth is not edited. Three names of the imported heal module are replaced in this process only:
  TrainStream.sample  the original, which also remembers (sample index, frame, augmentation parameters)
  heads_loss          the original. With gradients enabled (the training loop is the only such caller) it arms the target
                      correction for the one call; without gradients (u0_head_terms: the weights rule) nothing changes
  teacher_raw         the original; if armed, its output goes through Corrector.target

Correction of one micro-sample (raw teacher output at the native head grid: u = x/z, v = y/z, log z, log scale l_T):
  f_T, t_T  moge_adapter.recover_depth (fov_x None, mask threshold 0.5) on the output decoded at the crop size (ch, cw)
            exactly as moge_adapter.decode does. Focals are relative to HALF THE IMAGE DIAGONAL of the crop.
  f_gt      fx / (sqrt(ch^2 + cw^2) / 2), fx = k[0, 0] x (width of the capped image)
  s         f_T / f_gt; target u, v = s u, s v. The solve fits f x/(z + t) = uv, so f_T / s = f_gt and t is unchanged.
  c         median over usable GT pixels of log Z_gt - (l_T + log(z_T + t_T)); target log scale l_T + c.
Example: f_T = 1.2, f_gt = 1.5 -> s = 0.8: x/z shrinks by 0.8 and the solve then needs f = 1.2 / 0.8 = 1.5.

GT pixels are moved to the prediction, never the reverse: native pixel centre (r + .5, c + .5) x capped/native size,
minus the crop origin; the crop pixel containing it is read (mirrored when the sample is flipped).
"""
import argparse
import csv
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Dict, Optional, Tuple

HERE = Path(__file__).resolve()


def find_repo() -> Path:
    for p in [Path(os.environ['E037_REPO'])] if os.environ.get('E037_REPO') else [*HERE.parents, Path.cwd()]:
        if (p / 'research_reset' / 'vodepth' / 'heal.py').is_file():
            return p.resolve()
    raise SystemExit('repository root not found (set E037_REPO)')


REPO = find_repo()
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from research_reset.models import moge_adapter as ma  # noqa: E402
from research_reset.vodepth import heal as H  # noqa: E402
from research_reset.vodepth import p1 as P  # noqa: E402
from research_reset.vodepth import teacher_eval as TE  # noqa: E402

VODEPTH_IDENTITY = '5191b9f7b90afa7139a49ea807b74719df09cb7659365bc4f69b5c3686e6438f'
MODES = ('correct', 'identity')
THRESHOLDS = dict(s_min=0.5, s_max=2.0, min_usable=200, mask_threshold=0.5, max_fallback_fraction=0.05)
S_FALLBACKS = ('solve_degenerate', 'solve_nonfinite', 's_range')        # s = 1 and c = 0
C_FALLBACK = 'few_usable'                                               # c = 0 only
CONFIG_FILE, SAMPLES_FILE, INVOCATIONS_FILE = 'gt_config.json', 'gt_samples.csv', 'gt_invocations.jsonl'
# s, c: applied. s_measured, c_measured: before identity mode or a fallback replaced them.
FIELDS = ['time', 'update', 'sample', 'frame', 'family', 'gt_mode', 'f_T', 't_T', 'f_gt', 's', 'c', 's_measured',
          'c_measured', 'usable', 'gt_in_crop', 'fallback', 'flip', 'crop', 'capped_hw', 'seconds']
SOLVE_GRID = (64, 64)                   # recover_focal_shift's downsample_size


class Refused(SystemExit):
    """Before the run starts."""


class GTRefused(PermissionError):
    """A frame whose ground truth may not be read. During a run heal records it: status failed, exit 1."""


# -- ground truth ------------------------------------------------------------------------------------------------------
class TrainGT:
    """GT depth and intrinsics of train frames. The role is taken from the manifest, the bucket is recomputed."""

    def __init__(self, manifest: Path):
        self.manifest = Path(manifest)
        self.records = {str(r['id']): r for r in P.read_records(self.manifest)}

    def check(self, frame) -> dict:
        r = self.records.get(frame.id)
        if r is None:
            raise GTRefused(f'GT refused: frame {frame.id} is not in {self.manifest}')
        roles = {TE.norm_split(v) for v in (frame.role, r.get('role'), r.get('split')) if v not in (None, '')}
        if roles != {'train'}:
            raise GTRefused(f'GT refused: frame {frame.id} has role {sorted(roles)}; only train frames may be read')
        why = TE.bucket_problem(r.get('family', r.get('dataset')), r.get('group', r.get('scene')), 'train',
                                r.get('bucket'))
        if why:
            raise GTRefused(f'GT refused: frame {frame.id}: {why}')
        want = Path(r['npz'])
        want = want if want.is_absolute() else self.manifest.parent / want
        if want.resolve() != Path(frame.path).resolve():
            raise GTRefused(f'GT refused: frame {frame.id} path {frame.path} is not the manifest file {want}')
        if r.get('depth_type', 'planar') != 'planar' or r.get('units', 'm') != 'm':
            raise GTRefused(f'GT refused: frame {frame.id} depth is {r.get("depth_type")} / {r.get("units")}')
        return r

    def load(self, frame) -> Tuple[np.ndarray, np.ndarray]:
        """(depth (h0, w0) in metres with NaN = invalid, k normalised by the image size)."""
        self.check(frame)                   # before the file is opened
        with np.load(frame.path, allow_pickle=False) as z:
            depth = np.asarray(z['depth'], np.float64)
            if 'valid' in z.files:
                depth = np.where(np.asarray(z['valid'], bool), depth, np.nan)
            k = np.asarray(z['k'], np.float64)
        return depth, k


def capped_size(h0: int, w0: int, max_area: int) -> Tuple[int, int]:
    """harness.rgb_input's size rule."""
    f = min(1.0, math.sqrt(max_area / (h0 * w0))) if max_area else 1.0
    return (h0, w0) if f >= 1.0 else (int(round(h0 * f)), int(round(w0 * f)))


def gt_focal(k: np.ndarray, capped_w: int, ch: int, cw: int) -> float:
    """fx over half the crop's diagonal. A flip and the resize to the token grid do not change it."""
    return float(k[0, 0]) * capped_w / (0.5 * math.hypot(ch, cw))


def map_gt(depth: np.ndarray, capped_hw, crop, flip: bool) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(row, column, depth) in the augmented crop of every finite positive GT pixel that falls inside it."""
    h0, w0 = depth.shape
    h, w = capped_hw
    y0, x0, ch, cw = crop
    r, c = np.nonzero(np.isfinite(depth) & (depth > 0))
    i = np.floor((r + 0.5) * h / h0 - y0).astype(np.int64)
    j = np.floor((c + 0.5) * w / w0 - x0).astype(np.int64)
    keep = (i >= 0) & (i < ch) & (j >= 0) & (j < cw)
    i, j = i[keep], j[keep]
    return i, (cw - 1 - j if flip else j), depth[r[keep], c[keep]]


# -- teacher readout and correction ------------------------------------------------------------------------------------
def decode_raw(raw: dict, hw: Tuple[int, int]) -> Tuple[torch.Tensor, Optional[torch.Tensor], torch.Tensor]:
    """moge_adapter.decode after the heads: bilinear resize of the RAW outputs to hw, then the 'exp' remap and the
    sigmoid. On CPU in fp32."""
    p = raw['points'].detach().float().cpu()
    if p.shape[0] != 1:
        raise ValueError(f'one image per micro-sample expected, got batch {p.shape[0]}')
    p = F.interpolate(p, hw, mode='bilinear', align_corners=False).permute(0, 2, 3, 1)
    z = torch.exp(p[..., 2:])
    mask = raw.get('mask')
    if mask is not None:
        mask = F.interpolate(mask.detach().float().cpu(), hw, mode='bilinear', align_corners=False).squeeze(1).sigmoid()
    return torch.cat([p[..., :2] * z, z], dim=-1), mask, raw['log_scale'].detach().float().cpu()


def solve(raw: dict, hw: Tuple[int, int], mask_threshold: float = 0.5) -> dict:
    """The U readout of raw outputs: focal, shift, z + t, mask, and why it failed ('' if it did not)."""
    points, mask, log_scale = decode_raw(raw, hw)
    mask_bin = torch.ones(points.shape[:3], dtype=torch.bool) if mask is None else mask > mask_threshold
    out = dict(focal=math.nan, shift=math.nan, z_rel=None, mask=mask_bin[0].numpy(), log_scale=float(log_scale[0]),
               failure='')
    if int((F.interpolate(mask_bin[:, None].float(), SOLVE_GRID, mode='nearest') > 0).sum()) < 2:
        out['failure'] = 'solve_degenerate'     # recover_focal_shift returns focal 1, shift 0 without solving
        return out
    try:
        r = ma.recover_depth(points, mask, log_scale, fov_x=None, mask_threshold=mask_threshold)
    except (ValueError, FloatingPointError, np.linalg.LinAlgError):     # scipy refuses non-finite residuals
        out['failure'] = 'solve_nonfinite'
        return out
    out.update(focal=float(r['focal'].reshape(-1)[0]), shift=float(r['shift'].reshape(-1)[0]),
               z_rel=r['z_rel'][0].double().numpy())
    if not (math.isfinite(out['focal']) and math.isfinite(out['shift'])):
        out['failure'] = 'solve_nonfinite'
    return out


def measure(raw: dict, depth: np.ndarray, k: np.ndarray, params: dict, th: dict = THRESHOLDS) -> dict:
    """s and c of one micro-sample with the registered fallbacks (module docstring)."""
    y0, x0, ch, cw = (int(v) for v in params['crop'])
    h, w = (int(v) for v in params['capped_hw'])
    if capped_size(*depth.shape, TE.MAX_AREA) != (h, w):
        raise ValueError(f'GT grid {depth.shape} does not give the capped image {(h, w)}')
    f_gt = gt_focal(k, w, ch, cw)
    if not (math.isfinite(f_gt) and f_gt > 0):
        raise ValueError(f'ground-truth focal {f_gt}')
    sol = solve(raw, (ch, cw), th['mask_threshold'])
    s = sol['focal'] / f_gt
    m = dict(f_T=sol['focal'], t_T=sol['shift'], f_gt=f_gt, s_measured=s, c_measured=math.nan, s=1.0, c=0.0, usable=0,
             gt_in_crop=0, fallback=sol['failure'])
    i, j, z_gt = map_gt(depth, (h, w), (y0, x0, ch, cw), bool(params['flip']))
    m['gt_in_crop'] = int(len(z_gt))
    if sol['z_rel'] is not None:
        z = sol['z_rel'][i, j]
        ok = sol['mask'][i, j] & np.isfinite(z) & (z > 0)
        m['usable'] = int(ok.sum())
        if m['usable']:
            m['c_measured'] = float(np.median(np.log(z_gt[ok]) - (sol['log_scale'] + np.log(z[ok]))))
    if m['fallback']:
        return m
    if not th['s_min'] <= s <= th['s_max']:
        m['fallback'] = 's_range'
        return m
    m['s'] = s
    if m['usable'] < th['min_usable']:
        m['fallback'] = C_FALLBACK
        return m
    m['c'] = m['c_measured']
    return m


def corrected(raw: dict, s: float, c: float) -> dict:
    """(s u, s v, log z), log scale + c; every other output is the same object."""
    scale = raw['points'].new_tensor([s, s, 1.0]).view(1, 3, 1, 1)
    return dict(raw, points=raw['points'] * scale, log_scale=raw['log_scale'] + c)


# -- the in-memory patch -----------------------------------------------------------------------------------------------
def read_samples(path: Path) -> Dict[int, dict]:
    """Rows by sample index. A resumed run repeats samples after its last checkpoint: the last row counts."""
    if not Path(path).is_file():
        return {}
    with open(path, newline='') as fh:
        return {int(r['sample']): r for r in csv.DictReader(fh) if r.get('seconds')}


class Corrector:
    def __init__(self, mode: str, gt: TrainGT, out: Path, accum: int, updates: int):
        if mode not in MODES:
            raise ValueError(f'--gt-mode {mode!r} not in {MODES}')
        self.mode, self.gt, self.accum = mode, gt, int(accum)
        self.planned = int(updates) * int(accum)
        path = Path(out) / SAMPLES_FILE
        self.s_fallback = {i: r['fallback'] in S_FALLBACKS for i, r in read_samples(path).items()}
        self.sink = P.CsvSink(path, FIELDS)
        self.pending = None                 # (sample, frame, params) of the last TrainStream.sample call
        self.armed = None                   # the same, during one gradient heads_loss call
        self.saved = None

    def install(self) -> None:
        if self.saved is not None:
            raise RuntimeError('already installed')
        self.saved = dict(sample=H.TrainStream.sample, heads_loss=H.heads_loss, teacher_raw=H.teacher_raw)
        me, saved = self, self.saved

        def sample(stream, s):
            frame, x, params = saved['sample'](stream, s)
            me.pending = (int(s), frame, params)
            return frame, x, params

        def heads_loss(student, teacher, heads, x, image_hw, *args, **kw):
            if not torch.is_grad_enabled():
                return saved['heads_loss'](student, teacher, heads, x, image_hw, *args, **kw)
            pending, me.pending = me.pending, None
            if pending is None:
                raise RuntimeError('heads_loss with gradients, but no train sample was drawn for it')
            if tuple(image_hw) != tuple(pending[2]['crop'][2:]):
                raise RuntimeError(f'heads_loss image size {image_hw} is not the crop of sample {pending[0]}')
            me.armed = pending
            try:
                res = saved['heads_loss'](student, teacher, heads, x, image_hw, *args, **kw)
                if me.armed is not None:
                    raise RuntimeError('heads_loss did not call the patched teacher_raw')
                return res
            finally:
                me.armed = None

        def teacher_raw(*args, **kw):
            raw = saved['teacher_raw'](*args, **kw)
            if me.armed is None:
                return raw
            (s, frame, params), me.armed = me.armed, None
            return me.target(raw, s, frame, params)

        H.TrainStream.sample, H.heads_loss, H.teacher_raw = sample, heads_loss, teacher_raw

    def uninstall(self) -> None:
        if self.saved is not None:
            H.TrainStream.sample = self.saved['sample']
            H.heads_loss, H.teacher_raw = self.saved['heads_loss'], self.saved['teacher_raw']
            self.saved = None

    def target(self, raw: dict, s: int, frame, params: dict) -> dict:
        t0 = time.time()
        with torch.no_grad():
            m = measure(raw, *self.gt.load(frame), params)
            if self.mode == 'identity':
                m.update(s=1.0, c=0.0)
                tgt = raw
            else:
                tgt = corrected(raw, m['s'], m['c'])
        self.sink.write(dict(m, time=H._now(), update=s // self.accum + 1, sample=s, frame=frame.id,
                             family=frame.dataset, gt_mode=self.mode, flip=int(bool(params['flip'])),
                             crop=' '.join(str(int(v)) for v in params['crop']),
                             capped_hw=' '.join(str(int(v)) for v in params['capped_hw']), seconds=time.time() - t0))
        self.s_fallback[s] = m['fallback'] in S_FALLBACKS
        n, limit = sum(self.s_fallback.values()), THRESHOLDS['max_fallback_fraction'] * self.planned
        if n > limit:
            raise H.Stop('stopped', f'{n} micro-samples fell back to s = 1, more than {limit:g} (5 % of the '
                         f'{self.planned} planned)', dict(sample=s, frame=frame.id, s_fallbacks=n))
        return tgt


# -- run records -------------------------------------------------------------------------------------------------------
def gt_config(mode: str, args) -> dict:
    return dict(registration='VOD-PREREG Amendment 37', gt_mode=mode, thresholds=THRESHOLDS,
                driver_sha256=hashlib.sha256(HERE.read_bytes()).hexdigest(), vodepth_identity=VODEPTH_IDENTITY,
                manifest_sha256=hashlib.sha256(Path(args.manifest).read_bytes()).hexdigest(),
                max_area=TE.MAX_AREA, accum=int(args.accum), updates=int(args.updates))


def prepare(out: Path, cfg: dict, resume: bool) -> None:
    """Writes gt_config.json, or checks that it is unchanged."""
    path = out / CONFIG_FILE
    if path.is_file():
        old = json.loads(path.read_text())
        diff = sorted(k for k in set(old) | set(cfg) if old.get(k) != cfg.get(k))
        if diff:
            raise Refused(f'{path}: differs from this invocation in {diff}; refused')
        if not resume and read_samples(out / SAMPLES_FILE):
            raise Refused(f'{out} already holds trained samples; pass --resume')
        return
    if resume or (out / 'train_log.csv').exists():
        raise Refused(f'{out} has no {CONFIG_FILE}: it was not started by this driver; refused')
    out.mkdir(parents=True, exist_ok=True)
    P.atomic_json(path, cfg)


def check_args(args) -> None:
    if args.cmd != 'run':
        raise Refused(f'this driver only runs `heal run`, not {args.cmd!r}')
    for k, want in (('objective', 'heads'), ('trunk_source', 'moge-vitl')):
        if getattr(args, k) != want:
            raise Refused(f'--{k.replace("_", "-")} must be {want}, got {getattr(args, k)}')


def main(argc: int, *argv: str) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0], allow_abbrev=False)
    ap.add_argument('--gt-mode', required=True, choices=MODES)
    mine, rest = ap.parse_known_args(list(argv[1:]))
    args = H.build_parser().parse_args(rest)
    check_args(args)
    got = TE.vodepth_digest()['combined']
    if got != VODEPTH_IDENTITY:
        raise Refused(f'vodepth identity {got} != {VODEPTH_IDENTITY}')
    out = Path(args.exp_dir)
    prepare(out, gt_config(mine.gt_mode, args), bool(args.resume))
    with open(out / INVOCATIONS_FILE, 'a') as fh:       # heal's own command.txt names heal, not this driver
        fh.write(json.dumps(dict(time=H._now(), argv=[sys.executable, *argv])) + '\n')
    cor = Corrector(mine.gt_mode, TrainGT(Path(args.manifest)), out, args.accum, args.updates)
    cor.install()
    try:
        return H.main(1 + len(rest), str(HERE), *rest)
    finally:
        cor.uninstall()
        cor.sink.close()


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
