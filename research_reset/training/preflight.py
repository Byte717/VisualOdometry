"""Automated startup check (10-20 minutes on a GPU host once dependencies, data and weights are staged).  Stops at the FIRST blocking failure, keeps the log and
writes `preflight_report.json` with the blocker, so that no paid time is spent debugging.  The same code runs on CPU (`device=cpu quick=1`) as an integration test.

    python -m research_reset.training.preflight data_root=<prepared root> out=<run dir> device=cuda [config=configs/experiment_E1.json] [usd_per_hour=1.99] [max_usd=60] [quick=1]

Checks, in order: environment/GPU/memory -> weights checksum -> data manifest + real instances decode -> real training batches -> inference parity against CPU references
(fixtures/parity) in fp32 and fp16 autocast -> forward/backward finite -> selective freezing -> bf16 mixed precision (CUDA) vs fp32 -> optimizer update + EMA ->
checkpoint save / resume equivalence -> throughput of the COMPLETE training step for B1, B1x, E (warm-up excluded; batch/checkpointing chosen by what fits in memory) ->
dev-evaluation time -> projected runtime and cost of every tier of the experiment.  Nothing here claims CUDA correctness beyond the checks it actually runs on the host.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import platform
import shutil
import subprocess
import sys
import time
import traceback
from pathlib import Path
from typing import Callable, Dict, List

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np  # noqa: E402
import torch  # noqa: E402

from research_reset.training import compat  # noqa: E402


class Blocker(Exception):
    pass


class Report:
    def __init__(self, out: Path):
        self.out, self.checks, self.t0 = out, [], time.time()
        self.log_path = out / 'preflight.log'
        self.data: Dict = {'created': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), 'checks': self.checks, 'passed': False, 'blocker': None}

    def log(self, *m):
        line = time.strftime('%H:%M:%S ') + ' '.join(str(x) for x in m)
        print(line, flush=True)
        with open(self.log_path, 'a') as f:
            f.write(line + '\n')

    def run(self, name: str, fn: Callable[[], Dict]) -> Dict:
        t = time.time()
        self.log(f'--> {name}')
        try:
            r = fn() or {}
            status = r.pop('status', 'PASS')
        except Blocker as e:
            r, status = {'reason': str(e)}, 'FAIL'
        except Exception as e:
            r, status = {'reason': f'{type(e).__name__}: {e}', 'trace': traceback.format_exc()[-2000:]}, 'FAIL'
        rec = {'name': name, 'status': status, 'seconds': round(time.time() - t, 1), **r}
        self.checks.append(rec)
        self.log(f'    {status} ({rec["seconds"]} s) ' + json.dumps({k: v for k, v in r.items() if k not in ('trace',)}, default=str)[:600])
        self.save()
        if status == 'FAIL':
            self.data['blocker'] = {'check': name, **r}
            self.finish(False)
            raise SystemExit(f'PREFLIGHT BLOCKED at "{name}": {r.get("reason")}\nSee {self.log_path}. Stop here; do not debug on a paid machine.')
        return rec

    def save(self):
        self.data['elapsed_s'] = round(time.time() - self.t0, 1)
        tmp = self.out / 'preflight_report.json.tmp'
        tmp.write_text(json.dumps(self.data, indent=1, default=str))
        tmp.replace(self.out / 'preflight_report.json')

    def finish(self, passed: bool):
        self.data['passed'] = passed
        self.save()


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 22), b''):
            h.update(b)
    return h.hexdigest()


def main(argc: int, *argv: str) -> int:
    a = dict(x.split('=', 1) for x in argv[1:] if '=' in x)
    out = Path(a['out']); out.mkdir(parents=True, exist_ok=True)
    data_root = Path(a['data_root'])
    device = a.get('device', 'cuda' if torch.cuda.is_available() else 'cpu')
    quick = a.get('quick') == '1' or device == 'cpu'
    exp_path = Path(a.get('config', ROOT / 'research_reset/configs/experiment_E1.json'))
    exp = json.loads(exp_path.read_text())
    rate, max_usd = float(a.get('usd_per_hour', 0)), float(a.get('max_usd', 0))
    R = Report(out)
    R.data.update({'device': device, 'quick': quick, 'experiment': exp['id'], 'config_sha256': hashlib.sha256(exp_path.read_bytes()).hexdigest()[:16]})
    compat.install()
    import research_reset.training.run_experiment as RE
    from research_reset.training import trainer as TR
    ck = Path(RE.primary_checkpoint(exp, a))
    backbone = exp.get('backbone', 'vitb')
    if quick:                                           # CPU integration mode: tiny global batch and token counts (logic only; timings are meaningless for planning)
        exp['training']['global_batch'] = int(a.get('global_batch', 2))
        exp['training']['num_tokens_range'] = [256, 320]
    gb = exp['training']['global_batch']
    cuda = device.startswith('cuda')
    if device == 'cpu':
        torch.set_num_threads(int(a.get('threads', 1)))
    state: Dict = {}

    # ---------------------------------------------------------------- 1. environment
    def env():
        e = {'python': platform.python_version(), 'torch': torch.__version__, 'torch_cuda': torch.version.cuda, 'platform': platform.platform(), 'cpu_count': os.cpu_count()}
        for m in ('accelerate', 'h5py', 'OpenEXR', 'pyarrow', 'pipeline', 'pynvml', 'psutil'):
            try:
                mod = __import__(m); e[m] = getattr(mod, '__version__', 'ok')
            except Exception as ex:
                e[m] = f'MISSING ({ex})'
        e['real_pipeline_package'] = bool(compat.REAL_PIPELINE[0])
        missing = [m for m in ('accelerate', 'pipeline') if str(e.get(m, '')).startswith('MISSING')]
        lock = ROOT / 'research_reset/deploy/requirements-lock.txt'
        if lock.exists():
            import importlib.metadata as im
            drift = []
            for line in lock.read_text().splitlines():
                if '==' in line and not line.startswith('#'):
                    n, v = line.split('==')[0].strip(), line.split('==')[1].split(';')[0].strip()
                    try:
                        if im.version(n) != v:
                            drift.append(f'{n} {im.version(n)} != {v}')
                    except im.PackageNotFoundError:
                        drift.append(f'{n} not installed')
            e['lock_drift'] = drift[:15]; e['lock_drift_n'] = len(drift)
        if cuda:
            if not torch.cuda.is_available():
                raise Blocker('CUDA requested but torch.cuda.is_available() is False (driver / wheel mismatch?)')
            p = torch.cuda.get_device_properties(0)
            e.update({'gpu': p.name, 'vram_gb': round(p.total_memory / 2 ** 30, 2), 'capability': list(torch.cuda.get_device_capability(0)), 'bf16': torch.cuda.is_bf16_supported(), 'n_gpus': torch.cuda.device_count()})
            try:
                e['driver'] = subprocess.run(['nvidia-smi', '--query-gpu=driver_version', '--format=csv,noheader'], capture_output=True, text=True, timeout=15).stdout.strip().splitlines()[0]
            except Exception:
                e['driver'] = 'unknown'
            free, total = torch.cuda.mem_get_info()
            e['vram_free_gb'] = round(free / 2 ** 30, 2)
            if free / 2 ** 30 < float(a.get('min_free_gb', 10)):
                raise Blocker(f'only {free / 2 ** 30:.1f} GB of GPU memory free (need >= {a.get("min_free_gb", 10)}); is another process using the GPU?')
            if not e['bf16']:
                raise Blocker('GPU does not support bf16 (mixed_bf16 is the recipe precision)')
            R.data['gpu'] = e['gpu']
        if missing:
            raise Blocker(f'required packages missing: {missing}')
        free_disk = shutil.disk_usage(out).free / 2 ** 30
        e['disk_free_gb_out'] = round(free_disk, 1)
        if free_disk < float(a.get('min_disk_gb', 5 if quick else 40)):
            raise Blocker(f'only {free_disk:.1f} GB free in the output directory')
        return e
    R.run('environment', env)

    # ---------------------------------------------------------------- 2. weights
    def weights():
        if not ck.exists():
            raise Blocker(f'checkpoint not found: {ck} (stage it with deploy/setup_environment.sh)')
        sums = {l.split()[1]: l.split()[0] for l in (ROOT / 'research_reset/deploy/checksums.txt').read_text().splitlines() if l.strip() and not l.startswith('#')}
        h = sha256_file(ck)
        expected = sums[f'moge-2-{backbone}-normal/model.pt']
        if h != expected:
            raise Blocker(f'checkpoint sha256 {h[:16]}... != expected {expected[:16]}...')
        info = {'path': str(ck), 'sha256': h, 'bytes': ck.stat().st_size}
        if any(s.get('research', {}).get('variant_kwargs', {}).get('source') == 'da3'
               for s in exp['arms'].values()):
            from research_reset.models.foundation_adapters import DA3_SHA256
            da3 = Path(os.environ.get('RR_DA3_WEIGHTS', ''))
            if not da3.is_file() or sha256_file(da3) != DA3_SHA256:
                raise Blocker('Stage the verified DA3METRIC-LARGE file at RR_DA3_WEIGHTS')
            from depth_anything_3 import cfg as da3_cfg
            info['da3'] = {'sha256': DA3_SHA256, 'bytes': da3.stat().st_size, 'cfg': da3_cfg.__file__}
        return info
    R.run('weights_checksum', weights)

    # ---------------------------------------------------------------- 3. data
    def data():
        man = json.loads((data_root / 'manifests' / 'corpus_manifest.json').read_text())
        cfg = RE.load_data_config(data_root)
        names = [d['name'] for d in cfg['datasets']]
        for n in names:
            for k in ('train', 'dev'):
                p = data_root / 'prepared' / n / f'.index.{k}.txt'
                if not p.exists() or not p.read_text().split():
                    if k == 'dev' and quick:
                        continue                                  # tiny sample corpora can have no dev scene for a dataset (integration mode only)
                    raise Blocker(f'{n}: empty or missing {k} index')
        from research_reset.evaluation import dev_eval
        bad = []
        for n in names:
            rels = (data_root / 'prepared' / n / '.index.train.txt').read_text().split()
            for r in rels[:: max(1, len(rels) // 6)][:6]:
                try:
                    s = dev_eval.load_instance(data_root / 'prepared' / n, r)
                    assert s.valid.sum() > 0 and np.isfinite(s.depth[s.valid]).all()
                except Exception as ex:
                    bad.append(f'{n}/{r}: {ex}')
        if bad:
            raise Blocker(f'undecodable instances: {bad[:3]}')
        state['names'], state['data_cfg'] = names, cfg
        return {'datasets': names, 'weights': man['weights_renormalised'], 'counts': {n: man['datasets'][n]['split_frames'] for n in names}, 'corpus_manifest_commit': man.get('repo_commit')}
    R.run('data_manifest_and_instances', data)

    # helper: trainer for a given arm / batch plan
    def make_trainer(arm: str, fwd: int, accum: int, gc: bool, precision: str, ws: str, seed: int = 0, steps: int = 100):
        exp2 = json.loads(json.dumps(exp))
        exp2['training']['global_batch'] = fwd * accum
        cfg = RE.build_cfg(exp2, arm, seed, steps, state['data_cfg'], str(ck), fwd, accum, gc, precision, a.get('data_mode'))
        if quick:
            cfg['data'] = json.loads(json.dumps(cfg['data'])); cfg['data']['area_range'] = [60000, 90000]
        return TR.Trainer(cfg, out / 'preflight_ws' / ws, device)

    # ---------------------------------------------------------------- 4. real batches
    def batches():
        fwd = 2 if quick else 8
        tr = make_trainer('B1', fwd, max(1, gb // fwd), False, 'fp32', 'batches')
        try:
            t0 = time.time(); n = 0; labels = {}
            for _ in range(3 if quick else 6):
                b = tr.data.get()
                for k in ('image', 'depth', 'intrinsics'):
                    assert torch.isfinite(b[k][torch.isfinite(b[k])]).all()
                for l in b['label_type']:
                    labels[l] = labels.get(l, 0) + 1
                n += b['image'].shape[0]
            dt = time.time() - t0
        finally:
            tr.close()
        return {'data_mode': tr.data_mode, 'samples': n, 'samples_per_s_first_batches': round(n / dt, 2), 'label_types': labels}
    R.run('real_training_batches', batches)

    # ---------------------------------------------------------------- 5. inference parity
    def parity():
        import cv2
        model, _ = TR.build_model({'research': {'init_checkpoint': str(ck)}}, 'cpu', runtime_features=False)
        model.eval()
        if backbone == 'vitl':
            # The shipped static reference is for B. Compute independent L CPU
            # references on the same host before transferring the model.
            from research_reset.architecture_v1.scenes import render
            images = [render(seed, h, w)['image'][0] for seed, h, w in
                      ((86, 288, 384), (87, 288, 384), (88, 384, 288))]
            ref = {}
            for i, t in enumerate(images):
                cpu = model.infer(t, num_tokens=1800, use_fp16=False)
                ref[f'depth_{i}'] = cpu['depth'].numpy()[::4, ::4].copy()
                ref[f'fov_x_{i}'] = math.degrees(2 * math.atan(.5 / float(cpu['intrinsics'][0, 0])))
        else:
            fx = ROOT / 'research_reset/fixtures/parity'
            man = json.loads((fx / 'MANIFEST.json').read_text())
            ref = np.load(fx / 'reference.npz')
            if sha256_file(ck) != man['checkpoint_sha256']:
                raise Blocker('fixture was made with a different checkpoint')
            images = []
            for fr in man['frames']:
                im = cv2.cvtColor(cv2.imread(str(fx / fr['file'])), cv2.COLOR_BGR2RGB)
                images.append(torch.from_numpy(im).permute(2, 0, 1).float().div(255))
        model.to(device)
        res = {}
        for mode, fp16 in (('fp32', False), ('fp16_autocast', cuda)):
            if mode != 'fp32' and not fp16:
                continue
            d_med, d_fov = [], []
            for i, image in enumerate(images):
                t = image.to(device)
                with torch.no_grad():
                    o = model.infer(t, num_tokens=1800, use_fp16=fp16)
                d = o['depth'].float().cpu().numpy()[::4, ::4]
                r = ref[f'depth_{i}']
                m = np.isfinite(d) & np.isfinite(r) & (d > 0) & (r > 0)
                if m.sum() < 50 or not torch.isfinite(o['intrinsics']).all():
                    raise Blocker('Insufficient common depth or nonfinite camera during parity')
                d_med.append(float(np.median(np.abs(np.log(d[m] / r[m])))))
                d_fov.append(abs(math.degrees(2 * math.atan(0.5 / float(o['intrinsics'][0, 0]))) - float(ref[f'fov_x_{i}'])))
            tol = (0.004, 0.3) if (mode == 'fp32' and not cuda) else (0.01, 0.5) if mode == 'fp32' else (0.03, 1.0)
            res[mode] = {'median_abs_log_depth_diff': max(d_med), 'abs_fov_diff_deg': max(d_fov), 'tolerance': tol}
            if max(d_med) > tol[0] or max(d_fov) > tol[1]:
                raise Blocker(f'inference parity ({mode}) outside tolerance: {res[mode]}')
        del model
        return res
    R.run('inference_parity_vs_cpu_reference', parity)

    # ---------------------------------------------------------------- 6-9. training mechanics on a real batch
    def mechanics():
        fwd = 2 if quick else 4
        prec = 'mixed_bf16' if cuda else 'fp32'
        out_r = {}
        tr = make_trainer('B1', fwd, max(1, gb // fwd), False, 'fp32', 'mech32')
        try:
            before = {k: v.detach().clone().cpu() for k, v in tr.model.state_dict().items()}
            for g in tr.optimizer.param_groups:
                g['lr'] = g['initial_lr'] = 1e-4
            tr.scheduler = torch.optim.lr_scheduler.ConstantLR(tr.optimizer, factor=1.0)
            l1 = tr.train_step()
            if not all(math.isfinite(l1[k]) for k in ('train/loss', 'train/grad_norm')):
                raise Blocker(f'non-finite loss/grad: {l1}')
            after = tr.model.state_dict()
            changed = [k for k in before if not torch.equal(before[k], after[k].cpu())]
            if not changed:
                raise Blocker('optimizer update changed no parameter')
            last = len(tr.model.encoder.backbone.blocks) - 1
            if any('.backbone.blocks.0.' in k or f'.backbone.blocks.{last-4}.' in k for k in changed):
                raise Blocker('frozen backbone blocks changed (selective freezing broken)')
            if not any(f'.backbone.blocks.{last}.' in k for k in changed):
                raise Blocker('trainable last block did not change')
            out_r.update({'loss': l1['train/loss'], 'grad_norm': l1['train/grad_norm'], 'tensors_changed': len(changed), 'frozen_blocks_unchanged': True})
            ema_key = next(k for k in tr.ema.module.state_dict() if k.startswith('neck'))
            e1 = tr.ema.module.state_dict()[ema_key].detach().cpu(); p1 = tr.model.state_dict()[ema_key].detach().cpu()
            out_r['ema_first_update_equals_model'] = bool(torch.allclose(e1, p1, atol=1e-6))
            ck_path = tr.save('pf.pt')
            l_ref = [tr.train_step()['train/loss'] for _ in range(2)]
            out_r['checkpoint_mb'] = round(ck_path.stat().st_size / 2 ** 20, 1)
        finally:
            tr.close()
        del tr, before, after
        tr2 = make_trainer('B1', fwd, max(1, gb // fwd), False, 'fp32', 'mech32')            # same workspace -> resume
        try:
            for g in tr2.optimizer.param_groups:
                g['lr'] = g['initial_lr'] = 1e-4
            tr2.scheduler = torch.optim.lr_scheduler.ConstantLR(tr2.optimizer, factor=1.0)
            if not tr2.resume(out / 'preflight_ws' / 'mech32' / 'checkpoints' / 'pf.pt'):
                raise Blocker('resume found no checkpoint')
            if tr2.step != 1:
                raise Blocker(f'resumed at step {tr2.step}, expected 1')
            l_res = [tr2.train_step()['train/loss'] for _ in range(2)]
            drift = max(abs(x - y) for x, y in zip(l_ref, l_res))
            out_r['resume_loss_diff'] = drift
            tol = 1e-9 if device == 'cpu' else 5e-3 * max(l_ref)
            if tr2.data_mode == 'threaded':
                tol = max(tol, 1.0)                    # threaded loader resumes the sampler RNG only (upstream behaviour): loss equality is not expected
            if drift > tol:
                raise Blocker(f'resume equivalence failed: {l_ref} vs {l_res}')
        finally:
            tr2.close()
        del tr2
        if cuda:                                       # bf16 vs fp32 on the same batch
            trb = make_trainer('B1', fwd, max(1, gb // fwd), False, prec, 'mechbf', seed=0)
            try:
                lb = trb.train_step()
                if not all(math.isfinite(lb[k]) for k in ('train/loss', 'train/grad_norm')):
                    raise Blocker(f'bf16 non-finite: {lb}')
                tr3 = make_trainer('B1', fwd, max(1, gb // fwd), False, 'fp32', 'mech32b', seed=0)
                try:
                    lf = tr3.train_step()
                finally:
                    tr3.close()
                rel = abs(lb['train/loss'] - lf['train/loss']) / lf['train/loss']
                out_r.update({'bf16_loss': lb['train/loss'], 'fp32_loss': lf['train/loss'], 'bf16_vs_fp32_rel': rel})
                if rel > 0.05:
                    raise Blocker(f'bf16 loss differs from fp32 by {rel:.3f}')
            finally:
                trb.close()
        else:
            out_r['bf16'] = 'NOT RUN (no CUDA): upstream enable_mixed_precision is CUDA-only'
        return out_r
    R.run('training_mechanics_freeze_optimizer_ema_resume_bf16', mechanics)

    # ---------------------------------------------------------------- 10. throughput of the complete step
    def throughput():
        prec = 'mixed_bf16' if cuda else 'fp32'
        probe = exp.get('probe_arm', 'B1')
        cands = [(2, False)] if quick else [(8, False), (8, True), (4, False), (4, True), (2, True), (1, True)]
        chosen, tried = None, []
        for fwd, gc in cands:
            if gb % fwd:
                continue
            try:
                if cuda:
                    torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
                tr = make_trainer(probe, fwd, gb // fwd, gc, prec, 'tp_probe')
                try:
                    tr.train_step(); tr.train_step()
                finally:
                    tr.close()
                    del tr
                peak = torch.cuda.max_memory_allocated() / 2 ** 30 if cuda else None
                total = torch.cuda.get_device_properties(0).total_memory / 2 ** 30 if cuda else None
                tried.append({'forward_batch': fwd, 'gc': gc, 'ok': True, 'peak_gb': peak})
                if cuda and peak > 0.92 * total:
                    continue                                 # too close to the limit: fragmentation risk over thousands of steps
                chosen = (fwd, gc, peak)
                break
            except torch.cuda.OutOfMemoryError:
                tried.append({'forward_batch': fwd, 'gc': gc, 'ok': False, 'why': 'OOM'})
                torch.cuda.empty_cache()
        if chosen is None:
            raise Blocker(f'no (batch, checkpointing) configuration fits in GPU memory: {tried}')
        fwd, gc, peak = chosen
        step_s, imgs = {}, {}
        n_meas = 4 if quick else 12
        profiles = [(a, a) for a, spec in exp['arms'].items() if 'time_match' not in spec] if exp.get('architecture_v1') else (
            ('B1', 'B1'), ('B1x', 'B1x'), ('E_w0.1', 'E'))
        for arm, key in profiles:
            if cuda:
                torch.cuda.reset_peak_memory_stats()
            tr = make_trainer(arm, fwd, gb // fwd, gc, prec, f'tp_{key}')
            try:
                for _ in range(2 if quick else 4):
                    tr.train_step()                           # warm-up
                if cuda:
                    torch.cuda.synchronize()
                ts = []
                for _ in range(n_meas):
                    t0 = time.time(); metrics = tr.train_step()
                    if not all(math.isfinite(metrics[k]) for k in ('train/loss', 'train/grad_norm')):
                        raise Blocker(f'non-finite {arm} throughput step')
                    if cuda:
                        torch.cuda.synchronize()
                    ts.append(time.time() - t0)
            finally:
                mode = tr.data_mode
                tr.close()
                del tr
            step_s[key] = float(np.median(ts)); imgs[key] = gb / step_s[key]
            R.log(f'    {arm}: complete optimizer step {step_s[key]:.3f} s (median of {n_meas}, warm-up excluded) = {imgs[key]:.2f} images/s, p10-p90 {np.percentile(ts, 10):.3f}-{np.percentile(ts, 90):.3f}')
            if cuda:
                peak = max(peak, torch.cuda.max_memory_allocated() / 2 ** 30)
        pf = {'forward_batch': fwd, 'accum': gb // fwd, 'global_batch': gb, 'gradient_checkpointing': gc, 'precision': prec, 'step_s': step_s, 'images_per_s': imgs, 'peak_mem_gb': peak,
               'candidates_tried': tried, 'data_mode': mode}
        R.data['throughput'] = pf
        return {k: v for k, v in pf.items() if k != 'candidates_tried'} | {'tried': tried}
    R.run('throughput_complete_step', throughput)

    # ---------------------------------------------------------------- 11. evaluation time and cost projection
    def projection():
        from research_reset.evaluation import dev_eval
        from research_reset.training.trainer import build_model
        probes = exp.get('eval_probes', [exp.get('probe_arm')])
        n_probe = 2
        estimates = {}
        for name in probes:
            probe = exp['arms'][name]['research'] if name else {}
            model, _ = build_model({'research': {'init_checkpoint': str(ck), 'variant': 'baseline', **probe}}, device, runtime_features=False)
            t0 = time.time()
            tokens = (exp['eval']['tokens'] if not quick else 400) * probe.get('token_factor', 1)
            ev = dev_eval.evaluate(model, data_root / 'prepared', state['names'], n_probe, tuple(exp['eval']['zooms']), tokens,
                                   device, exp['eval']['max_area'] if not quick else 100_000,
                                   exclude_groups=exp['eval'].get('exclude_groups', ()))
            dt = time.time() - t0
            del model
            if ev['summary']['n_errors']:
                raise Blocker(f'dev evaluation had {ev["summary"]["n_errors"]} prediction failures: {[r for r in ev["rows"] if "error" in r][:2]}')
            if exp['eval'].get('exclude_groups') and {r.get('dataset') for r in ev['rows'] if r.get('U')} != set(state['names']):
                raise Blocker('No usable independent development frames for one or more families')
            n_frames = max(1, len({r['frame'] for r in ev['rows']}))
            estimates[name or 'baseline'] = dt / n_frames * exp['eval']['n_per_dataset'] * len(state['names'])
        R.data['eval_projections'] = estimates
        eval_s = max(estimates.values())
        R.data['eval_s'] = eval_s
        pfd = {'passed': True, 'throughput': R.data['throughput'], 'eval_s': eval_s}
        proj = {}
        for t in exp['tiers']:
            p = RE.plan_runs(exp, t, pfd, 1e9, 0.0)
            proj[t] = {'runs': len(p['runs']), 'hours': p['projected_hours'], 'usd': round(p['projected_hours'] * rate, 2) if rate else None}
        R.data['projection'] = proj
        return {'eval_seconds_per_full_dev_evaluation': round(eval_s, 1), 'projection_tiers_hours_usd': proj, 'usd_per_hour': rate,
                'fits_max_usd': {t: (v['usd'] is not None and max_usd > 0 and v['usd'] <= max_usd * (1 - exp['budget']['reserve_fraction'])) for t, v in proj.items()} if max_usd else None}
    R.run('dev_eval_time_and_cost_projection', projection)

    R.finish(True)
    R.data['quick_integration_only'] = quick
    R.save()
    R.log(f'PREFLIGHT PASSED in {time.time() - R.t0:.0f} s ->', R.data['projection'])
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
