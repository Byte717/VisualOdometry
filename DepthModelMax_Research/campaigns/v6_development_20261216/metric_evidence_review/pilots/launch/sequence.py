"""Sequential launch procedure for the pilots. Prints the ordered plan by default.

  python -B -m pilots.launch.sequence                         # the plan (nothing runs)
  python -B -m pilots.launch.sequence --execute A2            # one step
  python -B -m pilots.launch.sequence --execute-all [--skip T0,C0] [--until B6.2] [--force]

A step runs only after: authorisation for its actions, a passing preflight (no other V6 compute, memory/disk/ledger budget), and the single-heavy-job lock. Steps never overlap.
`--execute-all` walks the steps in order, SKIPS a step whose recorded exit status is 0 for the identical command (so a later failure never repeats earlier inference; every stage also
resumes internally and refuses changed inputs), and stops at the first failure. Each step logs to runs/<STEP>.log; its real exit status is recorded in runs/<STEP>.status.json.
Mock mode (PILOTS_MOCK_ROOT) runs the identical procedure against synthetic assets, with no network and no real model.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time

from ..common import runtime as RT
from . import preflight as PF

PILOTS = RT.PILOTS
ROOT = PILOTS.parent
PY = 'python -B'
FOUND = ('A.vitl', 'foundationgeo')

STEPS = []


def S(i, title, actions, cmd, depends, success, heavy=True):
    STEPS.append((i, title, actions, heavy, f'{PY} -m {cmd}', depends, success))


S('T0', 'unit tests (synthetic, CPU, single thread)', [], 'pytest -p no:cacheprovider -q pilots/tests', [], 'all tests pass', heavy=False)
S('D0', 'dependency/asset report (read-only)', [], 'pilots.launch.check_dependencies', ['T0'], 'report printed', heavy=False)
S('C0', 'PC-0 cached Depth Pro 2 analysis (CPU, no model)', ['cpu_analysis'], 'pilots.pc.run_pc0 --execute', ['T0'], 'results.json written; deployability flag NON_DEPLOYABLE retained')
S('A1', 'download GeoCalib weights + source, kornia wheels (offline --target install)', ['download_geocalib', 'download_kornia_target'], 'pilots.launch.run_downloads PA', ['T0'], 'sizes/hashes match; proposals + attempts logged')
S('A2', 'GeoCalib smoke (3 views, CPU + MPS parity)', ['inference_cpu', 'inference_mps'], 'pilots.smoke.smoke_geocalib --execute --device cpu --compare-mps', ['A1'], 'finite focal in [0.3,3], unit gravity, kornia backend, CPU/MPS focal within 2 % and gravity within 2 deg')
S('A3', 'GeoCalib gravity-convention check vs GT floor planes (diagnostic)', ['inference_cpu'], 'pilots.smoke.check_geocalib_conventions --execute', ['A2'], 'one convention agrees < 10 deg on >= 70 % of floor views')
S('A4', 'GeoCalib on all pilot views', ['inference_mps'], 'pilots.pa.run_geocalib --execute --device mps', ['A3'], 'failures listed; no deviations')
S('A5', 'focal table, HA1/HA2, LOFO consensus focals (CPU)', ['cpu_analysis'], 'pilots.pa.run_pa_analysis --execute', ['A4'], 'tables written')
S('A5g', 'HA4: GeoCalib gravity vs GT-floor normal on all views (CPU, diagnostic)', ['cpu_analysis'], 'pilots.pa.gravity_eval', ['A5'], 'gravity_summary.json')
S('A6', 'dense-pass smoke (parity with cache, reference-solver parity)', ['foundation_weights_read', 'foundation_dense_pass', 'inference_mps'], 'pilots.smoke.smoke_dense_pass --execute --device mps', ['A5'],
  'median |dlogD| vs cache < 0.02; reference solver within 3 %')
for k, f in enumerate(FOUND):
    S(f'A7.{k}a', f'focal-arms hand-off for {f} (CPU)', ['cpu_analysis'], f'pilots.pb.run_pb focal-arms --foundation {f}', ['A6'], 'focal_arms.json written')
    S(f'A7.{k}b', f'dense pass {f} with predicted-focal arms', ['foundation_weights_read', 'foundation_dense_pass', 'inference_mps'],
      f'pilots.common.run_dense_pass {f} --execute --device mps --focal-file auto', [f'A7.{k}a'], 'eval_arms.jsonl complete')
    S(f'A8.{k}', f'PA evaluation {f}: HA3 + gate G (CPU)', ['cpu_analysis'], f'pilots.pa.evaluate {f} geocalib cons_L+G cons_FG+G cons_L+FG+G known', [f'A7.{k}b'], 'verdict table; gate G unchanged')
for k, f in enumerate(FOUND):
    S(f'A10.{k}a', f'matched-constant control arm for {f}: solver focal with training-only constant focal-bias correction (CPU)', ['cpu_analysis'], f'pilots.pa.run_controls {f}', [f'A8.{k}'], 'focal_arms.json')
    S(f'A10.{k}b', f'control dense pass {f} (solver_biascorr arm)', ['foundation_weights_read', 'foundation_dense_pass', 'inference_mps'],
      f'pilots.common.run_dense_pass {f} --execute --device mps --focal-from-controls --stage-suffix _ctrl', [f'A10.{k}a'], 'eval_arms.jsonl complete')
S('A9', 'PA two-foundation ensemble evaluation: A3/A4/A5 + training-only constant (CPU)', ['cpu_analysis'], 'pilots.pa.evaluate_ensemble', ['A10.0b', 'A10.1b'], 'evaluation.json + per_view.jsonl')
S('A11', 'full-map comparison of reference/surviving candidates on dev views (CPU)', ['cpu_analysis'], 'pilots.pa.fullmap_eval', ['A9'], 'fullmap_summary.json')
S('B1', 'download GroundingDINO-base + SAM 2.1-large', ['download_groundingdino_sam2'], 'pilots.launch.run_downloads PB', ['T0'], 'sizes/hashes match')
S('B2', 'detector/segmenter smoke (CPU, MPS parity)', ['inference_cpu', 'inference_mps'], 'pilots.smoke.smoke_pb_models --execute --compare-mps', ['B1'], 'models load offline; detector CPU/MPS parity (else detector on CPU); SAM mask parity IoU > 0.95 (else SAM on CPU)')
S('B3a', 'TIER 1: detect + segment on a scene-balanced audit sample (24 groups/family, 1 view each)', ['inference_mps'], 'pilots.pb.run_pb detect --device mps --segmenter-device cpu --balanced 24', ['B2'], 'detections written; failures listed')
S('B4a', 'TIER 1: GT size audit + pre-registered go/no-go (exit 3 = STOP, negative result)', ['cpu_analysis'], 'pilots.pb.run_pb audit --balanced 24', ['B3a'], 'tier1_decision.json; PROCEED required for B3')
S('B3', 'detect + segment on all pilot views (reuses Tier-1 detections)', ['inference_mps'], 'pilots.pb.run_pb detect --device mps --segmenter-device cpu', ['B4a'], 'detections written; failures listed')
S('B4', 'GT size audit + HB1 gate (CPU, reads GT, diagnostic)', ['cpu_analysis'], 'pilots.pb.run_pb audit', ['B3'], 'audit.json')
_PB = [(FOUND[0], 'K', 'P-phys', 'solver'), (FOUND[0], 'K', 'P-phys+meas', 'solver'), (FOUND[0], 'K', 'P-emp', 'solver'), (FOUND[0], 'U', 'P-phys', 'solver'), (FOUND[0], 'U', 'P-phys', 'cons'),
       (FOUND[1], 'K', 'P-phys', 'solver'), (FOUND[1], 'U', 'P-phys', 'solver')]
for n, (f, reg, var, arm) in enumerate(_PB):
    dep_dense = f'A7.{FOUND.index(f)}b'
    S(f'B5.{n}', f'measure+fuse {f} {reg} {var} arm={arm} (CPU)', ['cpu_analysis'], f'pilots.pb.run_pb measure-fuse --foundation {f} --regime {reg} --variant {var} --arm {arm}', ['B4', dep_dense], 'fused.jsonl')
    S(f'B6.{n}', f'evaluate {f} {reg} {var} arm={arm} (CPU)', ['cpu_analysis'], f'pilots.pb.run_pb evaluate --foundation {f} --regime {reg} --variant {var} --arm {arm}', [f'B5.{n}'], 'evaluation.json')


def table():
    return [{'id': i, 'title': t, 'actions': a, 'heavy': h, 'command': c, 'depends': d, 'success': g} for i, t, a, h, c, d, g in STEPS]


def lock_file():
    return RT.runs_dir() / '.heavy.lock'


def lock_holder():
    f = lock_file()
    if not f.exists():
        return None
    try:
        pid = int(f.read_text().split()[0])
        os.kill(pid, 0)
        return pid
    except (ValueError, ProcessLookupError, PermissionError, OSError):
        return None


def status_file(sid):
    return RT.runs_dir() / f'{sid}.status.json'


def already_done(step):
    f = status_file(step['id'])
    if not f.exists():
        return False
    st = json.loads(f.read_text())
    return st.get('exit_status') == 0 and st.get('command') == step['command']


def run_step(step, force=False):
    if not force and already_done(step):
        print(f"{step['id']}: already completed with this command (exit 0): skipped")
        return 0
    if step['heavy']:
        ok, rep = PF.preflight(step['actions'] or ['cpu_analysis'])
        if not ok:
            print(json.dumps(rep, indent=1))
            print(f"{step['id']}: PREFLIGHT FAILED: step not run")
            return 2
        if lock_holder():
            print(f'another pilot step holds the heavy-job lock (pid {lock_holder()}): step not run')
            return 2
        lock_file().parent.mkdir(parents=True, exist_ok=True)
        lock_file().write_text(f"{os.getpid()} {step['id']} {time.time()}")
    try:
        log = RT.runs_dir() / f"{step['id']}.log"
        log.parent.mkdir(parents=True, exist_ok=True)
        with open(log, 'a') as f:
            f.write(f"\n=== {time.strftime('%Y-%m-%dT%H:%M:%S%z')} {step['command']}\n")
            f.flush()
            cmd = step['command'].replace('python -B', f'"{sys.executable}" -B', 1)           # the interpreter that runs the launcher also runs the steps
            rc = subprocess.run(cmd, shell=True, cwd=ROOT, stdout=f, stderr=subprocess.STDOUT, env=os.environ.copy()).returncode
        status_file(step['id']).write_text(json.dumps({'step': step['id'], 'command': step['command'], 'exit_status': rc, 'time': time.strftime('%Y-%m-%dT%H:%M:%S%z')}))
        print(f"{step['id']}: exit status {rc}; log {log}")
        return rc
    finally:
        if step['heavy'] and lock_file().exists():
            lock_file().unlink()


def main(argc, *argv):
    args = list(argv[1:argc])
    steps = table()
    if '--execute' not in args and '--execute-all' not in args:
        for s in steps:
            print(f"{s['id']:5} {'HEAVY' if s['heavy'] else 'light'} needs={s['actions'] or '-'} after={s['depends'] or '-'}\n      {s['title']}\n      $ {s['command']}\n      success: {s['success']}")
        print('\nPLAN ONLY. Nothing was run. A step needs AUTHORIZATION.json for its actions and a passing preflight (no other V6 compute running).')
        return 0
    force = '--force' in args
    if '--execute' in args:
        sid = args[args.index('--execute') + 1]
        step = next((s for s in steps if s['id'] == sid), None)
        if step is None:
            print(f'unknown step {sid}')
            return 2
        return run_step(step, force)
    skip = set(args[args.index('--skip') + 1].split(',')) if '--skip' in args else set()
    until = args[args.index('--until') + 1] if '--until' in args else None
    for s in steps:
        if s['id'] in skip:
            continue
        rc = run_step(s, force)
        if rc != 0:
            print(f"STOPPED at {s['id']} (exit {rc}); later steps not run; re-running resumes without repeating completed work")
            return rc
        if until and s['id'] == until:
            break
    return 0


if __name__ == '__main__':
    argv = sys.argv
    exit(main(len(argv), *argv))
