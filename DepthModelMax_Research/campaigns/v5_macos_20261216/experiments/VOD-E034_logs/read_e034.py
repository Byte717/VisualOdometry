"""VOD-E034 reader: HYB221 from its frozen tensor package (S), plus the ViT-L (R) and ViT-B (B) control rows, on a
chosen device.  Mirrors VOD-E033_logs/read_e033.py with the CUDA safeguards of Addendum 34.1.

Usage: read_e034.py g34b|conf --device mps|cuda|cpu [--repo R] [--resume]
  g34b  S on the existing dev_select manifest, then the device gate against the E024 row:
        mps: rows_eq.py --ignore-model ALL IDENTICAL; cuda / cpu: every scored value within relative 1e-3.
  conf  R, B and S on <scratch>/vod/data/conf_exp1/frames.jsonl with splits='train'.  Needs the code event, G34b on
        this device and G34c.  Read once: a finished read is not repeated; --resume continues an interrupted one.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import e034lib as L


def require_gates(P, device: str) -> None:
    L.require_code_event(P)
    L.require_g34b(P, device)
    c = P.logs / 'g34c.json'
    if not c.is_file():
        raise L.Hold('G34c has not been run')
    j = json.loads(c.read_text())
    if not j.get('passed') or j.get('frames_sha256') != L.sha256_file(P.frames):
        raise L.Hold('G34c is not a pass for the present frames.jsonl')


def row_checks(result: dict, device: str) -> None:
    """Right after each row: the recorded device is the requested one (no silent CPU fallback) and it is complete."""
    if result.get('row_dir'):
        L.assert_row_device(result['row_dir'], device)
    if result.get('status') != 'complete':
        raise L.CheckFailed(f'row {result.get("label")} not complete: {result.get("status")} '
                            f'{result.get("error") or result.get("detail") or ""}')


def g34b_compare(P, out: Path, device: str) -> dict:
    row = out / f'{L.LABEL}_dev'
    L.check_sha(P.e024_row / 'per_image.csv', L.E024_CSV_SHA)
    if device == 'mps':
        if L.sha256_file(P.rows_eq) != L.ROWS_EQ_SHA:
            raise L.CheckFailed('rows_eq.py sha256 differs')
        r = subprocess.run([sys.executable, str(P.rows_eq), '--ignore-model', '--json', str(out / 'g34b_rows_eq.json'),
                            str(row), str(P.e024_row)], capture_output=True, text=True)
        (out / 'g34b_rows_eq.txt').write_text(r.stdout + r.stderr)
        print(r.stdout, r.stderr, flush=True)
        lines = r.stdout.strip().splitlines()
        return dict(rule='rows_eq --ignore-model ALL IDENTICAL',
                    passed=r.returncode == 0 and bool(lines) and lines[-1] == 'ALL IDENTICAL')
    res = L.compare_tolerance(row / 'per_image.csv', P.e024_row / 'per_image.csv')
    L.write_json(out / 'g34b_tolerance.json', res)
    L.log(f'G34b max relative deviation per column: {res.get("max_rel_diff")}')
    L.log(f'G34b max absolute deviation per column: {res.get("max_abs_diff")}')
    return dict(rule=f'every scored value within relative {L.REL_TOL}',
                passed=res['passed'], n_failing_cells=res.get('n_failing_cells'),
                max_rel_diff=res.get('max_rel_diff'), max_abs_diff=res.get('max_abs_diff'),
                nonnumeric_mismatch=res.get('nonnumeric_mismatch'),
                diagnostic_not_deciding=res.get('diagnostic_not_deciding'))


def run(P, mode: str, out: Path, device: str, device_record: dict, row_minutes: float) -> int:
    import torch
    from research_reset.vodepth import harness as HA
    torch.set_num_threads(2)
    code = L.vodepth_identity()
    L.patch_harness_device(HA, device)
    mem = []

    def guard(label):
        r = L.cuda_mem_guard(device, label)
        if r:
            mem.append(r)

    guard('teacher')
    teacher = HA.load_teacher(device)
    guard('student package')
    bb, rec = L.load_package(P, teacher)
    rec.update(mode=mode, code_identity=code, t=L.now(), device=device_record, cuda_memory=mem)
    L.write_json(out / f'student_{mode}.json', rec)
    L.log(f'package checks passed (backbone {rec["backbone_sha256"][:16]})')
    results = {}
    if mode == 'g34b':
        guard('read S dev')
        r = HA.read_backbone(bb, teacher=teacher, label=L.LABEL, out_dir=out, manifest=P.native, device=device,
                             row_max_minutes=row_minutes)
        results[L.LABEL] = r
        L.write_json(out / 'reads_g34b.json', results)
        row_checks(r, device)
        gate = g34b_compare(P, out, device)
        gate.update(t=L.now(), device=device, code_identity=code, n_ok=r['n_ok'], device_record=device_record,
                    driver_sha256=L.driver_shas())
        L.write_json(out / 'g34b.json', gate)
        L.log(f'G34b {"passed" if gate["passed"] else "FAILED"} on {device}')
        return L.EXIT_OK if gate['passed'] else L.EXIT_FAIL
    for key in ('vitl', 'vitb'):
        guard(f'control {key}')
        r = HA.read_control(key, out_dir=out, manifest=P.frames, device=device, splits='train',
                            teacher=teacher if key == 'vitl' else None, row_max_minutes=row_minutes)
        results[key] = r
        L.write_json(out / 'reads_conf.json', results)
        L.log(f'control {key}: {r["status"]} n_ok={r["n_ok"]}')
        row_checks(r, device)
    guard('read S conf')
    r = HA.read_backbone(bb, teacher=teacher, label=L.LABEL, out_dir=out, manifest=P.frames, device=device,
                         splits='train', row_max_minutes=row_minutes)
    results[L.LABEL] = r
    L.write_json(out / 'reads_conf.json', results)
    L.log(f'S conf read: {r["status"]} n_ok={r["n_ok"]}')
    row_checks(r, device)
    return L.EXIT_OK


def main(argc: int, *argv: str) -> int:
    ap = argparse.ArgumentParser(prog='read_e034.py')
    ap.add_argument('mode', choices=('g34b', 'conf'))
    ap.add_argument('--device', required=True, choices=('mps', 'cuda', 'cpu'))
    ap.add_argument('--repo', default=None)
    ap.add_argument('--resume', action='store_true')
    a = ap.parse_args(list(argv[1:argc]))
    try:
        P = L.Paths(L.repo_root(a.repo))
        out = P.g34b_dir if a.mode == 'g34b' else P.conf_dir
        if a.mode == 'conf':
            require_gates(P, a.device)
            if (P.logs / 'done' / 'read').exists():
                raise L.Hold('the conf read is marked done; these groups are read once')
        if a.mode == 'g34b' and (out / 'config.json').is_file():
            stale = L.g34b_stale(json.loads((out / 'config.json').read_text()).get('driver_sha256'))
            if stale:
                raise L.Hold(f'{out} was written with another version of {", ".join(stale)}; its predictions are not '
                             f'reused.  To redo it: {L.g34b_reset_steps(P)}')
        if out.is_dir() and any(out.iterdir()) and not a.resume:
            raise L.Hold(f'{out} holds earlier output; it is not re-read silently (--resume continues an interrupted '
                         'read under the same row identity)')
        if a.mode == 'g34b' and not (out / f'{L.LABEL}_dev' / 'per_image.csv').is_file():
            dumps = L.g34b_dump_dir(P)
            if dumps.is_dir() and any(dumps.iterdir()):
                raise L.Hold(f'{dumps} holds the dumps of an earlier g34b row; teacher_eval refuses a new row over '
                             'them.  Move that folder aside (keep it) and run g34b again')
        L.check_package(P.package)
        L.use_repo(P.repo)
        from research_reset.vodepth import assets as A
        record = L.device_setup(a.device)
        manifest = P.native if a.mode == 'g34b' else P.frames
        row_minutes = float(os.environ.get('E034_ROW_MAX_MINUTES', 180))
        config = dict(amendment=L.AMENDMENT, mode=a.mode, out=str(out), manifest=str(manifest),
                      manifest_sha256=L.sha256_file(manifest), package=str(P.package), package_sha256=L.PACKAGE_SHA,
                      backbone_sha256=L.BACKBONE_SHA, code_identity=L.IDENTITY, label=L.LABEL, tokens=L.TOKENS,
                      device=a.device, device_record=record, row_max_minutes=row_minutes,
                      driver_sha256=L.driver_shas())
        with A.Experiment(out, [str(Path(__file__)), *argv[1:argc]], config) as exp:
            exp.rc = run(P, a.mode, out, a.device, record, row_minutes)
        return exp.rc
    except L.Hold as e:
        L.log(f'HOLD: {e}')
        return L.EXIT_HOLD
    except L.CheckFailed as e:
        L.log(f'FAIL: {e}')
        return L.EXIT_FAIL


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
