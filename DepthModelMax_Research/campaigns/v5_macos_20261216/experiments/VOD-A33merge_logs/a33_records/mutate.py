"""Single-point mutants of the VOD-E033 lines, applied to a temp copy of staging (never to staging itself)."""
import os, shutil, subprocess, sys
from pathlib import Path
S = Path('/private/tmp/claude-502/s/825626827942/scratchpad')
W = S/'a33'/'mutcopy'
REPO = '/Users/Shared/Code/Projects/VisualOdometry'
H, C = 'harness.py', 'cohort.py'
M = [  # (file, old, new)
 (C, "train_pool = clean['train'] if unexposed else by_role['train']", "train_pool = by_role['train']"),
 (C, "train_pool = clean['train'] if unexposed else by_role['train']", "train_pool = clean['train']"),
 (C, "if k != TRAIN_UNEXPOSED or v}", "}"),
 (C, "'train': len(train_pool)},", "'train': len(by_role['train'])},"),
 (C, "if v not in ('1', '0', 'true', 'false'):", "if False:"),
 (C, "if v in ('1', 'true'):", "if v == '1':"),
 (C, "policy[fam].pop(field, None)", "pass"),
 (C, "if g['role'] == 'train' and g.get('exposure') and", "if False and"),
 (C, "if label(p) not in scanned]", "if False]"),
 (C, "if unread:     #", "if False:     #"),
 (C, "if r.get('status') == 'ok' and not (r.get('npz') and (Path(out_root)/r['npz']).is_file())]", "if False]"),
 (C, "if not gone:\n                return dict", "if True:\n                return dict"),
 (C, "                continue\n            out += [f for f in recs", "            out += [f for f in recs"),
 (C, "if prev_sha == plan_sha256 and prev_layout == layout:", "if prev_sha == plan_sha256:"),
 (C, "if prev_sha == plan_sha256 and prev_layout == layout:", "if prev_layout == layout:"),
 (C, "return f'{head}: unreadable sidecar {side} ({type(e).__name__})'", "return None"),
 (C, "if any(p.get(TRAIN_UNEXPOSED) for p in (plan.get('policy') or {}).values()):", "if False:"),
 (C, "if g is None or g['role'] != r['role']:", "if g is None:"),
 (C, "if (r['id'], r.get('npz_sha256')) not in markers[key]:", "if False:"),
 (C, "if r.get('npz') and not (out_root/r['npz']).is_file():", "if False:"),
 (C, "if added:\n", "if False:\n"),
 (C, "if absent:\n        return", "if False:\n        return"),
 (C, "return f'{head}: no {PLAN_SIDECAR} and it cannot be checked ({type(e).__name__}: {e})'", "return None"),
 (C, "if refusal:\n        return _blocked", "if False:\n        return _blocked"),
 (C, "status='complete' if not (bad or missing) else", "status='complete' if not bad else"),
 (C, "return 0 if (not bad and not missing and chk['ok']) else 3", "return 0 if (not bad and chk['ok']) else 3"),
 (C, "A.write_json_atomic(out_root/PLAN_SIDECAR,          # before frames.jsonl: an interruption leaves it claimed\n                        dict(plan=str(a.plan), plan_sha256=plan_sha, layout=a.layout))", "pass"),
 (H, "ROW_SPLITS = ('dev_select', 'train')", "ROW_SPLITS = ('dev_select', 'train', 'dev_estimate')"),
 (H, "if not isinstance(split, str) or split not in ROW_SPLITS:", "if split is None:"),
 (H, "_row_split(args), '--out'", "'dev_select', '--out'"),
 (H, "return dict(splits=_row_split(ns), ", "return dict(splits='dev_select', "),
 (H, "    _row_split(ns)                      # a bad split", "    pass                      # a bad split"),
 (H, "[:-len(ROW_SUFFIX['dev_select'])] + ROW_SUFFIX[split]", ""),
 (H, "out = Path(out_dir) / f'{label}{ROW_SUFFIX[_row_split(ns0)]}'", "out = Path(out_dir) / f'{label}_dev'"),
 (H, "ns0 = _row_namespace(manifest, device, tokens, dict(row_opts, splits=splits))", "ns0 = _row_namespace(manifest, device, tokens, dict(row_opts))"),
 (H, "splits: str = 'train',\n                 teacher=None", "splits: str = 'dev_select',\n                 teacher=None"),
 (H, "if model_key not in ROW_DIRS:", "if False:"),
 (H, "if model_key == 'vitb' and getattr(teacher, 'harness_record', None):", "if False:"),
 (H, "t_id = (PINNED_TEACHER if ns0.expect_sha == 'pinned'", "t_id = (PINNED_TEACHER if True"),
 (H, "_env_setup()                    # scratch-local", "pass                    # scratch-local"),
 (H, "t_id = injected_record(teacher.m)['identity']\n    out_dir", "t_id = PINNED_TEACHER\n    out_dir"),
 (H, "(api == 'read_control' or _row_split(ns0) != 'dev_select')", "(_row_split(ns0) != 'dev_select')"),
 (H, "(api == 'read_control' or _row_split(ns0) != 'dev_select')", "(api == 'read_control')"),
 (H, "if prev_id != row_id:\n                diff = (sorted(k for k in set(prev_id)", "if False:\n                diff = (sorted(k for k in set(prev_id)"),
 (H, "if _row_status(out) == 'complete':\n            return dict(status='complete', skipped=True", "if True:\n            return dict(status='complete', skipped=True"),
 (H, "getattr(ns0, 'weights_b', None) if key == 'vitb' else None, minutes,\n                  [api", "None, minutes,\n                  [api"),
 (H, "_raise_for(rec)\n    if d_vitl", "if d_vitl"),
 (H, "p.is_dir() and p.name.endswith(suffix) and", "p.is_dir() and p.name.endswith('_dev') and"),
 (H, "return [e for p in subs for e in _row_entries(p, suffix)]", "return [e for p in subs for e in _row_entries(p)]"),
 (H, "for pat, lab in ((r'L\\d+' + suffix, ref_l), (r'B\\d+' + suffix, ref_b)):", "for pat, lab in ((r'L\\d+_dev', ref_l), (r'B\\d+_dev', ref_b)):"),
 (H, "refs = _control_entries(Path(args.controls), args.ref_l, args.ref_b, suffix)", "refs = _control_entries(Path(args.controls), args.ref_l, args.ref_b)"),
 (H, "if split not in ROW_SPLITS:\n        raise ValueError(f'analyze", "if False:\n        raise ValueError(f'analyze"),
 (H, "if splits != [split]:", "if False:"),
 (H, "if (split not in got) if split == 'dev_select' else (got != {split}):", "if False:"),
 (H, "if (split not in got) if split == 'dev_select' else (got != {split}):", "if split not in got:"),
 (H, "if rec is not None and rec != split:", "if False:"),
 (H, "    check_row_splits(paths, split)\n", "    pass\n"),
 (H, "        check_row_splits(cpaths, split)\n", "        pass\n"),
 (H, "rows must be {split} at {tok} tokens')", "rows must be {split} at {tok} tokens')") ,
 (H, "if sorted({r['split'] for r in crows}) != [split] or", "if sorted({r['split'] for r in crows}) != ['dev_select'] or"),
 (H, "km = lambda lab, mode: ((lab, tok, split), mode)", "km = lambda lab, mode: ((lab, tok, 'dev_select'), mode)"),
 (H, "if _analyze_split(args) != 'dev_select' and args.e003:", "if False:"),
]
M = [m for m in M if m[1] != m[2]]

def run(test):
    env = dict(os.environ, OMP_NUM_THREADS='2', MKL_NUM_THREADS='2', PYTHONDONTWRITEBYTECODE='1',
               PYTHONPATH=f'{W}:{REPO}')
    return subprocess.run([sys.executable, '-m', 'pytest', f'research_reset/vodepth/tests/{test}', '-q', '-x',
                           '-p', 'no:cacheprovider'], cwd=W, env=env, capture_output=True, text=True, timeout=900)

def main(argc, *argv):
    only = [int(x) for x in argv[1:]]
    shutil.rmtree(W, ignore_errors=True)
    shutil.copytree(S/'vodstage8'/'research_reset', W/'research_reset')
    log = open(S/'a33'/'mutate.log', 'a' if only else 'w')
    def out(s):
        print(s, flush=True); log.write(s+'\n'); log.flush()
    base = {}
    for t in ('test_confirm_split.py', 'test_harness.py', 'test_cohort.py'):
        r = run(t) if t == 'test_confirm_split.py' else subprocess.run(
            [sys.executable, '-m', 'pytest', f'research_reset/vodepth/tests/{t}', '-q', '-p', 'no:cacheprovider',
             '--deselect', 'research_reset/vodepth/tests/test_cohort.py::test_cli_plan_fetch_check_offline'],
            cwd=W, env=dict(os.environ, OMP_NUM_THREADS='2', PYTHONDONTWRITEBYTECODE='1', PYTHONPATH=f'{W}:{REPO}'),
            capture_output=True, text=True)
        out(f'baseline {t}: exit {r.returncode}')
    killed = total = 0
    for i, (f, old, new) in enumerate(M):
        if only and i not in only:
            continue
        p = W/'research_reset'/'vodepth'/f
        orig = p.read_text()
        n = orig.count(old)
        if n != 1:
            out(f'#{i} SKIP (matches {n}) {f}: {old!r}'); continue
        p.write_text(orig.replace(old, new))
        try:
            total += 1
            r = run('test_confirm_split.py')
            by = 'test_confirm_split.py'
            if r.returncode == 0:
                by = 'test_cohort.py' if f == C else 'test_harness.py'
                if f == C:
                    r = subprocess.run([sys.executable, '-m', 'pytest', 'research_reset/vodepth/tests/test_cohort.py',
                        '-q', '-x', '-p', 'no:cacheprovider', '--deselect',
                        'research_reset/vodepth/tests/test_cohort.py::test_cli_plan_fetch_check_offline'], cwd=W,
                        env=dict(os.environ, PYTHONDONTWRITEBYTECODE='1', PYTHONPATH=f'{W}:{REPO}'), capture_output=True, text=True)
                else:
                    r = run(by)
            ok = r.returncode != 0
            killed += ok
            out(f"#{i} {'KILLED by '+by if ok else 'SURVIVED'} {f}: {old!r} -> {new!r}")
        finally:
            p.write_text(orig)
    out(f'killed {killed}/{total}')
    shutil.rmtree(W, ignore_errors=True)
    return 0

if __name__ == '__main__':
    argv = sys.argv
    exit(main(len(argv), *argv))
