"""Re-read a recorded heal checkpoint through the teacher harness, under the CURRENT code identity (VOD-PREREG Amendment
26 section 5 merge check: "re-read ... b1@u0 bit-identically"). Read-only on the heal run.

The student is rebuilt by headfit.build_heal (heal.Healer's own construction; the run's recorded input_stats.pt is
reloaded, sha256-checked; the checkpoint u<update>.pt is sha256-checked against checkpoints.csv and loaded weight-only;
LoRA merged by heal.export_backbone). build_heal itself asserts that the export's sha256 equals the student_sha256 heal's
own harness read recorded for the same checkpoint. The read then repeats heal's harness_read sequence: harness.load_teacher
-> (optional, default on) harness.controls (rows L<tokens>_dev / B<tokens>_dev) -> harness.read_backbone(label =
'<heal exp name>@u<update:04d>', the heal read's label). Rows go to --out; dumps to <teacher_eval DUMP_ROOT>/merge_check/
<--out name>. Nothing is written to the heal run's folder or its checkpoint folder.

usage (repository root, MPS, after the merge; one MPS job at a time):
  python heal_reread.py --exp <heal exp dir> --update 0 --out <new folder> [--controls on|off] [--device mps]
Then compare with rows_eq.py (scored columns of per_image.csv).
Exit: 0 complete; 1 failed; 2 refused (bad arguments, --out exists, export sha256 differs from heal's read); 130
interrupted. reread.json in --out records the identity, results, timings and peak RSS.
"""
import argparse
import json
import resource
import sys
import time
import traceback
from pathlib import Path

REPO = Path('/Users/Shared/Code/Projects/VisualOdometry')
USE_ASSETS = True       # tests switch this off (as the vodepth modules' USE_ASSETS)


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--exp', required=True, type=Path, help='the heal run folder (experiments/VOD-E0xx_...)')
    ap.add_argument('--update', required=True, type=int, help='the checkpoint u<update>.pt to re-read')
    ap.add_argument('--out', required=True, type=Path, help='new output folder for the rows and reread.json')
    ap.add_argument('--manifest', default=None, help='default: the heal run config.json manifest')
    ap.add_argument('--tokens', type=int, default=None, help='default: the heal run config.json tokens')
    ap.add_argument('--device', default='mps', choices=('mps', 'cpu'))
    ap.add_argument('--controls', default='on', choices=('on', 'off'),
                    help='read the vitl / vitb control rows first with the same teacher object (heal\'s u0 sequence)')
    return ap


def _rss() -> int:
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(r if sys.platform == 'darwin' else r * 1024)


def reread(args, doc: dict) -> dict:
    from research_reset.vodepth import harness as HA
    from research_reset.vodepth import headfit as HF
    from research_reset.vodepth import teacher_eval as TE
    exp = Path(args.exp)
    cfg = json.loads((exp / 'config.json').read_text())
    manifest = str(args.manifest or cfg['manifest'])
    tokens = int(args.tokens or cfg['tokens'])
    label = f'{exp.name}@u{int(args.update):04d}'
    out = Path(args.out)
    dump_root = str(Path(TE.DUMP_ROOT) / 'merge_check' / out.name)
    doc.update(purpose='VOD-PREREG Amendment 26 section 5 merge check: heal checkpoint re-read under the current code',
               argv=sys.argv, exp=str(exp), update=int(args.update), label=label, manifest=manifest, tokens=tokens,
               device=args.device, controls=args.controls, dump_root=dump_root, code_identity=HA.code_identity(),
               vodepth_combined=str(TE.vodepth_digest()['combined']), time_start=time.strftime('%Y-%m-%dT%H:%M:%S%z'))
    t0 = time.time()
    s = HF.resolve_subject(HF.parse_subject(f'heal:{exp}@u{int(args.update):04d}'), None, tokens, Path(manifest),
                           args.device)
    bb, ident = HF.build_heal(s, args.device, out / '_heal_build')
    doc.update(build_s=time.time() - t0, build=ident)
    hr = ident.get('heal_read') or {}
    if not hr.get('match'):
        raise SystemExit(f'the rebuilt export does not match heal\'s own read of {label}: {hr}')
    bb = bb.eval().requires_grad_(False)
    teacher = HA.load_teacher(args.device)
    doc['results'] = {}
    if args.controls == 'on':
        t1 = time.time()
        res = HA.controls(teacher, out, manifest, args.device, tokens=tokens, dump_root=dump_root)
        doc['results'].update({f'controls:{k}': dict(v or {}) for k, v in res.items()})
        doc['controls_s'] = time.time() - t1
    identity = dict(experiment='VOD-PREREG Amendment 26 section 5 merge check (heal_reread.py)', reread_of=label,
                    ckpt=ident.get('ckpt'), ckpt_sha256=ident.get('ckpt_sha256'), spec=ident.get('spec'),
                    heal_config_sha256=ident.get('heal_config_sha256'), stats_sha256=ident.get('stats_sha256'),
                    backbone_sha256=ident.get('backbone_sha256'), backbone_params=ident.get('backbone_params'))
    t1 = time.time()
    res = dict(HA.read_backbone(bb, teacher=teacher, label=label, out_dir=out, manifest=manifest, device=args.device,
                                tokens=tokens, identity=identity, dump_root=dump_root) or {})
    doc['results'][label] = res
    doc['read_s'] = time.time() - t1
    if res.get('status') == 'complete' and res.get('student_sha256') != ident.get('backbone_sha256'):
        raise AssertionError(f'read student sha256 {res.get("student_sha256")} != built {ident.get("backbone_sha256")}')
    doc.update(seconds=time.time() - t0, rss_max_bytes=_rss(), time_end=time.strftime('%Y-%m-%dT%H:%M:%S%z'),
               status='complete' if all((v or {}).get('status') == 'complete' for v in doc['results'].values())
               else 'incomplete')
    return doc


def main(argc: int, *argv: str) -> int:
    args = build_parser().parse_args(list(argv[1:]))
    if str(REPO) not in sys.path:
        sys.path.insert(0, str(REPO))
    out = Path(args.out)
    if out.exists():
        print(f'heal_reread: {out} exists; choose a new --out (rows are never overwritten)')
        return 2
    if USE_ASSETS:
        from research_reset.vodepth import assets as A
        A.setup()
        A.footprint(extra=int((3 if args.controls == 'on' else 1) * 85e6))     # 25 GB cap before any dump is written
    out.mkdir(parents=True)
    doc, rc = {}, 1
    try:
        reread(args, doc)
        rc = 0 if doc.get('status') == 'complete' else 1
    except SystemExit as e:
        doc, rc = dict(doc, status='refused', error=str(e)), 2
    except KeyboardInterrupt as e:
        doc, rc = dict(doc, status='interrupted', error=f'KeyboardInterrupt: {e}'), 130
    except Exception as e:  # noqa: BLE001  (recorded)
        doc, rc = dict(doc, status='failed', error=f'{type(e).__name__}: {e}', traceback=traceback.format_exc()), 1
    finally:
        doc.update(exit_code=rc, rss_max_bytes=_rss())
        (out / 'reread.json').write_text(json.dumps(doc, indent=1, default=str))
        print(f'heal_reread {doc.get("status")} (exit {rc}); rss_max {_rss() / 1e9:.2f} GB; {out / "reread.json"}')
    return rc


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
