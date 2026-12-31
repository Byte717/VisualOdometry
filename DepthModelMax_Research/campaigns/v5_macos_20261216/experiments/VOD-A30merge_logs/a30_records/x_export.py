def cmd_export(args) -> int:
    """`heal export --exp-dir E --update U` (layout X): the student of checkpoint u<U>.pt exactly as the harness reads
    export it: export_x of the student re-assembled from the recorded base (build_x: nothing rebuilt), the checkpoint's
    trainable tensors loaded weights-only (names, shapes and the X meta checked). Written weights-only to
    <ckpt-dir>/export_u<U>.pt ({'format', 'state', 'meta'}) with its record <exp>/exports/u<U>.json: the backbone
    sha256 (harness.backbone_digest) and, when the run read that update, whether it equals the read's student_sha256
    (exit 1 if not). Never writes the run's own records."""
    exp = Path(args.exp_dir)
    cfg = json.loads((exp / 'config.json').read_text())
    if cfg.get('layout') != 'X':
        raise SystemExit(f'{exp}: heal export writes layout-X students only (layout {cfg.get("layout")})')
    ns = build_parser().parse_args(['run', '--exp-dir', str(exp), '--manifest', str(cfg['manifest'])])
    for k, v in cfg.items():
        if k in vars(ns):
            setattr(ns, k, v)
    ns.exp_dir = exp
    if args.device:
        ns.device = args.device
    u = int(args.update)
    rows = [r for r in P.read_csv(exp / 'checkpoints.csv') if Path(r['path']).name == f'u{u:04d}.pt']
    if not rows:
        raise SystemExit(f'{exp}: no checkpoint u{u:04d}.pt recorded in checkpoints.csv')
    path = Path(rows[-1]['path'])
    sha = sha256_file(path)
    if sha != rows[-1]['sha256']:
        raise SystemExit(f'{path}: sha256 {sha[:12]} != recorded {rows[-1]["sha256"][:12]}')
    rec_dir = exp / 'exports'
    h = Healer(ns, exp, record_dir=rec_dir)
    h.device = backend.select_device(ns.device)
    from research_reset.vodepth import teacher_eval as TE
    h.moge_record = {k: (str(v) if isinstance(v, Path) else v)
                     for k, v in dict(TE.resolve_weights(MOGE_MODEL, None, 'pinned')).items()}
    h.objective = 'taps'                # the export needs neither the heads nor their weights
    h.x_pre = check_x_args(ns)
    h.base = h.load_moge_base(json.loads(ns.arch_l) if ns.arch_l else None)
    h.build_x(False)
    meta = load_checkpoint(path, h.student)
    h.x_check_meta(meta, path)
    HA = _harness()
    bb = export_x(h.student)
    n = sum(p.numel() for p in bb.parameters())
    digest = HA.backbone_digest(bb)
    state = {k: v.detach().cpu().clone().contiguous() for k, v in bb.state_dict().items()}
    out = h.ckpt_dir / f'export_u{u:04d}.pt'
    out.parent.mkdir(parents=True, exist_ok=True)
    part = out.with_name(out.name + '.part')
    torch.save(dict(format=X_EXPORT_FORMAT, state=state, meta=dict(update=u, checkpoint=str(path),
                                                                    checkpoint_sha256=sha, backbone_sha256=digest)),
               part)
    with open(part, 'rb') as f:
        os.fsync(f.fileno())
    os.replace(part, out)
    read = exp / HARNESS_DIR / f'{exp.name}@u{u:04d}_dev' / 'identity.json'
    read_sha = json.loads(read.read_text()).get('student_sha256') if read.is_file() else None
    record = dict(update=u, checkpoint=str(path), checkpoint_sha256=sha, export=str(out), export_sha256=sha256_file(out),
                  bytes=out.stat().st_size, backbone_sha256=digest, backbone_params=int(n),
                  harness_read=str(read) if read.is_file() else None, harness_read_student_sha256=read_sha,
                  matches_harness_read=None if read_sha is None else read_sha == digest, base=h.x_info['base'],
                  spec=h.spec.label, time=_now())
    rec_dir.mkdir(parents=True, exist_ok=True)
    P.atomic_json(rec_dir / f'u{u:04d}.json', record)
    print(f'heal export: {h.spec.label} u{u:04d} -> {out} (backbone {digest[:12]}, {n:,} params; harness read '
          f'{"match" if record["matches_harness_read"] else "none" if read_sha is None else "MISMATCH"})', flush=True)
    return 1 if record['matches_harness_read'] is False else 0


