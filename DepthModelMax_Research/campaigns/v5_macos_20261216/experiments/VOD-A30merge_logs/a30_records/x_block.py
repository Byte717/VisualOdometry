# --------------------------------------------------------------------------------------------------------------------
# Layout X (VOD-E030): an admitted HYB / TB0 student assembled from its frozen base (module docstring "Layout X")
# --------------------------------------------------------------------------------------------------------------------
def _scalefit():
    """scalefit (the subject grammar, HYB preflight and admission rules); imported lazily (scalefit imports heal)."""
    from research_reset.vodepth import scalefit as SF
    return SF


def _harness():
    from research_reset.vodepth import harness as HA
    return HA


def _widthprune():
    from research_reset.vodepth import widthprune as WP     # widthprune imports heal
    return WP


class HybTrunk(T.Trunk):
    """A layout-X student: tying.Trunk whose applications at `adapted` (the tied applications and the width-spliced
    blocks, ascending) are assembled from the admitted frozen base (x_assemble); every other application is the base
    model's own frozen block. `spliced`: the spliced positions (block 0 of HYB221 / TB0), whose four matrices are
    private TiedLinear in a SharedWeights.untied (kind 'untied', frozen) and go back to nn.Linear in export_x."""

    def __init__(self, base, apps, taps, spec, shared, adapted: Sequence[int], spliced: Sequence[int]):
        super().__init__(base, apps, taps, spec, shared)
        self.adapted = tuple(int(i) for i in adapted)
        self.spliced = tuple(int(i) for i in spliced)


class AdapterLinear(T.TiedLinear):
    """A frozen private matrix W (the SharedWeights.untied Parameter itself: kind 'untied') with the application's own
    bias and a zero-B LoRA adapter: y = F.linear(x, W, b) + (alpha / r) (x A^T) B^T (TiedLinear.forward). Parameters
    in TiedLinear's order: shared_weight, bias, lora_A, lora_B."""

    def __init__(self, weight: nn.Parameter, bias: Optional[nn.Parameter], A: torch.Tensor, B: torch.Tensor,
                 alpha: Optional[float] = None):
        nn.Module.__init__(self)
        self.shared_weight = weight
        self.bias = bias
        self.lora_A, self.lora_B = nn.Parameter(A), nn.Parameter(B)
        self.rank = int(A.shape[0])
        self.scale = float(alpha if alpha is not None else self.rank) / self.rank


def x_counts(spec: T.TieSpec, d: int, hidden: int, keep: Dict[int, int]) -> dict:
    """The layout-X trainable arithmetic of a TieSpec (rank map, composed MLPs) with width-spliced blocks {block: kept
    MLP width}, from the spec alone (no model). F (fixed) = the tie LoRA (tying.spec_lora_params) + per tied
    application biases 3d + d + h_u + d (h_u = kappa for a composed MLP, else the MLP width) + norms 4d + LayerScale 2d
    + per spliced block the same vectors with h = keep. Adapter sites: both applications' private fc1 / fc2 of a pair
    whose fc1 / fc2 is untied (rank map 'untie', or a composed entry's r1 / fc2 'untie') and the spliced blocks' fc1 /
    fc2, ordered by position then fc1, fc2; P = sum over sites of (in + out) per adapter rank. ViT-L HYB221: F =
    18,542,080, P = 80,896 (module docstring "Layout X")."""
    d, hidden = int(d), int(hidden)
    tie_lora = sum(T.spec_lora_params(spec, d, hidden).values())
    vec: Dict[int, int] = {}
    sites = []
    for a, b in spec.pairs:
        e = spec.mlp_entry(a, b)
        h = int(e.kappa) if e is not None else hidden
        ranks = spec.pair_ranks(a, b) or {m: spec.rank for m in T.MATRICES}
        for k in (a, b):
            vec[k] = 3 * d + d + h + d + 4 * d + 2 * d
        for m in ('fc1', 'fc2'):
            r = (e.r1 if m == 'fc1' else e.fc2) if e is not None else ranks[m]
            if r == T.UNTIE:
                out_f, in_f = (h, d) if m == 'fc1' else (d, h)
                sites += [dict(block=int(k), matrix=m, out=out_f, inp=in_f, kind='untied ' + m) for k in (a, b)]
    for k, kp in sorted(keep.items()):
        vec[int(k)] = 3 * d + d + int(kp) + d + 4 * d + 2 * d
        sites += [dict(block=int(k), matrix='fc1', out=int(kp), inp=d, kind='spliced fc1'),
                  dict(block=int(k), matrix='fc2', out=d, inp=int(kp), kind='spliced fc2')]
    sites.sort(key=lambda s: (s['block'], s['matrix']))
    P_ = sum(s['out'] + s['inp'] for s in sites)
    vectors = sum(vec.values())
    tied = sorted({int(k) for p in spec.pairs for k in p})
    return dict(F=tie_lora + vectors, P=P_, tie_lora=tie_lora, vectors=vectors, sites=sites,
                positions=sorted(set(tied) | {int(k) for k in keep}), spliced=sorted(int(k) for k in keep),
                tied_applications=len(tied))


def x_adapter_rank(counts: dict, adapter_rank: Optional[int], match_trainable: Optional[int]) -> dict:
    """--adapter-rank r, or --match-trainable N: the largest r >= 0 with F + r P <= N (refused when N < F)."""
    F_, P_ = int(counts['F']), int(counts['P'])
    if match_trainable is not None:
        n = int(match_trainable)
        if n < F_:
            raise ValueError(f'--match-trainable {n:,} < F = {F_:,}, the fixed trainable set of this student (tie '
                             'LoRA, biases, norms and LayerScale of the tied applications and the spliced blocks): '
                             'use --adapter-rank 0 (F trainable, disclosed against the budget) or a larger N')
        r = (n - F_) // P_ if P_ > 0 else 0
        out = dict(rule='--match-trainable N: the largest r with F + r P <= N', target=n)
    else:
        r = int(adapter_rank)
        if r < 0:
            raise ValueError(f'--adapter-rank must be >= 0, got {r}')
        out = dict(rule='--adapter-rank r', target=None)
    out.update(rank=r, F=F_, P=P_, trainable=F_ + r * P_, next_rank=r + 1,
               next_trainable=F_ + (r + 1) * P_ if P_ else None)
    return out


def x_spec_info(spec_text: str, tokens: int, manifest, device: str) -> dict:
    """Everything of a layout-X student spec that needs no model: scalefit's subject grammar (parse_subject; it must
    need admission: a HYB or a width-spliced tied subject), the HYB preflight (scalefit.preflight_hyb) or the TB0 tied
    spec (harness's own tied_spec / tied_rank_map on headfit's namespace), the plan run's recorded geometry, the spliced
    blocks' kept MLP widths (the width plan's plan.npz) and x_counts."""
    SF, HA, WP = _scalefit(), _harness(), _widthprune()
    from research_reset.vodepth import headfit as HF
    s = SF.parse_subject(spec_text)
    if s.get('kind') != 'tied' or not SF.needs_admission(s):
        raise ValueError(f'--student-spec {spec_text!r}: layout X takes a subject that needs admission (HYB tied:...:'
                         'mlp=<composed.json>[:wplan=...] or width-spliced tied:...:wplan=...:wblocks=...; '
                         'scalefit.needs_admission)')
    composed = None
    try:
        if SF.is_hyb(s):
            pre = SF.preflight_hyb(s, int(tokens), manifest, device)
            spec, dims, role, label = pre['spec'], pre['dims'], 'HYB', pre['label']
            splice = [int(k) for k in (pre['blocks'] or [])]
            hp = pre['hp']
            composed = dict(path=str(hp['path']), sha256=hp['file_sha256'], planned_trunk=hp['planned_trunk'],
                            planned_trunk_net=hp['planned_trunk_net'], width_credit=hp['width_credit'])
        else:
            ns = HF._tied_namespace(SF._base_subject(s), int(tokens), manifest, device)
            dims = SF.plan_dims(s['plan_dir'])
            spec = HA.tied_spec(ns, int(dims['depth']), s['metric'], HA.tied_rank_map(ns))
            splice = [int(k) for k in WP._blocks_arg(s['splice']['blocks_text'], int(dims['depth']))]
            role, label = 'TB0', None
    except (OSError, KeyError, TypeError) as e:
        raise ValueError(f'--student-spec {spec_text!r}: {type(e).__name__}: {e}') from None
    if not all(dims.get(k) for k in ('depth', 'd', 'hidden')):
        raise ValueError(f'{s["plan_dir"]}: the plan run records no depth / d / hidden (summary.json result.dims): F '
                         'cannot be computed before the build')
    depth, d, hidden = int(dims['depth']), int(dims['d']), int(dims['hidden'])
    if tuple(spec.blocks) != tuple(range(depth)) or tuple(spec.taps) != tuple(T.default_taps(depth)):
        raise ValueError(f'{spec.label}: layout X needs a full-depth student with the teacher\'s taps (the harness '
                         'reads and the heads read them)')
    tied = {k for p in spec.pairs for k in p}
    if set(splice) & tied:
        raise ValueError(f'spliced blocks {sorted(set(splice) & tied)} are tied in {spec.label}')
    keep, plan = {}, None
    if splice:
        wdir = Path(s['splice']['dir'])
        name = s['splice']['name']
        try:
            if name == 'selected':
                name = (json.loads((wdir / 'summary.json').read_text()).get('result') or {}).get('selected')
            npz = width_plan_npz(wdir)
            plans, _, _ = WP.read_plan_npz(npz)
        except (OSError, ValueError, KeyError) as e:
            raise ValueError(f'--student-spec: width plan {wdir}: {type(e).__name__}: {e}') from None
        if name not in plans:
            raise ValueError(f'--student-spec: width plan {wdir}: plan {s["splice"]["name"]!r} -> {name!r} not in '
                             f'{sorted(plans)}')
        mk = plans[name].mlp_keep
        if tuple(mk.shape) != (depth, hidden):
            raise ValueError(f'{npz}: plan shape {tuple(mk.shape)} != ({depth}, {hidden})')
        keep = {int(k): int(mk[k].sum()) for k in splice}
        plan = dict(dir=str(wdir), name=name, plan_npz_sha256=T.sha256_file(npz),
                    keep={str(k): v for k, v in keep.items()})
    return dict(s=s, spec=spec, role=role, label=label, dims=dims, splice=sorted(splice), keep=keep, plan=plan,
                composed=composed, counts=x_counts(spec, d, hidden, keep))


def check_x_args(args) -> Optional[dict]:
    """Layout X's refusals, before anything is written or loaded (main; Healer.check_new_options repeats them):
    the X options outside --layout X; --layout X without --student-spec / --student-ref, with a trunk source other
    than moge-vitl, --objective taps, without --harness-reads or a read at update 0, with any non-default option the
    spec fixes (X_FIXED), with both or neither of --match-trainable / --adapter-rank, r < 0, a spec that needs no
    admission, a reference row without a recorded backbone sha256, or N < F. Returns x_spec_info + the reference sha256
    and the adapter sizing (None for the other layouts)."""
    a = args
    if a.layout != 'X':
        for k, opt in (('student_spec', '--student-spec'), ('student_ref', '--student-ref'),
                       ('adapter_rank', '--adapter-rank')):
            if getattr(a, k, None) is not None:
                raise ValueError(f'{opt} applies to --layout X only')
        if getattr(a, 'rebuild_base', False):
            raise ValueError('--rebuild-base applies to --layout X only')
        return None
    if not getattr(a, 'student_spec', None):
        raise ValueError('--layout X needs --student-spec (a HYB or width-spliced tied subject, scalefit grammar)')
    if not getattr(a, 'student_ref', None):
        raise ValueError('--layout X needs --student-ref (the harness eval row the student must reproduce: G-A, G-B)')
    if getattr(a, 'trunk_source', 'dinov2') != 'moge-vitl':
        raise ValueError('--layout X needs --trunk-source moge-vitl (the student is a MoGe-2 ViT-L teacher subject)')
    if getattr(a, 'objective', 'taps') != 'heads':
        raise ValueError('--layout X trains with --objective heads only')
    if not getattr(a, 'harness_reads', False) or 0 not in _parse_ints(a.reads):
        raise ValueError('--layout X needs --harness-reads and a read at update 0 (--reads 0,...): the u0 read is the '
                         'admission gate G-B')
    for k, v in X_FIXED.items():
        if getattr(a, k, v) != v:
            raise ValueError(f'--{k.replace("_", "-")} does not apply to --layout X (the student spec fixes the '
                             'construction)')
    mt, ar = getattr(a, 'match_trainable', None), getattr(a, 'adapter_rank', None)
    if (mt is None) == (ar is None):
        raise ValueError('--layout X needs exactly one of --match-trainable N and --adapter-rank r')
    if ar is not None and int(ar) < 0:
        raise ValueError(f'--adapter-rank must be >= 0, got {ar}')
    info = x_spec_info(a.student_spec, int(a.tokens), a.manifest, a.device)
    ref = Path(a.student_ref)
    if not (ref / 'per_image.csv').is_file():
        raise ValueError(f'--student-ref {ref}: not a row directory (no per_image.csv)')
    rsha = _scalefit().ref_backbone_sha(ref)
    if not rsha:
        raise ValueError(f'--student-ref {ref}: the row records no backbone sha256 (harness_row.json / identity.json)')
    info['ref_backbone_sha256'] = rsha
    info['sizing'] = x_adapter_rank(info['counts'], ar, mt)
    return info


def x_available_gb() -> Optional[float]:
    """Available memory (GB): macOS free % (p1.mac_memory) x physical memory; elsewhere SC_AVPHYS_PAGES; None if
    unreadable."""
    try:
        page = os.sysconf('SC_PAGE_SIZE')
        free = P.mac_memory()[1]
        if free is not None:
            return float(free) / 100.0 * page * os.sysconf('SC_PHYS_PAGES') / 1e9
        return page * os.sysconf('SC_AVPHYS_PAGES') / 1e9
    except (ValueError, OSError, AttributeError, TypeError):
        return None


def x_other_mps_jobs() -> List[str]:
    """Other research_reset module processes that may use MPS (command without --device cpu), excluding this process
    and its ancestors (Amendment 26 section 10: never beside another MPS job)."""
    try:
        out = subprocess.run(['ps', '-Ao', 'pid=,ppid=,command='], capture_output=True, text=True, timeout=20).stdout
    except (OSError, subprocess.SubprocessError) as e:
        return [f'unknown: ps failed ({type(e).__name__})']
    rows, parent = [], {}
    for line in out.splitlines():
        parts = line.strip().split(None, 2)
        if len(parts) < 3 or not parts[0].isdigit() or not parts[1].isdigit():
            continue
        pid, ppid, cmd = int(parts[0]), int(parts[1]), parts[2]
        parent[pid] = ppid
        rows.append((pid, cmd))
    mine, p = set(), os.getpid()
    while p and p not in mine:
        mine.add(p)
        p = parent.get(p, 0)
    return [cmd[:240] for pid, cmd in rows if pid not in mine and '-m research_reset.' in cmd
            and '--device cpu' not in cmd and '--device=cpu' not in cmd]


def x_preconditions(args, device: torch.device, ckpt_dir: Path) -> dict:
    """materialize's preconditions: >= X_MIN_AVAIL_GB available memory, the disk check for the cache (the campaign
    footprint cap inside the campaign scratch, and --min-disk-free-gb after it), no other MPS job (device mps)."""
    failed = []
    avail = x_available_gb()
    rec = dict(min_available_gb=X_MIN_AVAIL_GB, available_gb=avail)
    if avail is None:
        rec['available_note'] = 'not readable: not checked'
    elif avail < X_MIN_AVAIL_GB:
        failed.append(f'available memory {avail:.1f} GB < {X_MIN_AVAIL_GB} GB')
    p = Path(ckpt_dir)
    while not p.exists() and p != p.parent:
        p = p.parent
    free = shutil.disk_usage(p).free
    rec.update(disk_free_bytes=free, cache_bytes_estimate=X_CACHE_DISK_BYTES,
               min_disk_free_gb=float(args.min_disk_free_gb))
    if free - X_CACHE_DISK_BYTES < float(args.min_disk_free_gb) * 1e9:
        failed.append(f'disk: {free} B free, {X_CACHE_DISK_BYTES} B cache, keep >= {args.min_disk_free_gb} GB')
    if Path(os.path.realpath(ckpt_dir)).is_relative_to(Path(os.path.realpath(SCRATCH))):
        from research_reset.vodepth import assets as A
        try:
            A.footprint(A.SCRATCH, A.DISK_CAP, extra=X_CACHE_DISK_BYTES, min_free=A.MIN_FREE)
            rec['footprint'] = 'within the campaign cap'
        except A.CapExceeded as e:
            failed.append(f'disk cap: {e}')
    if device.type == 'mps':
        jobs = x_other_mps_jobs()
        rec['other_mps_jobs'] = jobs
        if jobs:
            failed.append(f'{len(jobs)} other MPS job(s) running: {jobs[:2]}')
    else:
        rec['other_mps_jobs'] = f'not checked: --device {device.type}'
    rec.update(failed=failed, passed=not failed)
    return rec


def materialize_child(argv: Sequence[str], log: Path) -> int:
    """`python -m research_reset.vodepth.heal materialize ...` in a child process (this interpreter, the repository
    root as working directory), stdout and stderr appended to `log`. Returns its exit code. (Tests replace it by an
    in-process call.)"""
    log = Path(log)
    log.parent.mkdir(parents=True, exist_ok=True)
    with open(log, 'ab') as fh:
        fh.write(f'# {_now()} {sys.executable} -m research_reset.vodepth.heal {" ".join(argv)}\n'.encode())
        fh.flush()
        p = subprocess.run([sys.executable, '-m', 'research_reset.vodepth.heal', *argv], stdout=fh,
                           stderr=subprocess.STDOUT, cwd=str(REPO), env=dict(os.environ))
    return int(p.returncode)


def _x_mat_name(i: int, m: str, what: str) -> str:
    return f'blocks.{i}.{"attn" if m in ("qkv", "proj") else "mlp"}.{m}.{what}'


def _x_cache_name(i: int, name: str, spliced: bool) -> str:
    """The base_u0 name of parameter `name` of application i: the built backbone's own naming, where a spliced block's
    matrices are nn.Linear '.weight' (the student holds them as private TiedLinear '.shared_weight')."""
    parts = name.split('.')
    if spliced and len(parts) == 3 and parts[1] in T.MATRICES and parts[2] == 'shared_weight':
        name = '.'.join(parts[:2] + ['weight'])
    return f'blocks.{i}.{name}'


@torch.no_grad()
def x_cache_from_backbone(bb: nn.Module, positions: Sequence[int], spliced: Sequence[int]) -> dict:
    """The state of the built backbone's blocks at `positions`, each storage once (the first name of its tie group),
    with the module structure x_assemble rebuilds (per matrix TiedLinear / Linear, shapes, bias, LoRA rank and scale;
    the MLP class, kappa and keep digest of a composed MLP) and the tie groups (names of one Parameter)."""
    blocks = T._blocks(bb)
    spliced = {int(i) for i in spliced}
    structure, groups, tensors = {}, {}, {}
    for i in positions:
        blk = blocks[int(i)]
        if list(blk.named_buffers()):
            raise ValueError(f'block {i} holds buffers: not supported by the base cache')
        mats = {}
        for m in T.MATRICES:
            mod = T._linear(blk, m)
            if isinstance(mod, T.TiedLinear):
                if int(i) in spliced:
                    raise ValueError(f'spliced block {i} {m} is a TiedLinear')
                mats[m] = dict(cls='TiedLinear', weight=list(mod.shared_weight.shape), bias=mod.bias is not None,
                               rank=int(mod.rank), scale=float(mod.scale))
            elif isinstance(mod, nn.Linear):
                if int(i) not in spliced:
                    raise ValueError(f'tied application {i} {m} is an nn.Linear')
                mats[m] = dict(cls='Linear', weight=list(mod.weight.shape), bias=mod.bias is not None, rank=0,
                               scale=0.0)
            else:
                raise TypeError(f'block {i} {m}: {type(mod).__name__}')
        mlp = blk.mlp
        structure[str(int(i))] = dict(
            matrices=mats, spliced=int(i) in spliced, block_class=type(blk).__name__,
            mlp=(dict(cls='ComposedMLP', kappa=int(mlp.kappa), keep_sha256=str(mlp.keep_sha256))
                 if isinstance(mlp, T.ComposedMLP) else dict(cls=type(mlp).__name__)))
        for n, p in blk.named_parameters(remove_duplicate=False):
            name = f'blocks.{int(i)}.{n}'
            groups.setdefault(id(p), []).append(name)
            tensors.setdefault(id(p), p)
    cached = set(groups)
    for j, blk in enumerate(blocks):
        if j not in {int(i) for i in positions} and any(id(p) in cached for p in blk.parameters()):
            raise ValueError(f'block {j} (not cached) shares a parameter with a cached block')
    state = {names[0]: tensors[pid].detach().to('cpu').clone().contiguous() for pid, names in groups.items()}
    return dict(state=state, structure=structure, tie_groups=[names for names in groups.values() if len(names) > 1],
                names=sorted(n for names in groups.values() for n in names))


@torch.no_grad()
def x_reference_outputs(bb: nn.Module, device) -> Tuple[Dict[str, torch.Tensor], dict]:
    """The G-S fingerprint: get_intermediate_layers(n = every block, return_class_token=True) with norm False (block
    outputs) and True (final norm), patch and class tokens, on trunk_equality's seeded input (N(0, 1), seed 0, patch x
    TRUNK_CHECK_GRID pixels) on `device`; CPU copies + record (state_digest)."""
    ps = int(bb.patch_size)
    x = torch.randn(1, 3, TRUNK_CHECK_GRID[0] * ps, TRUNK_CHECK_GRID[1] * ps,
                    generator=torch.Generator().manual_seed(0)).to(device)
    n = list(range(len(T._blocks(bb))))
    out = {}
    for norm in (False, True):
        res = bb.get_intermediate_layers(x, n=n, return_class_token=True, norm=norm)
        for k, (pt, ct) in enumerate(res):
            tag = f'{"norm" if norm else "block"}{k:02d}'
            out[tag + '.patch'] = pt.detach().cpu().clone()
            out[tag + '.cls'] = ct.detach().cpu().clone()
    rec = dict(input=list(x.shape), seed=0, grid=list(TRUNK_CHECK_GRID), device=str(device), outputs=len(out),
               digest=_harness().state_digest(out),
               max_abs=max(float(t.abs().max()) for t in out.values()),
               what='get_intermediate_layers(n = every block, return_class_token=True), norm False and True')
    return out, rec


def x_gs_check(bb: nn.Module, gs: Dict[str, torch.Tensor], device) -> dict:
    """G-S: the export's fingerprint outputs vs the ones materialize recorded: pass iff the same outputs and max |diff|
    <= X_GS_TOL x max |recorded| (finite); bit-equality recorded."""
    out, rec = x_reference_outputs(bb, device)
    if set(out) != set(gs) or any(tuple(out[k].shape) != tuple(gs[k].shape) for k in gs):
        return dict(gate='G-S', passed=False, reason='the outputs differ in names or shapes', digest=rec['digest'])
    worst = max(float((out[k].double() - gs[k].double()).abs().max()) for k in gs)
    ref = max(float(gs[k].double().abs().max()) for k in gs)
    same = all(torch.equal(out[k], gs[k]) for k in gs)
    ok = math.isfinite(worst) and worst <= X_GS_TOL * ref
    return dict(gate='G-S', passed=bool(ok), bit_equal=bool(same), max_abs_diff=worst, max_abs_recorded=ref,
                tol=X_GS_TOL, rule='max |export - recorded| <= X_GS_TOL x max |recorded|', digest=rec['digest'],
                outputs=len(gs), device=str(device))


def x_save_base(path: Path, state: Dict[str, torch.Tensor], gs: Dict[str, torch.Tensor], meta: dict) -> Tuple[int, str]:
    """Atomic weights-only torch.save of {'format', 'state', 'gs', 'meta'}. Returns (bytes, sha256)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + '.part')
    torch.save(dict(format=X_BASE_FORMAT, state=state, gs=gs, meta=meta), part)
    with open(part, 'rb') as f:
        os.fsync(f.fileno())
    os.replace(part, path)
    return path.stat().st_size, sha256_file(path)


def x_load_base(json_path: Path, pt_path: Path, expect: dict) -> Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor],
                                                                        dict]:
    """base_u0.json checked against this run (`expect`: spec, ROW, digests, teacher, tokens), base_u0.pt against its
    recorded sha256, weights-only load, the state and G-S content digests against the record."""
    HA = _harness()
    rec = json.loads(Path(json_path).read_text())
    diff = [k for k, v in expect.items() if rec.get(k) != v]
    if diff:
        raise ValueError(f'{json_path}: the recorded base differs from this run in {diff} (' + '; '.join(
            f'{k}: {str(rec.get(k))[:40]!r} != {str(expect[k])[:40]!r}' for k in diff[:3]) + ')')
    pt_path = Path(pt_path)
    if str(pt_path) != (rec.get('file') or {}).get('path'):
        raise ValueError(f'{json_path}: records the base at {(rec.get("file") or {}).get("path")}, this run reads '
                         f'{pt_path}')
    sha = sha256_file(pt_path)
    if sha != rec['file']['sha256']:
        raise ValueError(f'{pt_path}: sha256 {sha[:12]} != recorded {rec["file"]["sha256"][:12]}')
    obj = torch.load(str(pt_path), map_location='cpu', weights_only=True)
    if obj.get('format') != X_BASE_FORMAT:
        raise ValueError(f'{pt_path}: not a layout-X base ({obj.get("format")!r})')
    state, gs = obj['state'], obj['gs']
    if HA.state_digest(state) != rec['content_digest'] or HA.state_digest(gs) != rec['gs']['digest']:
        raise ValueError(f'{pt_path}: content digests differ from {json_path}')
    return state, gs, rec


@torch.no_grad()
def x_assemble(base, state: Dict[str, torch.Tensor], rec: dict, spec: T.TieSpec) -> HybTrunk:
    """The only assembly of a layout-X student (first run, resume, export): tying's own pieces in the recorded shapes
    over heal's base (per tied pair SharedWeights(shared, untied), tied_application of the base block, ComposedMLP(kappa)
    for a composed MLP; per spliced block a tied_application whose four matrices are private), the base's embedding,
    final norm and every other block; then a strict load of the cached state (every recorded tensor used once, names
    and shapes equal) and the tie groups checked equal to the recorded ones. Returns HybTrunk (frozen, eval) on the
    base's device."""
    positions = [int(i) for i in rec['positions']]
    spliced = {int(i) for i in rec['spliced']}
    struct = rec['structure']
    alias = {n: g[0] for g in rec['tie_groups'] for n in g}
    blocks = T._blocks(base)
    if tuple(spec.blocks) != tuple(range(len(blocks))):
        raise ValueError(f'{spec.label}: layout X needs a full-depth spec on the base\'s {len(blocks)} blocks')
    tied_pos = {spec.blocks.index(k) for p in spec.pairs for k in p}
    if set(positions) != tied_pos | spliced or tied_pos & spliced:
        raise ValueError(f'base positions {positions} != tied {sorted(tied_pos)} + spliced {sorted(spliced)}')

    def get(name):
        c = alias.get(name, name)
        if c not in state:
            raise ValueError(f'{X_BASE_FILE}: no tensor {name}')
        return state[c]

    apps, shared = {}, []
    for a, b in spec.pairs:
        ia, ib = spec.blocks.index(a), spec.blocks.index(b)
        sh, untied = {}, {}
        biases, lora = {'a': {}, 'b': {}}, {'a': {}, 'b': {}}
        for m in T.MATRICES:
            ra, rb = struct[str(ia)]['matrices'][m], struct[str(ib)]['matrices'][m]
            if ra['cls'] != 'TiedLinear' or rb['cls'] != 'TiedLinear':
                raise ValueError(f'pair ({a}, {b}) {m}: the base records {ra["cls"]} / {rb["cls"]}')
            na, nb = _x_mat_name(ia, m, 'shared_weight'), _x_mat_name(ib, m, 'shared_weight')
            if alias.get(na, na) == alias.get(nb, nb):
                sh[m] = get(na)
            else:
                untied[m + '_a'], untied[m + '_b'] = get(na), get(nb)
            for u, i, r in (('a', ia, ra), ('b', ib, rb)):
                biases[u][m] = get(_x_mat_name(i, m, 'bias')) if r['bias'] else None
                if int(r['rank']) > 0:
                    if float(r['scale']) != 1.0:
                        raise ValueError(f'application {i} {m}: LoRA scale {r["scale"]} (tying builds alpha = r)')
                    lora[u][m] = (get(_x_mat_name(i, m, 'lora_A')), get(_x_mat_name(i, m, 'lora_B')))
                else:
                    lora[u][m] = None
        sw = T.SharedWeights(sh, untied)
        priv = ((lambda u: {m: sw.untied[m + '_' + u] for m in T.MATRICES if m + '_' + u in sw.untied}) if untied
                else (lambda u: None))
        for u, i, k in (('a', ia, a), ('b', ib, b)):
            app = T.tied_application(blocks[k], sw, biases[u], lora[u], priv(u))
            mr = struct[str(i)]['mlp']
            if mr['cls'] == 'ComposedMLP':
                app.mlp = T.ComposedMLP(app.mlp.fc1, app.mlp.act, app.mlp.fc2, app.mlp.drop, int(mr['kappa']),
                                        str(mr['keep_sha256']))
            apps[i] = app
        shared.append(sw)
    for i in sorted(spliced):
        mats = struct[str(i)]['matrices']
        if any(mats[m]['cls'] != 'Linear' for m in T.MATRICES):
            raise ValueError(f'spliced block {i}: the base records {[mats[m]["cls"] for m in T.MATRICES]}')
        sw = T.SharedWeights({}, {m + '_s': get(_x_mat_name(i, m, 'weight')) for m in T.MATRICES})
        bias = {m: get(_x_mat_name(i, m, 'bias')) if mats[m]['bias'] else None for m in T.MATRICES}
        apps[i] = T.tied_application(blocks[spec.blocks[i]], sw, bias, {},
                                     {m: sw.untied[m + '_s'] for m in T.MATRICES})
        shared.append(sw)
    # strict load: every parameter of every assembled application from the cache, every cached tensor used
    used, groups = set(), {}
    for i, app in apps.items():
        for n, p in app.named_parameters(remove_duplicate=False):
            cn = _x_cache_name(i, n, i in spliced)
            t = get(cn)
            if tuple(t.shape) != tuple(p.shape) or t.dtype != p.dtype:
                raise ValueError(f'{cn}: base {tuple(t.shape)} {t.dtype} != assembled {tuple(p.shape)} {p.dtype}')
            if p.data_ptr() != t.data_ptr():
                p.copy_(t.to(p.device))
            used.add(cn)
            groups.setdefault(id(p), []).append(cn)
        if list(app.named_buffers()):
            raise ValueError(f'assembled application {i} holds buffers')
    names = set(rec['names'])
    if used != names:
        raise ValueError(f'strict load: {sorted(names - used)[:3]} recorded but not assembled, {sorted(used - names)[:3]} '
                         'assembled but not recorded')
    got = sorted(sorted(g) for g in groups.values() if len(g) > 1)
    if got != sorted(sorted(g) for g in rec['tie_groups']):
        raise ValueError('the assembled tie groups differ from the recorded ones')
    dev = next(base.parameters()).device
    for sw in shared:
        sw.to(dev)
    for app in apps.values():
        app.to(dev)
    trunk = HybTrunk(base, [apps.get(i, blocks[k]) for i, k in enumerate(spec.blocks)], spec.taps, spec, shared,
                     positions, sorted(spliced))
    return trunk.requires_grad_(False).eval()


@torch.no_grad()
def _x_weight(mod: T.TiedLinear) -> torch.Tensor:
    """The matrix a module exports: an adapter folded into its own same-shape matrix, W' = cast(W64 + s B64 A64), only
    while B has a non-zero entry (B = 0 keeps W's bytes: no -0.0 -> +0.0); otherwise a copy of W."""
    w = mod.shared_weight.detach()
    if isinstance(mod, AdapterLinear) and int(torch.count_nonzero(mod.lora_B.detach())) > 0:
        w64 = w.cpu().double() + mod.scale * (mod.lora_B.detach().cpu().double() @ mod.lora_A.detach().cpu().double())
        return w64.to(w.dtype).to(w.device).contiguous()
    return w.clone().contiguous()


def _x_linear(mod: T.TiedLinear) -> nn.Linear:
    w = _x_weight(mod)
    lin = nn.Linear(w.shape[1], w.shape[0], bias=mod.bias is not None, device='meta', dtype=w.dtype)
    lin.weight = nn.Parameter(w, requires_grad=False)
    if mod.bias is not None:
        lin.bias = nn.Parameter(mod.bias.detach().clone().contiguous(), requires_grad=False)
    return lin


def _x_private(mod: AdapterLinear) -> T.TiedLinear:
    return T.TiedLinear(nn.Parameter(_x_weight(mod), requires_grad=False),
                        None if mod.bias is None else mod.bias.detach().clone().contiguous())


@torch.no_grad()
def export_x(student: HybTrunk) -> nn.Module:
    """The layout-X student as a backbone of the base's class (the harness reads, `heal export`): the adapted
    applications copied together (one deepcopy, so a pair's shared matrix stays one tensor: the tie factors are NOT
    merged, merging would untie the pair), with every AdapterLinear folded into a plain private TiedLinear (_x_weight),
    every module of a spliced block's matrices back to nn.Linear, every CPULayerNorm an nn.LayerNorm; the embedding,
    final norm and every other block the base's own. At u0 (B = 0) its state is the admitted base's byte for byte."""
    if not isinstance(student, HybTrunk):
        raise TypeError('export_x exports layout-X students only')
    base = student.base
    pos = list(student.adapted)
    spliced = set(student.spliced)
    memo = {}
    for i in pos:
        for mod in student.apps[i].modules():
            if isinstance(mod, T.TiedLinear) and i in spliced:
                memo[id(mod)] = _x_linear(mod)
            elif isinstance(mod, AdapterLinear):
                memo[id(mod)] = _x_private(mod)
            elif isinstance(mod, CPULayerNorm):
                memo[id(mod)] = _plain_layernorm(mod)
    copied = copy.deepcopy(nn.ModuleList([student.apps[i] for i in pos]), memo).requires_grad_(False).eval()
    blocks = list(student.apps)
    for j, i in enumerate(pos):
        blocks[i] = copied[j]
    memo2 = {id(m): m for m in base.children()}
    memo2.update({id(p): p for p in base._parameters.values() if p is not None})
    memo2.update({id(b): b for b in base._buffers.values() if b is not None})
    memo2[id(base.blocks)] = nn.ModuleList(blocks)
    return copy.deepcopy(base, memo2).eval()


@torch.no_grad()
def x_add_adapters(student: HybTrunk, sites: Sequence[dict], rank: int, seed: int) -> List[dict]:
    """Zero-B LoRA adapters (rank r, alpha = r) on the x_counts sites: A ~ U(-1/sqrt(in), 1/sqrt(in)) drawn in float64
    from one CPU generator seeded by `seed`, site by site in x_counts order (position, then fc1, fc2), cast to the model
    dtype; B = 0. Each site must be a private, LoRA-free TiedLinear (a SharedWeights.untied matrix). r = 0: none."""
    if int(rank) <= 0:
        return []
    untied_ids = {id(p) for sw in student.shared for p in getattr(sw, 'untied', {}).values()}
    g = torch.Generator().manual_seed(int(seed))
    out = []
    for s in sites:
        app = student.apps[student.spec.blocks.index(int(s['block']))]
        m = s['matrix']
        mod = T._linear(app, m)
        if type(mod) is not T.TiedLinear or mod.lora_A is not None or id(mod.shared_weight) not in untied_ids:
            raise ValueError(f'adapter site {s["block"]}.{m}: not a private LoRA-free TiedLinear')
        w = mod.shared_weight
        if (int(w.shape[0]), int(w.shape[1])) != (int(s['out']), int(s['inp'])):
            raise ValueError(f'adapter site {s["block"]}.{m}: {tuple(w.shape)} != planned ({s["out"]}, {s["inp"]})')
        n_in = int(w.shape[1])
        A = ((torch.rand(int(rank), n_in, generator=g, dtype=torch.float64) * 2 - 1) / math.sqrt(n_in))
        A = A.to(w.dtype).to(w.device)
        B = torch.zeros(int(w.shape[0]), int(rank), dtype=w.dtype, device=w.device)
        setattr(app.mlp, m, AdapterLinear(w, mod.bias, A, B, alpha=float(rank)))
        out.append(dict(s, rank=int(rank)))
    return out


def cmd_materialize(args) -> int:
    """`heal materialize` (the child process `heal run --layout X` spawns once): build the subject exactly as VOD-E024
    / scalefit did (harness.load_teacher, scalefit.resolve_subject / build_subject with heal's memory guard), gate G-A
    (the built backbone sha256 = the reference row's), and cache the admitted base: <ckpt-dir>/base_u0.pt (the cached
    blocks' state, each storage once, and the G-S fingerprint) and <exp>/base/base_u0.json (structure, tie groups,
    digests, file sha256). Writes <exp>/base/materialize.json in every case. Exit 0 cached, 3 not admitted (no cache),
    4 stopped (preconditions or the memory guard), 130 interrupted, 1 failed."""
    SF, HA = _scalefit(), _harness()
    exp = Path(args.exp_dir)
    bdir = exp / X_BASE_DIR
    bdir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = Path(args.ckpt_dir) if args.ckpt_dir else CKPT_ROOT / exp.name
    rec = dict(command='materialize', time=_now(), pid=os.getpid(), student_spec=args.student_spec,
               student_ref=str(args.student_ref), device=args.device, tokens=int(args.tokens), status='running')
    t0 = time.time()
    status, device = 'failed', None
    teacher = sbb = None
    try:
        info = x_spec_info(args.student_spec, int(args.tokens), args.manifest, args.device)
        ref = Path(args.student_ref)
        rsha = SF.ref_backbone_sha(ref)
        if not rsha:
            raise ValueError(f'--student-ref {ref}: the row records no backbone sha256')
        device = backend.select_device(args.device)
        limits = GuardLimits(
            abort_driver_bytes=None if args.abort_gb is None or args.abort_gb < 0 else args.abort_gb * 1e9,
            max_mem_bytes=None if args.max_mem_gb is None or args.max_mem_gb < 0 else args.max_mem_gb * 1e9,
            min_free_pct=None if args.min_free_pct < 0 else args.min_free_pct,
            max_swap_growth_mib=None if args.max_swap_growth_mib < 0 else args.max_swap_growth_mib,
            swap0_mib=P.mac_memory()[0])
        rec['preconditions'] = pre = x_preconditions(args, device, ckpt_dir)
        if not pre['passed']:
            raise Stop('stopped', 'materialize preconditions: ' + '; '.join(pre['failed']), dict(preconditions=pre))
        guards = []

        def guard(where: str) -> None:
            rep = memory_reading(device)
            guards.append(dict(where=where, rss=rep.get('process_max_rss_bytes'),
                               driver=rep.get('mps_driver_allocated_bytes'), free_pct=rep.get('free_pct')))
            hit = guard_decision(rep, limits, 0)
            if hit:
                raise Stop(hit[0], f'{where}: {hit[1]}', dict(where=where, reading=rep))

        rec['guards'] = guards
        teacher = HA.load_teacher(args.device)
        bb = HA.teacher_backbone(teacher)
        teacher_sha = HA.backbone_digest(bb)
        guard('teacher loaded')
        s = SF.resolve_subject(info['s'], teacher, int(args.tokens), Path(args.manifest), args.device)
        sbb, ident = SF.build_subject(s, teacher, int(args.tokens), Path(args.manifest), device, bdir, guard=guard)
        guard('subject built')
        lab = ident.get('tie_spec')
        if lab is not None and lab != info['spec'].label:
            raise AssertionError(f'built spec {lab} != the spec read from the records {info["spec"].label}')
        ga = dict(gate='G-A', rule='the built backbone sha256 must equal the reference row\'s (scalefit hyb_admit)',
                  reference=str(ref), reference_backbone_sha256=rsha, built_backbone_sha256=ident['backbone_sha256'],
                  passed=bool(rsha == ident['backbone_sha256']))
        rec.update(identity=SF._jsonable(ident), ga=ga, identity_vs_reference=SF.identity_vs_reference(ident, ref),
                   teacher_backbone_sha256=teacher_sha)
        if not ga['passed']:
            status = 'not_admitted'
            print(f'G-A failed: built {ident["backbone_sha256"][:12]} != reference {rsha[:12]} ({ref}): not admitted, '
                  'nothing cached', flush=True)
            return X_CHILD_EXIT[status]
        positions, spliced = info['counts']['positions'], info['counts']['spliced']
        cache = x_cache_from_backbone(sbb, positions, spliced)
        gs, gs_rec = x_reference_outputs(sbb, device)
        HA_digest = HA.state_digest(cache['state'])
        path = ckpt_dir / X_BASE_FILE
        nbytes, fsha = x_save_base(path, cache['state'], gs, dict(student_spec=args.student_spec, student_ref=str(ref),
                                                                    backbone_sha256=ident['backbone_sha256'],
                                                                    content_digest=HA_digest, time=_now()))
        keys = ('composed_sha256', 'mlp_plan_digest', 'rank_map_digest', 'stats_sha256', 'stats_ids_sha256',
                'means_sha256', 'hyb_moments_sha256', 'plan_sha256')
        digests = {k: ident.get(k) for k in keys if ident.get(k) is not None}
        if ident.get('hyb_split'):
            digests['hyb_split_sha256'] = (ident['hyb_split'] or {}).get('split_sha256')
        if ident.get('width_splice'):
            digests['width_splice'] = {k: ident['width_splice'].get(k) for k in
                                       ('dir', 'name', 'plan_sha256', 'plan_digest', 'blocks', 'keep',
                                        'block_comp_digest', 'removed_params')}
        out = dict(format=X_BASE_FORMAT, time=_now(), student_spec=args.student_spec, student_ref=str(ref),
                   spec_label=info['spec'].label, role=info['role'], harness_label=ident.get('harness_label'),
                   tokens=int(args.tokens), device=str(device), teacher_identity=(
                       getattr(teacher, 'harness_record', None) or {}).get('identity'),
                   teacher_backbone_sha256=teacher_sha, ref_backbone_sha256=rsha,
                   backbone_sha256=ident['backbone_sha256'], backbone_params=int(ident['backbone_params']),
                   positions=positions, spliced=spliced, structure=cache['structure'], tie_groups=cache['tie_groups'],
                   names=cache['names'], content_digest=HA_digest,
                   unique_params=int(sum(t.numel() for t in cache['state'].values())),
                   file=dict(path=str(path), sha256=fsha, bytes=int(nbytes)), gs=gs_rec, ga=ga,
                   identity_vs_reference=rec['identity_vs_reference'], digests=digests,
                   deviations=list(ident.get('deviations') or []), counts={k: v for k, v in info['counts'].items()
                                                                           if k != 'sites'},
                   code=HA.code_identity())
        P.atomic_json(bdir / X_BASE_JSON, out)
        rec.update(base=dict(json=str(bdir / X_BASE_JSON), file=out['file'], content_digest=HA_digest,
                             unique_params=out['unique_params']))
        status = 'complete'
        print(f'materialize: {info["spec"].label} admitted (G-A {rsha[:12]}); base cached -> {path} '
              f'({nbytes / 1e6:.1f} MB, sha256 {fsha[:12]})', flush=True)
        return X_CHILD_EXIT[status]
    except Stop as e:
        status = 'stopped'
        rec['stop'] = dict(kind=e.kind, message=str(e), **e.record)
        print(f'STOP ({e.kind}): {e}', file=sys.stderr, flush=True)
        return X_CHILD_EXIT[status]
    except KeyboardInterrupt as e:
        status = 'interrupted'
        rec['stop'] = dict(kind='interrupted', message=str(e) or 'KeyboardInterrupt')
        return X_CHILD_EXIT[status]
    except Exception as e:      # noqa: BLE001  (recorded; exit 1)
        status = 'failed'
        rec.update(error=f'{type(e).__name__}: {e}', traceback=traceback.format_exc())
        traceback.print_exc()
        return X_CHILD_EXIT[status]
    finally:
        teacher = sbb = None    # noqa: F841
        gc.collect()
        if device is not None:
            P.free(device)
        rec.update(status=status, exit_code=X_CHILD_EXIT[status], seconds=time.time() - t0,
                   memory=memory_reading(device) if device is not None else None, time_end=_now())
        P.atomic_json(bdir / 'materialize.json', rec)
