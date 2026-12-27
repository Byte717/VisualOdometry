    # -- layout X (VOD-E030; module docstring "Layout X") ----------------------------------------------------------
    def x_child_argv(self) -> List[str]:
        a = self.args
        return ['materialize', '--exp-dir', str(self.out), '--manifest', str(a.manifest), '--student-spec',
                str(a.student_spec), '--student-ref', str(a.student_ref), '--tokens', str(int(a.tokens)), '--device',
                str(a.device), '--ckpt-dir', str(self.ckpt_dir), '--abort-gb', str(a.abort_gb), '--max-mem-gb',
                str(a.max_mem_gb), '--min-free-pct', str(a.min_free_pct), '--max-swap-growth-mib',
                str(a.max_swap_growth_mib), '--min-disk-free-gb', str(a.min_disk_free_gb)]

    def x_materialize(self) -> str:
        """Before load_moge_base: the admitted frozen base (<exp>/base/base_u0.json + <ckpt-dir>/base_u0.pt). Recorded
        and present: reused. Missing: `heal materialize` in a child process (materialize_child), once; a base that was
        recorded (or a run that trained) but whose cache is gone is refused unless --rebuild-base, which re-materialises
        and must reproduce the recorded digests. The parent lists the file in checkpoints.csv (kind 'base_u0')."""
        a = self.args
        bdir = self.out / X_BASE_DIR
        jpath, pt = bdir / X_BASE_JSON, self.ckpt_dir / X_BASE_FILE
        rebuild = bool(getattr(a, 'rebuild_base', False))
        old = json.loads(jpath.read_text()) if jpath.is_file() else None
        if old is not None and pt.is_file() and not rebuild:
            self.log(f'layout X: recorded base {pt.name} (sha256 {old["file"]["sha256"][:12]}, backbone '
                     f'{old["backbone_sha256"][:12]}) reused')
            return 'recorded'
        started = bool(P.read_csv(self.out / 'train_log.csv')) or any(
            r.get('kind') != 'base_u0' for r in P.read_csv(self.out / 'checkpoints.csv'))
        if (old is not None or started) and not rebuild:
            raise ValueError(f'layout X: the admitted base {pt} is missing (' + ('recorded in ' + str(jpath) if old
                             else 'the run has checkpoints') + '): refused; pass --rebuild-base to re-materialise it '
                             '(it must reproduce the recorded digest)')
        if old is not None:
            jpath.rename(bdir / f'base_u0.before_rebuild_{time.strftime("%Y%m%dT%H%M%S")}.json')
        log = bdir / 'materialize.log'
        self.log(f'layout X: materialising the frozen base in a child process (log {log})')
        self.progress(phase='materialize')
        t0 = time.time()
        rc = materialize_child(self.x_child_argv(), log)
        mpath = bdir / 'materialize.json'
        mrec = json.loads(mpath.read_text()) if mpath.is_file() else {}
        self.x_materialize_record = {k: mrec.get(k) for k in ('status', 'exit_code', 'seconds', 'ga', 'preconditions',
                                                               'memory', 'guards', 'error', 'stop')}
        if rc == X_CHILD_EXIT['not_admitted']:
            ga = mrec.get('ga') or {}
            raise Stop('not_admitted', f'G-A: the built backbone sha256 {str(ga.get("built_backbone_sha256"))[:12]} '
                       f'!= the reference row\'s {str(ga.get("reference_backbone_sha256"))[:12]} ({a.student_ref}); '
                       'nothing cached', dict(materialize=self.x_materialize_record))
        if rc == X_CHILD_EXIT['stopped']:
            raise Stop('stopped', f'materialize stopped: {(mrec.get("stop") or {}).get("message")}',
                       dict(materialize=self.x_materialize_record))
        if rc == X_CHILD_EXIT['interrupted']:
            raise KeyboardInterrupt('materialize interrupted')
        if rc != 0 or not jpath.is_file():
            raise RuntimeError(f'heal materialize failed (exit {rc}): {mrec.get("error")} (log {log})')
        new = json.loads(jpath.read_text())
        if old is not None and (new['backbone_sha256'], new['content_digest']) != (old['backbone_sha256'],
                                                                                   old['content_digest']):
            raise ValueError(f'--rebuild-base: the re-materialised base (backbone {new["backbone_sha256"][:12]}, '
                             f'content {new["content_digest"][:12]}) differs from the recorded one (backbone '
                             f'{old["backbone_sha256"][:12]}, content {old["content_digest"][:12]})')
        row = dict(time=_now(), kind='base_u0', update=self.state['update'], path=new['file']['path'],
                   bytes=new['file']['bytes'], sha256=new['file']['sha256'], with_optimizer=0, elapsed_s=self.elapsed())
        self.sink('checkpoints.csv', CKPT_FIELDS).write(row)
        self.log(f'layout X: base materialised in {time.time() - t0:.0f}s -> {pt.name} ({new["file"]["bytes"] / 1e6:.1f}'
                 f' MB, sha256 {new["file"]["sha256"][:12]}; G-A passed, backbone {new["backbone_sha256"][:12]})')
        return 'materialised' if old is None else 'rebuilt'

    def x_checks(self, student: HybTrunk, rec: dict, gs: Optional[Dict[str, torch.Tensor]], where: str) -> dict:
        """G-A': export_x(student) has the recorded backbone sha256 (= the reference row's) and parameter count; G-S
        (when gs is given): its fingerprint outputs equal materialize's within X_GS_TOL. Raises on failure."""
        HA = _harness()
        bb = export_x(student)
        n = sum(p.numel() for p in bb.parameters())
        digest = HA.backbone_digest(bb)
        out = dict(where=where, gate="G-A'", digest=digest, recorded=rec['backbone_sha256'],
                   reference=rec['ref_backbone_sha256'], export_params=int(n),
                   expected_params=int(rec['backbone_params']),
                   passed=bool(digest == rec['backbone_sha256'] == rec['ref_backbone_sha256']
                               and n == int(rec['backbone_params'])))
        if gs is not None:
            out['gs'] = x_gs_check(bb, gs, self.device)
        del bb
        if not out['passed'] or (gs is not None and not out['gs']['passed']):
            raise RuntimeError(f"layout X ({where}): G-A' / G-S failed: {out}")
        return out

    def build_x(self, ln_fix: bool) -> None:
        """Layout X: the recorded base checked and loaded (x_load_base), x_assemble, G-A' and G-S, the adapters
        (x_add_adapters at the --adapter-rank / --match-trainable rank), the LayerNorm fix, set_trainable, the
        trainable set asserted against x_counts (total, LoRA, vectors) and G-A' again with the adapters (B = 0)."""
        a = self.args
        SF = _scalefit()
        xi = self.x_pre
        self.spec = xi['spec']
        depth, d = len(self.base.blocks), int(self.base.embed_dim)
        hidden = int(self.base.blocks[0].mlp.fc1.out_features)
        dm = xi['dims']
        if (depth, d, hidden) != (int(dm['depth']), int(dm['d']), int(dm['hidden'])):
            raise ValueError(f'layout X: the base is depth {depth} d {d} MLP {hidden}; the plan run records {dm}')
        rsha = SF.ref_backbone_sha(Path(a.student_ref))
        expect = dict(format=X_BASE_FORMAT, student_spec=str(a.student_spec), student_ref=str(a.student_ref),
                      spec_label=self.spec.label, ref_backbone_sha256=rsha, backbone_sha256=rsha,
                      teacher_backbone_sha256=self.trunk_sha, tokens=int(a.tokens),
                      positions=xi['counts']['positions'], spliced=xi['counts']['spliced'])
        t0 = time.time()
        jpath = self.out / X_BASE_DIR / X_BASE_JSON
        state, gs, rec = x_load_base(jpath, self.ckpt_dir / X_BASE_FILE, expect)
        student = x_assemble(self.base, state, rec, self.spec)
        del state
        teacher = T.TyingBuilder(self.base, max_cached=128).build(T.variant('L', depth)).eval()
        checks = dict(assembled=self.x_checks(student, rec, gs, 'assembled'))
        sizing = x_adapter_rank(xi['counts'], getattr(a, 'adapter_rank', None), getattr(a, 'match_trainable', None))
        r = int(sizing['rank'])
        sites = x_add_adapters(student, xi['counts']['sites'], r, int(a.seed))
        n_fix = apply_ln_fix(student) if ln_fix else 0
        info = set_trainable(student, teacher)
        c = xi['counts']
        want = dict(trainable=int(sizing['trainable']), lora=int(c['tie_lora']) + r * int(c['P']),
                    vectors=int(c['vectors']))
        got = dict(trainable=int(info['trainable']), lora=int(info['by_kind'].get('lora', 0)),
                   vectors=int(sum(info['by_kind'].get(k, 0) for k in ('bias', 'norm', 'layerscale'))))
        if got != want:
            raise AssertionError(f'layout X trainable set {got} != x_counts {want}')
        checks['with_adapters'] = self.x_checks(student, rec, None, 'u0 with adapters (B = 0)')
        names_sha = hashlib.sha256('\n'.join(info['trainable_names']).encode()).hexdigest()
        info.update(ln_fix_modules=n_fix, common_prefix=T.common_prefix(student, teacher),
                    spec=dict(label=self.spec.label, blocks=list(self.spec.blocks), pairs=[list(p) for p in
                                                                                         self.spec.pairs],
                              taps=list(self.spec.taps), adapted=list(student.adapted), spliced=list(student.spliced)))
        self.x_info = dict(
            layout='X', role=xi['role'], student_spec=str(a.student_spec), student_ref=str(a.student_ref),
            spec_label=self.spec.label, harness_label=rec.get('harness_label'),
            base=dict(json=str(jpath), file=rec['file']['path'], file_sha256=rec['file']['sha256'],
                      bytes=rec['file']['bytes'], backbone_sha256=rec['backbone_sha256'],
                      backbone_params=rec['backbone_params'], content_digest=rec['content_digest'],
                      digests=rec.get('digests'), deviations=rec.get('deviations'),
                      materialize=getattr(self, 'x_materialize_record', None) or 'recorded (reused)'),
            counts={k: v for k, v in c.items() if k != 'sites'}, sizing=sizing,
            adapter=dict(rank=r, alpha=r, sites=[{k: s[k] for k in ('block', 'matrix', 'out', 'inp', 'kind')}
                                                 for s in c['sites']] if r > 0 else [],
                         init=LORA_INIT_D['A'], init_B='zeros', order='position, then fc1, fc2 (x_counts)'),
            plan=xi['plan'], composed=xi['composed'], checks=checks, trainable_names_sha256=names_sha,
            admission=None, seconds=time.time() - t0)
        self.student, self.teacher, self.model_info = student, teacher, info
        info['x'] = self.x_info
        self.log(f'layout X: {self.spec.label} ({xi["role"]}) assembled from the admitted base (G-A\' '
                 f'{rec["backbone_sha256"][:12]}, G-S max |diff| {checks["assembled"]["gs"]["max_abs_diff"]:.3g}, '
                 f'bit-equal {checks["assembled"]["gs"]["bit_equal"]}); adapters rank {r} on {len(sites)} sites '
                 f'({sizing["rule"]}): {info["trainable"]:,} trainable (F {c["F"]:,} + {r} x {c["P"]:,})')

    def x_admit(self, ckpt_row: Optional[dict]) -> dict:
        """G-B (before update 1): this run's u0 harness read must equal the reference row in every scored column
        (scalefit.compare_rows); recorded in admission.json; a recorded pass for the same reference and u0 checkpoint
        is reused (never repeated). Otherwise Stop('not_admitted')."""
        SF = _scalefit()
        a = self.args
        label = f'{self.out.name}@u0000'
        sha = '' if ckpt_row is None else str(ckpt_row.get('sha256') or '')
        path = self.out / X_ADMISSION_FILE
        if path.is_file():
            adm = json.loads(path.read_text())
            if adm.get('passed') is True and adm.get('reference') == str(a.student_ref) and \
                    adm.get('u0_ckpt_sha256') == sha:
                self.x_info['admission'] = adm
                self.log(f'G-B: recorded admission ({path.name}) reused')
                return adm
        rows = [r for r in self.harness_rows() if r['label'] == label and r['status'] in HARNESS_OK]
        if not rows:
            raise RuntimeError(f'G-B: no complete u0 harness read ({label})')
        row_dir = Path(rows[-1]['row_dir'])
        cmp = SF.compare_rows(row_dir, Path(a.student_ref))
        ident = {}
        if (row_dir / 'identity.json').is_file():
            ident = json.loads((row_dir / 'identity.json').read_text())
        adm = dict(gate='G-B', rule='the u0 harness read equals the reference row in every scored column '
                                    '(scalefit.compare_rows: per_image.csv minus VOLATILE, by frame and mode)',
                   reference=str(a.student_ref), u0_row=str(row_dir), u0_ckpt_sha256=sha,
                   u0_student_sha256=ident.get('student_sha256'), compare=cmp, passed=bool(cmp['identical']),
                   time=_now())
        P.atomic_json(path, adm)
        self.x_info['admission'] = adm
        if not adm['passed']:
            raise Stop('not_admitted', f'G-B: the u0 read {row_dir.name} differs from {a.student_ref} '
                       f'(keys equal {cmp["keys_equal"]}, columns equal {cmp["columns_equal"]}, mismatched '
                       f'{cmp["mismatched_columns"]}); training not started', dict(admission=adm))
        self.log(f'G-B passed: the u0 read equals {Path(a.student_ref).name} in every scored column '
                 f'({cmp["n_a"]} rows)')
        return adm

    def x_meta(self) -> dict:
        """Checkpoint meta keys of layout X (absent for every other layout)."""
        if self.x_info is None:
            return {}
        x = self.x_info
        return dict(x_student_spec=x['student_spec'], x_student_ref=x['student_ref'],
                    x_base_sha256=x['base']['file_sha256'], x_base_backbone_sha256=x['base']['backbone_sha256'],
                    x_adapter_rank=x['adapter']['rank'],
                    x_adapter_sites=[f'{s["block"]}.{s["matrix"]}' for s in x['adapter']['sites']],
                    x_seed=int(self.args.seed), x_trainable_names_sha256=x['trainable_names_sha256'],
                    x_admission=(x.get('admission') or {}).get('passed'))

    def x_check_meta(self, meta: dict, path) -> None:
        """Refuse a checkpoint of another X student, base, adapter set, seed or trainable-name ORDER (AdamW restores
        its state by position), or one written after update 0 without a recorded G-B pass."""
        mine = self.x_meta()
        for k in mine:
            if k != 'x_admission' and meta.get(k) != mine[k]:
                raise ValueError(f'{path}: built with {k} {str(meta.get(k))[:40]}, this run builds {str(mine[k])[:40]}')
        if int(meta.get('update') or 0) > 0 and meta.get('x_admission') is not True:
            raise ValueError(f'{path}: trained past update 0 without a recorded G-B admission')
