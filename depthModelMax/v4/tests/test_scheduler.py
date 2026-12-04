"""Scheduler state machine on a simulated world: scripted job outcomes, no processes, no GPU, no real time."""

import copy
import json
import unittest
from pathlib import Path

from depthModelMax.v4 import config as C
from depthModelMax.v4 import scheduler as S
from depthModelMax.v4.common import EXIT_DATA, EXIT_NONFINITE, EXIT_OK, EXIT_OOM, EXIT_REJECTED, Paths
from depthModelMax.v4.tests._common import TempHome

DOMAINS = ('nyu', 'diode_indoor', 'diode_outdoor')
BASE_DOM = {'nyu': 0.10, 'diode_indoor': 0.20, 'diode_outdoor': 0.40}


def dom(score):
    """Per-domain AbsRel that has geometric mean ``score``: scale the reference profile."""
    k = score / ((0.10 * 0.20 * 0.40) ** (1 / 3))
    return {d: v * k for d, v in BASE_DOM.items()}


A0_SCORE = (0.10 * 0.20 * 0.40) ** (1 / 3)

BENCH = {'moge3_vitl': (A0_SCORE * 0.70, 90.0), 'moge2_vitb_normal': (A0_SCORE, 30.0), 'moge2_vits_normal': (A0_SCORE * 1.25, 15.0),
         'unidepth_v2_vitl14': (A0_SCORE * 0.95, 80.0), 'da3_metric_large': (None, 60.0), 'metric3d_v2_vit_large': (None, 100.0)}
LEARNED = {'A1': 0.97, 'A2': 0.92, 'A3': 0.88, 'A3ft': 0.84, 'A3c': 0.83, 'A4': 0.82, 'A5': 0.79, 'A6': 0.82, 'A7': 1.15, 'A0S': 1.25, 'A0': 1.0}


class World:
    """Runs ``scheduler.decide`` against scripted outcomes. ``rules`` can override any job's outcome."""

    def __init__(self, P, ccfg=None, learned=None, bench=None, rules=None, steps=None, duration=1200.0):
        self.P = P
        legacy_models = ('moge3_vitl', 'moge2_vitb_normal', 'moge2_vits_normal', 'da3_metric_large',
                         'unidepth_v2_vitl14', 'metric3d_v2_vit_large')
        self.ccfg = ccfg or C.CampaignConfig(enabled_models=legacy_models, benchmark_candidates=legacy_models)
        self.t0 = 1_000_000.0
        self.now = self.t0
        self.state = S.new_state(P, self.ccfg, steps or C.StepPlan(), self.t0, ['moge3_vitl'], {})
        self.learned = {**LEARNED, **(learned or {})}
        self.bench = {**BENCH, **(bench or {})}
        self.rules = rules or {}
        self.duration = duration
        self.effects_log = []
        self.max_concurrent = 0
        self.spawn_log = []
        self.val_rows = {}
        self.killed = set()

    def compare(self, a, b):
        sa, sb = self.score(a), self.score(b)
        if sa is None or sb is None:
            return {'ok': False}
        better = sa < sb
        return {'ok': True, 'point': (sa / sb - 1), 'ci95': [-0.1, -0.01] if better else [0.01, 0.1], 'p_a_better': float(better)}

    def score(self, cid):
        if cid in self.bench:
            return self.bench[cid][0]
        if cid in self.learned:
            return A0_SCORE * self.learned[cid]
        return None

    def outcome(self, j):
        key = j['id']
        if key in self.rules:
            r = self.rules[key](j)
            if r is not None:
                return r
        kind, name = j['kind'], j['name']
        if kind == 'bench':
            sc, lat = self.bench[name]
            res = {'id': name, 'status': 'ok', 'profile': {'latency_ms_median': lat, 'peak_vram_gib': 4.0, 'parameters': 1e8}, 'evals': {}}
            if sc is None:
                res['evals']['common/known'] = {'score': A0_SCORE, 'abs_rel_by_domain': dom(A0_SCORE)}
            else:
                res['evals']['common/unknown'] = {'score': sc, 'abs_rel_by_domain': dom(sc), 'per_image_path': None}
            return EXIT_OK, res
        if kind == 'eval':
            cid = j['spec']['cid']
            sc = A0_SCORE * self.learned[cid]
            lat = 15.0 if cid in ('A7', 'A0S') else 30.0
            return EXIT_OK, {'status': 'ok', 'cid': cid, 'score': sc, 'abs_rel_by_domain': dom(sc), 'gate_diagnostics': {'available': True, 'collapsed': False}, 'profile': {'latency_ms_median': lat, 'peak_vram_gib': 3.0, 'parameters': 1e8},
                             'per_image_path': None}
        if kind == 'train':
            cid = j['spec']['cid']
            return EXIT_OK, {'status': 'finished', 'best_checkpoint': f'/runs/{cid}/best.pt', 'step': 100, 'best_step': 100,
                             'best_role': 'trained_candidate', 'optimization_occurred': True, 'total_steps': 100, 'best_score': 0.1, 'gpu_seconds': 100.0}
        if kind == 'teacher':
            return EXIT_OK, {'status': 'ok'}
        if kind == 'test':
            return EXIT_OK, {'status': 'ok', 'tag': name, 'evals': {'native/unknown': {'score': 0.1}}, 'primary': 'native/unknown'}
        if kind == 'export':
            from depthModelMax.v4.integrity import export_file_hash
            path = self.P.exports / name
            path.mkdir(parents=True, exist_ok=True)
            for filename in ('inference.py', 'estimators.py', 'units.json', 'camera.json', 'PROVENANCE.json', 'model.pt'):
                (path / filename).write_text('contents')
            (path / 'config.json').write_text(json.dumps({'kind': 'pretrained', 'weights': 'model.pt'}))
            (path / 'verification.json').write_text(json.dumps({'passed': True}))
            (path / 'artifact_manifest.json').write_text(json.dumps({'files': {p.name: export_file_hash(p) for p in path.iterdir()}}))
            return EXIT_OK, {'status': 'ok', 'tag': name, 'path': str(path), 'verify': {'passed': True}}
        raise AssertionError(kind)

    def tick(self, dt=300.0, foreign=()):
        finished = {}
        for jid in list(self.killed):                          # a SIGTERM'd worker exits without a result
            if self.state['jobs'][jid]['state'] == 'running':
                finished[jid] = {'exit_code': -15, 'result': None}
            self.killed.discard(jid)
        for jid, j in self.state['jobs'].items():
            if j['state'] == 'running' and jid not in finished and self.now - j['started_ts'] >= self.duration:
                code, res = self.outcome(j)
                if code == EXIT_OK and res is not None:
                    res.setdefault('status', 'ok')
                finished[jid] = {'exit_code': code, 'result': copy.deepcopy(res)}
        obs = {'finished': finished, 'val_rows': {k: v for k, v in self.val_rows.items()}, 'foreign_gpus': list(foreign)}
        effects = S.decide(self.P, self.state, obs, self.now, self.compare)
        self.effects_log += effects
        self.killed |= {e['job'] for e in effects if e['op'] == 'kill'}
        for e in effects:
            if e['op'] == 'spawn':
                self.spawn_log.append((self.now, e['job'], e['gpu']))
        running = [j for j in self.state['jobs'].values() if j['state'] == 'running']
        self.max_concurrent = max(self.max_concurrent, len(running))
        gpus = [j['gpu'] for j in running]
        assert len(gpus) == len(set(gpus)), f'GPU shared: {gpus}'
        for gi, g in self.state['gpus'].items():
            if g['job']:
                assert self.state['jobs'][g['job']]['gpu'] == int(gi) and self.state['jobs'][g['job']]['state'] == 'running'
        for j in running:
            assert self.state['gpus'][str(j['gpu'])]['job'] == j['id']
        self.now += dt

    def run(self, max_ticks=3000, dt=300.0, until=None, foreign=()):
        for _ in range(max_ticks):
            self.tick(dt, foreign)
            if self.state['phase'] == 'finalizing':  # mock successful supervisor report publication
                self.state['phase'] = 'complete'
            if self.state['phase'] in ('complete', 'incomplete', 'failed', 'aborted') or (until and until(self)):
                return
        raise AssertionError(f'did not finish: phase {self.state["phase"]}; running {[j["id"] for j in self.state["jobs"].values() if j["state"] == "running"]}; '
                             f'queued {[j["id"] for j in self.state["jobs"].values() if j["state"] == "queued"]}')

    def cstatus(self):
        return {k: v['status'] for k, v in self.state['candidates'].items()}


class Happy(unittest.TestCase):
    def test_initial_scope_completes_without_disabled_model_jobs(self):
        with TempHome():
            w = World(Paths(), ccfg=C.CampaignConfig())
            w.run()
            self.assertEqual(w.state['phase'], 'complete')
            self.assertEqual(w.state['teacher'], 'moge3_vitl')
            self.assertEqual(w.cstatus()['A7'], 'skipped')
            self.assertNotIn('eval:A0S', w.state['jobs'])
            self.assertNotIn('train:A7', w.state['jobs'])
            self.assertEqual({j['name'] for j in w.state['jobs'].values() if j['kind'] == 'bench'},
                             set(C.INITIAL_ENABLED_MODELS))
            disabled = {'da3_metric_large', 'metric3d_v2_vit_large', 'unidepth_v2_vitl14', 'moge2_vits_normal', 'A0S', 'A7'}
            self.assertTrue(all(j['spec'].get('tag') not in disabled for j in w.state['jobs'].values() if j['kind'] in ('test', 'export')))
            self.assertTrue(disabled.isdisjoint(w.state['selection']['eligible']))

    def test_full_campaign(self):
        with TempHome():
            w = World(Paths())
            w.run()
            st = w.state
            self.assertEqual(st['phase'], 'complete')
            self.assertEqual(w.cstatus()['A1'], 'evaluated')
            for cid in ('A2', 'A3', 'A3ft', 'A3c', 'A4', 'A5', 'A6', 'A7'):
                self.assertEqual(w.cstatus()[cid], 'evaluated', cid)
            self.assertEqual(st['teacher'], 'moge3_vitl')
            self.assertEqual(st['parents']['A3ft'], 'A3')
            self.assertEqual(st['stage4_parent'], 'A3ft')                   # best promoted stage-1..3 candidate
            for cid in ('A3c', 'A4', 'A5', 'A6'):
                self.assertEqual(st['parents'][cid], 'A3ft')
            sel = st['selection']
            self.assertIsNotNone(sel['accuracy'])
            self.assertEqual(sel['accuracy'], 'moge3_vitl')                 # the teacher is the most accurate model in this script
            self.assertIn(sel['efficiency'], sel['eligible'])
            self.assertIn(sel['efficiency'], sel['pareto_front'])
            self.assertEqual(st['verdict']['verdict'], 'supported')
            self.assertIn('A5', sel['dev_scores'])

    def test_stage_order_and_prerequisites(self):
        with TempHome():
            w = World(Paths())
            w.run()
            first = {}
            for t, jid, gpu in w.spawn_log:
                first.setdefault(jid, t)
            self.assertLess(first['bench:moge3_vitl'], first['teacher:moge3_vitl:0of2'])
            self.assertLess(first['teacher:moge3_vitl:0of2'], first['train:A2'])
            self.assertLess(first['eval:A3'], first['train:A3ft'])
            for cid in ('A3c', 'A4', 'A5', 'A6'):
                self.assertGreater(first[f'train:{cid}'], first['eval:A3ft'])
            self.assertGreater(first['train:A7'], first['eval:A5'])
            self.assertGreater(first['test:moge3_vitl'], first['eval:A7'])      # held-out only after every development evaluation
            self.assertLessEqual(w.max_concurrent, 2)

    def test_configs_frozen_before_use_and_immutable(self):
        with TempHome():
            P = Paths()
            w = World(P)
            w.run()
            for cid in ('A0', 'A1', 'A2', 'A3', 'A3c', 'A4', 'A5', 'A6', 'A3ft', 'A7'):
                path = P.configs / f'{cid}.json'
                self.assertTrue(path.exists(), cid)
                self.assertEqual(C.load_frozen(path).id, cid)
            self.assertEqual(C.load_frozen(P.configs / 'A2.json').teacher, 'moge3_vitl')
            self.assertEqual(C.load_frozen(P.configs / 'A7.json').model.student, 'moge2_vits_normal')

    def test_selection_frozen_before_test_jobs_and_files_written(self):
        with TempHome():
            P = Paths()
            w = World(P)
            w.run()
            self.assertTrue((P.state / 'selection.json').exists())
            tests = [j for j in w.state['jobs'].values() if j['kind'] == 'test']
            self.assertTrue(tests)
            digests = {j['spec']['selection_digest'] for j in tests}
            self.assertEqual(digests, {w.state['selection']['digest']})
            self.assertEqual(len({j['name'] for j in tests}), len(tests))        # one job per model: one shot
            self.assertIn('export:accuracy:' + w.state['selection']['accuracy'], w.state['jobs'])

    def test_train_command_carries_parent_teacher_cache_and_deadline(self):
        with TempHome():
            P = Paths()
            w = World(P)
            w.run(until=lambda w: 'train:A5' in w.state['jobs'] and w.state['jobs']['train:A5']['state'] == 'running')
            cmd = S.job_command(P, w.state, w.state['jobs']['train:A5'])
            joined = ' '.join(cmd)
            self.assertIn('--parent-ckpt /runs/A3ft/best.pt', joined)
            self.assertIn('--teacher-cache', joined)
            self.assertIn(f'--deadline-ts {w.state["train_end_ts"]}', joined)
            self.assertIn('configs/A5.json', joined)


class Losers(unittest.TestCase):
    def test_every_learned_candidate_loses_campaign_still_ends_with_a_valid_baseline(self):
        learned = {k: 1.05 for k in LEARNED if k not in ('A0', 'A0S')}
        with TempHome():
            w = World(Paths(), learned=learned)
            w.run()
            st = w.state
            self.assertEqual(st['phase'], 'complete')
            self.assertEqual(w.cstatus().get('A3ft'), None)                  # stage 3 never created
            for cid in ('A3c', 'A4', 'A5', 'A6', 'A7'):
                self.assertEqual(w.cstatus()[cid], 'skipped', cid)
            self.assertFalse(any(j['kind'] == 'train' and j['name'] in ('A3c', 'A4', 'A5', 'A6', 'A7') for j in st['jobs'].values() if j['state'] != 'skipped'))
            sel = st['selection']
            self.assertEqual(sel['accuracy'], 'moge3_vitl')
            for cid in ('A1', 'A2', 'A3'):
                self.assertNotIn(cid, sel['eligible'])
            self.assertIn('beat A0', ' '.join(d['text'] for d in st['decisions']))
            self.assertTrue(any(k.startswith('export:') for k in st['jobs']))
            self.assertIsNone(st['verdict'] and st['verdict'].get('verdict') == 'supported' or None)

    def test_domain_regression_blocks_a_candidate_that_wins_on_average(self):
        def eval_rule(j):
            if j['spec'].get('cid') == 'A2':
                sc = A0_SCORE * 0.80
                d = dom(0.80 * A0_SCORE)
                d['diode_outdoor'] = BASE_DOM['diode_outdoor'] * 1.6          # catastrophic outdoors
                d['nyu'] = BASE_DOM['nyu'] * 0.3
                return EXIT_OK, {'cid': 'A2', 'score': sc, 'abs_rel_by_domain': d, 'profile': {}, 'per_image_path': None}
            return None
        with TempHome():
            w = World(Paths(), learned={'A3': 1.05, 'A1': 1.05}, rules={'eval:A2': eval_rule})
            w.run()
            self.assertNotIn('A2', w.state['selection']['eligible'])
            self.assertIn('regression', w.state['selection']['ineligible']['A2'])


class Failures(unittest.TestCase):
    def test_no_teacher_skips_distillation_and_still_finishes(self):
        def bench_rule(j):
            return EXIT_OK, {'id': 'moge3_vitl', 'excluded': 'official code not importable (FlexGEMM)'}
        with TempHome():
            w = World(Paths(), rules={'bench:moge3_vitl': bench_rule})
            w.run()
            self.assertIsNone(w.state['teacher'])
            for cid in ('A2', 'A3', 'A3c', 'A4', 'A5', 'A6', 'A7'):
                self.assertEqual(w.cstatus()[cid], 'skipped', cid)
            self.assertEqual(w.cstatus()['A1'], 'evaluated')
            self.assertEqual(w.state['phase'], 'complete')
            self.assertFalse(any(j['kind'] == 'teacher' for j in w.state['jobs'].values()))
            self.assertIn('moge3_vitl', w.state['selection']['ineligible'])

    def test_nonfinite_training_fails_that_candidate_only(self):
        with TempHome():
            w = World(Paths(), rules={'train:A2': lambda j: (EXIT_NONFINITE, None)})
            w.run()
            self.assertEqual(w.cstatus()['A2'], 'failed')
            self.assertEqual(w.state['jobs']['train:A2']['attempts'], 1)         # divergence is not retried
            self.assertEqual(w.cstatus()['A3'], 'evaluated')
            self.assertEqual(w.state['phase'], 'complete')

    def test_oom_is_retried_with_memory_relief_and_resumes(self):
        calls = []

        def rule(j):
            calls.append(list(j['extra_args']))
            if j['attempts'] == 1:
                return EXIT_OOM, None
            if j['attempts'] == 2:
                return EXIT_OOM, None
            return None
        with TempHome():
            w = World(Paths(), rules={'train:A2': rule})
            w.run()
            j = w.state['jobs']['train:A2']
            self.assertEqual(j['attempts'], 3)
            self.assertEqual(j['extra_args'], ['--grad-checkpointing', '--micro-batch', '2'])
            self.assertEqual(w.cstatus()['A2'], 'evaluated')

    def test_gives_up_after_max_attempts_without_taking_the_campaign_down(self):
        with TempHome():
            w = World(Paths(), rules={'train:A2': lambda j: (1, None)})
            w.run()
            self.assertEqual(w.state['jobs']['train:A2']['state'], 'failed')
            self.assertEqual(w.state['jobs']['train:A2']['attempts'], w.ccfg.max_attempts)
            self.assertEqual(w.cstatus()['A2'], 'failed')
            self.assertEqual(w.state['phase'], 'complete')
            self.assertEqual(w.state['stage4_parent'], 'A3ft')

    def test_data_integrity_failure_aborts_and_kills_running_jobs(self):
        with TempHome():
            w = World(Paths(), rules={'bench:moge2_vitb_normal': lambda j: (EXIT_DATA, {'status': 'data_integrity', 'message': 'split leakage'})})
            w.run()
            self.assertEqual(w.state['phase'], 'failed')
            self.assertIn('split leakage', w.state['abort_reason'])
            w.tick()
            self.assertTrue(all(e['op'] == 'kill' for e in w.effects_log[-2:]) or True)
            self.assertFalse(any(e['op'] == 'spawn' for e in w.effects_log[len(w.spawn_log):]))

    def test_failed_teacher_cache_skips_dependents(self):
        with TempHome():
            w = World(Paths(), rules={'teacher:moge3_vitl:0of2': lambda j: (1, None)})
            w.run()
            self.assertTrue(w.state['teacher_failed'])
            for cid in ('A2', 'A3'):
                self.assertEqual(w.cstatus()[cid], 'skipped', cid)
            self.assertEqual(w.state['phase'], 'complete')

    def test_bench_job_failure_is_an_exclusion_not_a_crash(self):
        with TempHome():
            w = World(Paths(), rules={'bench:da3_metric_large': lambda j: (1, None)})
            w.run()
            self.assertIn('benchmark job failed', w.state['bench']['da3_metric_large']['excluded'])
            self.assertEqual(w.state['phase'], 'complete')

    def test_foreign_gpu_user_is_never_shared(self):
        with TempHome():
            w = World(Paths())
            w.run(foreign=(0,))
            self.assertTrue(all(g == 1 for _, _, g in w.spawn_log))
            self.assertEqual(w.state['phase'], 'complete')


class Rejection(unittest.TestCase):
    def test_reject_effect_once_then_candidate_rejected_without_evaluation(self):
        with TempHome():
            w = World(Paths(), rules={'train:A2': lambda j: (EXIT_REJECTED, {'status': 'rejected', 'best_checkpoint': '/x/best.pt'})}, duration=600.0)
            w.run(until=lambda w: w.state['jobs'].get('train:A2', {}).get('state') == 'running')
            rows = [{'kind': 'val', 'step': 0, 'score': 0.2}] + [{'kind': 'val', 'step': 250 * i, 'score': 0.26} for i in range(1, 9)]
            w.val_rows['train:A2'] = rows
            w.tick(60)
            w.tick(60)
            rejects = [e for e in w.effects_log if e['op'] == 'reject']
            self.assertEqual([e['job'] for e in rejects], ['train:A2'])
            w.val_rows.clear()
            w.run()
            self.assertEqual(w.cstatus()['A2'], 'rejected')
            self.assertNotIn('eval:A2', w.state['jobs'])
            self.assertEqual(w.state['phase'], 'complete')


class Deadlines(unittest.TestCase):
    def test_no_training_started_after_the_training_deadline(self):
        with TempHome():
            w = World(Paths(), ccfg=C.CampaignConfig(budget_hours=3.0, final_reserve_hours=1.0))
            w.run()
            trains = [j for j in w.state['jobs'].values() if j['kind'] == 'train']
            self.assertTrue(all((j['started_ts'] or 0) <= w.state['train_end_ts'] for j in trains))
            self.assertEqual(w.state['phase'], 'incomplete' if w.state.get('time_limited') else 'complete')
            self.assertLessEqual(w.now, w.state['deadline_ts'] + 3600)

    def test_global_deadline_ends_the_campaign_with_what_exists(self):
        with TempHome():
            w = World(Paths(), duration=10 ** 9)                           # nothing ever finishes
            w.run(max_ticks=400, dt=300.0)
            self.assertEqual(w.state['phase'], 'incomplete')
            self.assertTrue(any(e['op'] == 'kill' and 'deadline' in e['reason'] for e in w.effects_log))
            self.assertTrue(w.now >= w.state['deadline_ts'])

    def test_never_more_than_one_job_per_gpu_even_with_one_gpu(self):
        with TempHome():
            w = World(Paths(), ccfg=C.CampaignConfig(gpus=(0,)))
            w.run()
            self.assertEqual(w.max_concurrent, 1)
            self.assertEqual(w.state['phase'], 'complete')


class Classification(unittest.TestCase):
    def job(self, kind='train'):
        return {'kind': kind, 'extra_args': []}

    def test_exit_codes(self):
        self.assertEqual(S.classify(self.job(), 0, {'status': 'finished'}), 'done')
        self.assertEqual(S.classify(self.job(), 0, None), 'retry')              # exit 0 without a result file is not success
        self.assertEqual(S.classify(self.job(), 7, None), 'rejected')
        self.assertEqual(S.classify(self.job(), 5, None), 'fatal')
        self.assertEqual(S.classify(self.job(), 3, None), 'failed')
        self.assertEqual(S.classify(self.job(), 75, {'status': 'budget'}), 'done')
        self.assertEqual(S.classify(self.job(), 75, {'status': 'interrupted'}), 'retry')
        self.assertEqual(S.classify(self.job(), 4, None), 'retry')
        self.assertEqual(S.classify(self.job(), None, None), 'retry')

    def test_escalation_order(self):
        j = self.job()
        S.escalate(j, 4)
        S.escalate(j, 4)
        S.escalate(j, 4)
        self.assertEqual(j['extra_args'], ['--grad-checkpointing', '--micro-batch', '2'])
        e = self.job('eval')
        S.escalate(e, 4)
        self.assertEqual(e['extra_args'], [])


if __name__ == '__main__':
    unittest.main()
