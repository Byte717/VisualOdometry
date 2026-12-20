"""Schedule / resume arithmetic (depthModelMax.v2.schedule). Standard library only: runs anywhere in milliseconds.

  python3 -m unittest depthModelMax.v2.tests.test_schedule -v

Covers the logic behind the NCCL fix (one schedule from the slowest rank)
and behind resuming a 2-GPU checkpoint on 1 GPU (global batch, data stream
position, time budget, learning-rate continuity).
"""

from __future__ import annotations

import unittest

from depthModelMax.v2 import schedule as S


def timings(t2: float, t3: float) -> dict:
    return {2: {'step_s': t2}, 3: {'step_s': t3}}


class ScheduleTests(unittest.TestCase):
    def test_per_rank_timings_used_to_give_different_schedules(self):
        """The crash: each rank planned from its own smoke-test times, so stage lengths differed by a few steps."""
        rank0 = S.plan_schedule(timings(0.7071, 1.0791), 40, 0.12, 16)
        rank1 = S.plan_schedule(timings(0.7069, 1.0790), 40, 0.12, 16)
        self.assertNotEqual(rank0['stage2_steps'], rank1['stage2_steps'])

    def test_slowest_rank_schedule_is_identical_everywhere(self):
        per_rank = [timings(0.7071, 1.0791), timings(0.7069, 1.0790)]
        slowest = {st: {'step_s': max(t[st]['step_s'] for t in per_rank)} for st in (2, 3)}
        planned = S.plan_schedule(slowest, 40, 0.12, 16)
        # what every rank holds after the broadcast is rank 0's object: one fingerprint
        self.assertEqual(S.schedule_fingerprint(planned), S.schedule_fingerprint(dict(planned)))
        usable = 40 * 3600 * S.USABLE_BUDGET
        self.assertEqual(planned['stage2_steps'], int(usable * 0.12 / 0.7071))
        self.assertEqual(planned['stage3_steps'], int(usable * 0.88 / 1.0791))
        self.assertGreaterEqual(planned['val_every'], 50)

    def test_overrides_and_string_keys(self):
        planned = S.plan_schedule({'2': {'step_s': 1.0}}, 1, 0.5, 8, stage2_steps=10, stage3_steps=0, val_every=7)
        self.assertEqual((planned['stage2_steps'], planned['stage3_steps'], planned['val_every']), (10, 0, 7))
        with self.assertRaises(S.ScheduleError):
            S.plan_schedule({}, 1, 0.5, 8)


class ResumeTests(unittest.TestCase):
    def test_two_gpu_checkpoint_on_one_gpu_keeps_global_batch(self):
        accum, note = S.resume_batch_plan(16, batch=4, accum=2, world=1)
        self.assertEqual(accum, 4)
        self.assertIn('preserved', note)
        self.assertEqual(S.resume_batch_plan(16, 4, 2, 2), (2, None))     # unchanged GPU count: nothing to do
        self.assertEqual(S.resume_batch_plan(16, 8, 1, 2)[0], 1)           # bigger per-GPU batch on 2 GPUs

    def test_impossible_global_batch_is_refused_unless_allowed(self):
        with self.assertRaises(S.ScheduleError) as ctx:
            S.resume_batch_plan(16, batch=3, accum=2, world=1)
        self.assertIn('--batch', str(ctx.exception))
        with self.assertRaises(S.ScheduleError):
            S.resume_batch_plan(16, batch=4, accum=1, world=3)
        accum, note = S.resume_batch_plan(16, batch=3, accum=2, world=1, allow_change=True)
        self.assertEqual(accum, 2)
        self.assertIn('CHANGED', note)

    def test_saved_world_of_checkpoints_that_do_not_record_it(self):
        old = {'args': {'batch': 4, 'accum': 2}, 'schedule': {'step_images': 16}}
        self.assertEqual(S.saved_world_size(old), 2)
        self.assertEqual(S.saved_world_size({**old, 'world': 1}), 1)
        self.assertEqual(S.saved_world_size({'args': {}, 'schedule': {}}), 1)

    def test_data_stream_position_two_to_one_gpu(self):
        """2 ranks x offset o consumed global items [0, 2o); one rank continues at 2o with the SAME epoch length."""
        n = 9_999                        # odd, so the 1-GPU epoch length would differ if recomputed
        size2 = S.stream_epoch_size(n, 2)
        self.assertEqual(size2, 10_000)
        self.assertNotEqual(S.stream_epoch_size(n, 1), size2)   # hence the trainer reuses the saved length
        self.assertEqual(S.convert_offset(1_234, 2, 1), 2_468)
        self.assertEqual(S.convert_offset(1_234, 2, 2), 1_234)
        self.assertEqual(S.convert_offset(2_469, 1, 2), 1_234)   # 1 -> 2: at most one item per rank repeats

        # Simulate: global stream items 0..N-1; rank r of W takes r, r+W, ...; batch 4, global batch 16.
        stream = list(range(size2))
        two = [stream[0::2], stream[1::2]]
        o = 4 * 2 * 100                  # per-rank offset after 100 optimizer steps (batch 4 x accum 2)
        nxt_two = sorted(two[0][o:o + 8] + two[1][o:o + 8])       # the next optimizer step on 2 GPUs
        o1 = S.convert_offset(o, 2, 1)
        nxt_one = sorted(stream[o1:o1 + 16])                      # the next step on 1 GPU (batch 4 x accum 4)
        self.assertEqual(nxt_two, nxt_one)                        # same images, different micro-batches

    def test_budget_keeps_saved_value_unless_overridden(self):
        sched = {'budget_hours': 40.0}
        self.assertEqual(S.budget_seconds(sched, None, 10 * 3600), (40 * 3600, None))
        seconds, note = S.budget_seconds(sched, 70, 10 * 3600)
        self.assertEqual(seconds, 70 * 3600)
        self.assertIn('70', note)
        with self.assertRaises(S.ScheduleError):
            S.budget_seconds(sched, 5, 10 * 3600)                 # not a total: less than already trained

    def test_lr_factor_is_a_function_of_the_step_only(self):
        """Resume continues the curve exactly: the factor depends on (step_in_stage, stage_steps, warmup) only."""
        f = [S.lr_factor(i, 1000, 500) for i in range(1000)]
        self.assertAlmostEqual(f[0], 1 / 201)                     # warmup capped at a fifth of the stage
        self.assertAlmostEqual(max(f), f[200], places=6)
        self.assertGreater(f[-1], 0.02)
        self.assertLess(f[-1], 0.021)
        self.assertEqual(S.lr_factor(537, 1000, 500), f[537])

    def test_projection_warns_when_one_gpu_cannot_finish_in_budget(self):
        sched = {'stage2_steps': 27_600, 'stage3_steps': 106_000, 'timings': timings(0.7, 1.1)}
        two = S.projection(sched, 2, 25_296, 0.7, 5.1 * 3600, 40 * 3600)
        one = S.projection(sched, 2, 25_296, 1.4, 5.1 * 3600, 40 * 3600)
        self.assertTrue(two['fits_budget'])
        self.assertFalse(one['fits_budget'])
        self.assertGreater(one['hours_needed_total'], 40)
        self.assertAlmostEqual(one['eta_h'], 2 * two['eta_h'], places=1)


if __name__ == '__main__':
    unittest.main()
