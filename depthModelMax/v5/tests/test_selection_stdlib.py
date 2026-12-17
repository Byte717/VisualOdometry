import unittest

from depthModelMax.v5.selection import Candidate, SelectionError, check_disjoint, dedupe, final_report, rank, select


def cand(name, sha, dev, conf, final=None, parent=None):
    return Candidate(name, sha, parent, dev, conf, final)


class SelectionTests(unittest.TestCase):
    def setUp(self):
        self.base = cand('A', 'sha0', 0.100, 0.100, 0.100)
        self.gate = lambda c, b: c <= b * 0.99

    def test_ranking_ignores_confirmation_and_final(self):
        a = [cand('x', '1', 0.09, 0.50, 9.0), cand('y', '2', 0.08, 0.95, 9.0), self.base]
        b = [cand('x', '1', 0.09, 0.01, 0.0), cand('y', '2', 0.08, 5.00, 0.0), self.base]
        self.assertEqual([c.name for c in rank(a)], [c.name for c in rank(b)])
        self.assertEqual([c.name for c in rank(a)], ['y', 'x', 'A'])

    def test_confirmation_is_a_single_gate_without_fall_through(self):
        cs = [cand('best_dev', '1', 0.080, 0.120), cand('best_conf', '2', 0.090, 0.050), self.base]
        record = select(cs, self.base, self.gate)
        self.assertEqual(record['selected'], 'A')
        self.assertEqual(record['top_candidate'], 'best_dev')
        cs[0].confirmation = 0.095
        self.assertEqual(select(cs, self.base, self.gate)['selected'], 'best_dev')

    def test_no_candidate_beats_baseline(self):
        cs = [cand('x', '1', 0.12, 0.01), self.base]
        self.assertEqual(select(cs, self.base, self.gate)['selected'], 'A')

    def test_duplicates_count_once(self):
        cs = [cand('p', 'same', 0.08, 0.09), cand('q', 'same', 0.08, 0.09),
              cand('w1', 's1', 0.07, 0.09, parent='p'), cand('w2', 's2', 0.07, 0.09, parent='p')]
        unique, dropped = dedupe(cs)
        self.assertEqual({c.name for c in unique}, {'p', 'w1'})
        self.assertEqual(set(dropped), {'q', 'w2'})

    def test_missing_development_score_is_not_imputed(self):
        self.assertEqual([c.name for c in rank([cand('x', '1', None, 0.0), self.base])], ['A'])

    def test_final_only_for_selected_and_baseline(self):
        cs = [cand('x', '1', 0.08, 0.09, 0.2), cand('z', '3', 0.085, 0.09, 0.3), self.base]
        record = select(cs, self.base, self.gate)
        self.assertEqual(final_report(record, cs, self.base), {'x': 0.2, 'A': 0.1})
        with self.assertRaises(SelectionError):
            final_report({}, cs, self.base)

    def test_scene_and_clone_disjointness(self):
        self.assertTrue(check_disjoint({'train': {'a'}, 'development': {'b'}, 'final': {'c'}}))
        with self.assertRaises(SelectionError):
            check_disjoint({'development': {'a', 'b'}, 'confirmation': {'b'}})
        with self.assertRaises(SelectionError):
            check_disjoint({'train': {'vkitti_scene01'}, 'final': {'kitti_0009'}}, {'vkitti_scene01': {'kitti_0009'}})


if __name__ == '__main__':
    unittest.main()
