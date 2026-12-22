import numpy as np

from .edge_transport import concentrate, relocate, transfer


def test_conservative_shift_preserves_student_jump_mass_and_scale():
    student = np.tile(np.r_[np.ones(7), np.full(5, 4.)].astype(np.float32), (10, 1))
    teacher = np.tile(np.r_[np.ones(5), np.full(7, 2.)].astype(np.float32), (10, 1))
    result, evidence = transfer(teacher, student)
    relocated = result['relocate']
    ref, source = np.log(teacher), np.log(student)
    phase = np.diff(np.log(relocated), axis=1)
    assert evidence['moved_pairs'] == 10
    assert np.all(phase.argmax(axis=1) == 4)
    assert np.all(np.diff(np.log(result['amplitude']), axis=1).argmax(axis=1) == 6)
    np.testing.assert_allclose(np.log(relocated).mean(), source.mean(), atol=1e-6)
    assert np.mean(abs(np.diff(ref, axis=1) - phase)) < np.mean(abs(np.diff(ref, axis=1) - np.diff(source, axis=1)))


def test_reciprocity_ties_opposite_sign_and_holes_block_moves():
    valid = np.ones((4, 7), dtype=bool)
    valid[1, 3] = False
    a = np.zeros((4, 7), dtype=np.float32)
    b = np.zeros((4, 7), dtype=np.float32)
    a[:, 2] = 1.
    b[:, 4] = 1.
    b[2, 0] = 1.
    b[3, 4] = -1.
    relocated, amplitude, count, _ = relocate(a, b, valid)
    assert count == 1
    np.testing.assert_array_equal(relocated[0], [0, 0, -1, 0, 1, 0, 0])
    np.testing.assert_array_equal(relocated[1:], 0.)
    np.testing.assert_array_equal(amplitude, 0.)


def test_wrong_teacher_can_move_a_correct_student_edge():
    perfect = np.tile(np.r_[np.ones(6), np.full(6, 3.)].astype(np.float32), (10, 1))
    wrong = np.roll(perfect, 2, axis=1)
    result, _ = transfer(wrong, perfect)
    assert float(np.abs(result['relocate'] / perfect - 1.).mean()) > .01
    np.testing.assert_array_equal(result['amplitude'], perfect)


def test_sharpening_conserves_diffuse_signed_mass_with_matched_placement_control():
    source = np.array([[0., .03, .04, .08, 0., 0.], [0., .03, .04, .08, 0., 0.]], dtype=np.float32)
    teacher = np.zeros_like(source)
    teacher[:, 2] = .3
    support = np.ones_like(source, dtype=bool)
    support[1, 4] = False
    physical, self_located, count, different = concentrate(source, teacher, support)
    assert (count, different) == (1, 1)
    np.testing.assert_allclose(physical[0] + source[0], [0, 0, .15, 0, 0, 0], atol=1e-7)
    np.testing.assert_allclose(self_located[0] + source[0], [0, 0, 0, .15, 0, 0], atol=1e-7)
    np.testing.assert_array_equal(physical[1], 0.)
