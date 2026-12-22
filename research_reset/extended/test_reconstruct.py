import numpy as np

from .reconstruct import reconstructions


def test_projection_preserves_metric_gauge_and_shared_teacher_ratios():
    teacher = np.array([[1., 2., 4., 4., 0.], [1., 1., 1., 1., 0.]])
    student = np.array([[2., 2., 8., 8., 3.], [2., 2., 2., 2., 3.]])
    methods, counts = reconstructions(teacher, student)
    protected = methods['protected']
    assert counts['protected_edges'] == 5
    np.testing.assert_allclose(protected[0, 1:3] / protected[0, :2], [2., 2.])
    np.testing.assert_allclose(protected[0, 1:4] / protected[1, 1:4], [2., 4., 4.])
    support = teacher > 0
    for v in methods.values():
        np.testing.assert_allclose(v[:, -1], student[:, -1])
        np.testing.assert_allclose(np.mean(np.log(v[support] / student[support])), 0., atol=2e-8)


def test_zero_support_and_constant_transform_are_identity_on_student():
    teacher = np.array([[1., 2., 1., 0.]])
    for base, target in ((teacher, teacher*3), (np.zeros_like(teacher), teacher)):
        methods, _ = reconstructions(base, target)
        for value in methods.values():
            np.testing.assert_allclose(value, target)
