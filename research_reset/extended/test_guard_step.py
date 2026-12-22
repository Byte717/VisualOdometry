import torch

from .guard_step import edge_loss, edge_support, protect, restore_optimizer


def test_protects_actual_adam_direction_even_when_raw_gradient_is_aligned():
    p = torch.nn.Parameter(torch.zeros(2))
    adam = torch.optim.AdamW([p], lr=.01, weight_decay=0)
    for _ in range(5):
        p.grad = torch.tensor([-1., 1.])
        adam.step()
    before = p.detach().clone()
    p.grad = torch.tensor([.2, 1.])
    guard = torch.tensor([1., 0.])
    assert float(torch.dot(-p.grad, guard)) < 0
    adam.step()
    delta = p.detach() - before
    projected, control, record = protect([delta], [guard])
    assert record['ordinary_dot'] > 0
    torch.testing.assert_close(torch.dot(projected[0], guard), torch.tensor(0.))
    assert float(torch.dot(control[0], guard)) > 0
    torch.testing.assert_close(projected[0].norm(), control[0].norm())
    identical, _, record = protect([-delta], [guard])
    assert record['guard_projection'] == 0
    torch.testing.assert_close(identical[0], -delta)


def test_guard_ignores_model_gauge_and_invalid_pairs():
    ref = torch.tensor([[[1., 2., 9.], [1., 2., 3.]]])
    valid = torch.tensor([[[True, True, False], [True, True, False]]])
    edges = edge_support(ref, valid, .1)
    torch.testing.assert_close(edge_loss(ref * 3, edges), torch.tensor(0.))
    changed = ref.clone()
    changed[..., -1] *= 5
    torch.testing.assert_close(edge_loss(changed, edges), torch.tensor(0.))
    changed[..., 1] *= 2
    assert edge_loss(changed, edges) > 0


def test_replay_optimizer_does_not_advance_saved_step_counter():
    p = torch.nn.Parameter(torch.ones(2))
    adam = torch.optim.AdamW([p])
    p.grad = torch.ones_like(p)
    adam.step()
    state = adam.state_dict()
    original = next(iter(state['state'].values()))['step']
    restore_optimizer(adam, state)
    adam.step()
    assert float(original) == 1.
    assert float(adam.state[p]['step']) == 2.
