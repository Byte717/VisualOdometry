"""Frozen-trunk models (remote/transplant.py): the trunk moves between designs, stays put in training, and the rest learns."""
import torch

from research_reset.match import variants_moge
from research_reset.match.remote import transplant as t


def leaves(x):
    if isinstance(x, torch.Tensor):
        yield x
    elif isinstance(x, dict):
        for v in x.values():
            yield from leaves(v)
    elif isinstance(x, (tuple, list)):
        for v in x:
            yield from leaves(v)


def scalar(output):
    return sum(v.float().sum() for v in leaves(output) if v.requires_grad)


def test_a_trunk_is_found_under_both_designs_key_names_and_loads_into_the_other_design():
    ours, copy = variants_moge.Detail12Moge5Blur(), variants_moge.MoGeSBlur()
    from_ours = t.backbone_weights(ours.state_dict())
    from_copy = t.backbone_weights(copy.state_dict())
    assert set(from_ours) == set(from_copy) and all(not k.startswith(('encoder', 'model')) for k in from_ours)
    copy.load_encoder(from_ours)
    ours.load_encoder(from_copy)                                           # strict in both directions
    moved = t.backbone_weights(copy.state_dict())
    assert all(torch.equal(moved[k], from_ours[k]) for k in moved)


def test_nothing_else_is_taken_for_a_trunk():
    assert not any(k.startswith('decoder') for k in t.backbone_weights(variants_moge.Detail12Moge5Blur().state_dict()))
    try:
        t.backbone_weights({'decoder.x': torch.zeros(1)})
    except ValueError:
        return
    raise AssertionError('a state without a backbone was accepted')


def test_frozen_trunk_gets_no_gradient_stays_in_eval_and_the_rest_learns():
    for cls in (t.OursFrozen, t.CopyFrozen):
        model = cls()
        donor = variants_moge.Detail12Moge5Blur() if cls is t.CopyFrozen else variants_moge.MoGeSBlur()
        model.load_encoder(t.backbone_weights(donor.state_dict()))
        model.train()
        if hasattr(model, 'num_tokens'):
            model.num_tokens = 100                                            # keep the copy's forward light on a CPU
        encoder, rest = model.param_groups()
        assert not any(p.requires_grad for p in encoder) and sum(p.requires_grad for p in rest) > 10
        assert not model.trunk().training                                     # train() must not wake the backbone
        before = [p.detach().clone() for p in encoder]
        image = torch.rand(1, 3, 112, 154)
        scalar(model(image)).backward()
        assert all(p.grad is None for p in encoder)
        grads = [p.grad for p in rest if p.grad is not None]
        assert grads and all(torch.isfinite(g).all() for g in grads)
        torch.optim.AdamW([p for p in rest if p.grad is not None], lr=1e-2).step()
        assert all(torch.equal(a, b) for a, b in zip(before, encoder))
