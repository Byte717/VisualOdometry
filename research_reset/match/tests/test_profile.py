"""remote/profile.py on a tiny stand-in model: counts, active parameters, latency and the contamination flag."""
import torch
from torch import nn

from research_reset.match.remote import profile


class Tiny(nn.Module):
    """predict and loss like the real designs; `spare` is never used, so it must not count as active."""
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(3, 4, 3, padding=1)
        self.head = nn.Conv2d(4, 1, 1)
        self.spare = nn.Linear(300, 300)
        self.frozen = nn.Linear(200, 200)
        for p in self.frozen.parameters():
            p.requires_grad = False

    def predict(self, x, K=None):
        return {'depth': torch.exp(self.head(self.conv(x)))[:, 0]}

    def loss(self, batch, step):
        out = self.predict(batch['image'])['depth']
        return ((out - batch['depth']).abs() * batch['valid']).mean(), {}


def numel(*modules):
    return sum(p.numel() for m in modules for p in m.parameters())


def test_counts_separate_all_trainable_and_active():
    m = Tiny()
    got = profile.counts(m)
    assert abs(got['params_M'] - numel(m) / 1e6) < 5e-4                             # the values are rounded to 1e-3 M
    assert abs(got['trainable_M'] - (numel(m) - numel(m.frozen)) / 1e6) < 5e-4
    assert abs(got['active_M'] - numel(m.conv, m.head) / 1e6) < 5e-4          # not the spare layer, not the frozen one
    assert got['active_M'] < got['trainable_M'] < got['params_M']


def test_flops_are_positive_and_training_costs_more_than_inference():
    got = profile.flops(Tiny())
    assert got['gflop_inference'] > 0 and got['gflop_train'] > 0
    assert got['gflop_train'] >= got['gflop_inference'] * 0.9                    # per photo, forward and backward


def test_timing_on_the_cpu_leaves_the_gpu_fields_empty():
    got = profile.timing(Tiny(), torch.device('cpu'), iters=3, warmup=1)
    assert got['latency_ms'] > 0 and got['latency_p10_ms'] <= got['latency_ms'] <= got['latency_p90_ms']
    assert got['vram_inference_mb'] is None and got['vram_train_mb'] is None and got['contaminated'] is None


def test_profile_does_not_change_the_model_it_is_given():
    torch.manual_seed(0)
    m = Tiny()
    before = {k: v.clone() for k, v in m.state_dict().items()}
    profile.profile('tiny', lambda name: m, torch.device('cpu'), iters=2)
    assert all(torch.equal(before[k], v) for k, v in m.state_dict().items())
