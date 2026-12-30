"""The sealed test photos: every run must load, by the design its own checkpoint names, before any photo is opened."""
import pytest
import torch

from research_reset.match import bench, train
from research_reset.match.remote import camera, confirm, diagnose

RUN = 'detail12_moge5_blur_all_still_rooms_s2__long'                  # the old name-reading loader could not load this


def saved(folder, run, design):
    torch.manual_seed(0)
    model = diagnose.build(design)
    (folder / run).mkdir(parents=True)
    torch.save({'model': model.state_dict(), 'config': {'model': design}}, folder / run / 'last.pt')
    return model


def test_a_run_loads_by_the_design_in_its_checkpoint(tmp_path, monkeypatch):
    monkeypatch.setattr(train, 'RUNS', tmp_path)
    model = saved(tmp_path, RUN, 'detail12_moge5_blur')
    loaded = camera.load_model(RUN, torch.device('cpu'))
    assert type(loaded) is type(model) and not loaded.training
    for name, value in model.state_dict().items():
        assert torch.equal(value, loaded.state_dict()[name]), name


def test_nothing_is_scored_if_any_run_cannot_load(tmp_path, monkeypatch):
    monkeypatch.setattr(train, 'RUNS', tmp_path)
    monkeypatch.setattr(bench, 'pick_device', lambda name=None: torch.device('cpu'))
    opened = []
    monkeypatch.setattr(confirm, 'score', lambda predict: opened.append(predict))
    saved(tmp_path, RUN, 'detail12_moge5_blur')
    with pytest.raises(FileNotFoundError):
        confirm.main(5, 'confirm', '--out', str(tmp_path / 'out'), '--runs', RUN + ',no_such_run__long')
    assert not opened
