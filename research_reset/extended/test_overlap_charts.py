import torch

from .overlap_charts import OverlapChartNet, overlap_project
from .plane_charts import ChartNet


def test_overlap_preserves_identity_and_constants_at_padding():
    surfaces = torch.rand((2, 2, 12, 16))
    torch.testing.assert_close(overlap_project(surfaces, torch.eye(16)), surfaces)
    constants = surfaces.mean(dim=(-2, -1), keepdim=True).expand_as(surfaces)
    torch.testing.assert_close(overlap_project(constants, ChartNet('constant').chart), constants)


def test_overlap_preserves_positive_affine_fields_away_from_padding():
    y, x = torch.meshgrid(torch.arange(12), torch.arange(16), indexing='ij')
    fields = torch.stack((.6 + .01*x - .02*y, .4 + .02*x + .01*y))[None]
    projected = overlap_project(fields, ChartNet('plane').chart)
    torch.testing.assert_close(projected[:, :, 2:-2, 2:-2], fields[:, :, 2:-2, 2:-2])
    assert (OverlapChartNet('overlap_plane')(torch.rand(1, 3, 12, 16)) > 0).all()
