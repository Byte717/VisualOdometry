import numpy as np

from .projective import PointView, centered_crop, coordinates, metric_only_response, solve_linked


def test_linked_focal_recovers_common_camera_and_independent_zorigins():
    focal=.81
    views=[]
    for shift,crop in zip([-.3,.4,.15],[(1.,1.),(.8,.81),(.61,.60)]):
        mask=np.ones((42,55),dtype=bool)
        view=PointView(np.zeros((42,55,3)),mask,crop,1.3)
        uv=coordinates(view)
        depth=2.2+0.4*uv[...,0]+uv[...,1]**2
        view.xyz[:,:,:2]=uv*depth[...,None]/focal
        view.xyz[:,:,2]=depth-shift
        views.append(view)
    result,t,err=solve_linked(views)
    assert abs(result-focal)<1e-8
    np.testing.assert_allclose(t,[-.3,.4,.15],atol=1e-8)
    assert err<1e-9


def test_projective_crop_centers_and_metric_response():
    rgb=np.zeros((37,64,3),dtype=np.uint8)
    result,ratio=centered_crop(rgb,.66)
    assert (37-result.shape[0])%2==0
    assert (64-result.shape[1])%2==0
    assert ratio==(result.shape[1]/64,result.shape[0]/37)
    z=np.arange(1,17,dtype=float).reshape(4,4)
    mask=np.ones_like(z,dtype=bool)
    assert abs(metric_only_response(z,2*z,mask)-np.log(2))<1e-10
