"""L07 check: the real MoGe loader's target field vs code/x16/cutouts.py view() and code/x22/run.py inside().
cv2 is missing on this Mac; it is stubbed with a nearest-neighbour remap (only the geometry is checked)."""
import sys, types, os
import numpy as np
VO = '/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry'
sys.path[:0] = [f'{VO}/research_reset/third_party/moge_pinned', f'{VO}/research_reset/third_party/utils3d_moge_pinned', f'{VO}/research_autonomy/code/x16']
cv2 = types.ModuleType('cv2'); cv2.INTER_NEAREST = 0; cv2.INTER_LINEAR = 1; cv2.IMREAD_GRAYSCALE = 0; cv2.IMREAD_UNCHANGED = -1
def remap(img, mx, my, interp):
    H, W = img.shape[:2]; x = np.clip(np.round(mx).astype(int), 0, W-1); y = np.clip(np.round(my).astype(int), 0, H-1); out = img[y, x]
    bad = (mx < -0.5) | (mx > W-0.5) | (my < -0.5) | (my > H-0.5); out = out.copy(); out[bad] = 0; return out
cv2.remap = remap; cv2.resize = lambda *a, **k: None; sys.modules['cv2'] = cv2
p = types.ModuleType('pipeline'); p.Sequential = p.Parallel = lambda *a, **k: None; p.Buffer = lambda *a, **k: None; sys.modules['pipeline'] = p
from moge.test.dataloader import EvalDataLoaderPipeline
import cutouts
L = object.__new__(EvalDataLoaderPipeline); L.drop_max_depth = 1000.; L.depth_unit = None; L.max_segments = 100; L.min_seg_area = 1000; L.has_sharp_boundary = False
sys.path.insert(0, f'{VO}/research_autonomy/code/x22')
# inside() needs torch only through run.py imports; copy it to avoid VO env var
def inside(K, hw, aspect):
    H, W = hw; k = K.copy(); k[0] /= W; k[1] /= H; _, w, h, _ = cutouts.view(k, aspect); Ki = np.linalg.inv(k); d = Ki @ [.5, .5, 1]; d /= np.linalg.norm(d); v = np.cross(d, [0, 0, 1])
    S = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]]); R = np.eye(3)+S+S @ S/(1+d[2]); y, x = np.mgrid[:H, :W]; q = np.stack([(x+.5)/W, (y+.5)/H, np.ones((H, W))], -1) @ (R @ Ki).T
    return (np.abs(q[..., 0]/q[..., 2]) <= w/2) & (np.abs(q[..., 1]/q[..., 2]) <= h/2)
# cameras from experiments/X16_benchmark_cutouts/cutouts.out.txt: (W, H, fx, fy, axis right of and below centre px), target size
CAMS = dict(NYUv2=((624, 464, 518.9, 519.5, 5.6, 13.7), (640, 480)), KITTI=((1242, 375, 721.5, 721.5, -10.9, -14.1), (750, 375)), ETH3D=((2048, 1366, 1127.6, 1127.8, 4.9, -1.1), (2048, 1365)),
            DDAD=((1936, 973, 1057.1, 1056.0, -2.8, 102.7), (1400, 700)), HAMMER=((1856, 832, 1322.8, 1318.2, 24.4, 17.6), (1664, 832)), iBims=((640, 480, 559.6, 558.1, 42.4, 2.5), (640, 480)))
for name, ((W, H, fx, fy, ox, oy), (tw, th)) in CAMS.items():
    K = np.array([[fx/W, 0, (W/2+ox)/W], [0, fy/H, (H/2+oy)/H], [0, 0, 1]], np.float32)
    rng = np.random.default_rng(0); img = rng.integers(0, 255, (H, W, 3), dtype=np.uint8); dep = np.full((H, W), 5., np.float32)
    # mark each whole-photo pixel with its own index in the depth so we can see which pixels the loader keeps
    q = L._process_instance(dict(filename='x', width=tw, height=th, image=img, depth=dep, depth_mask=np.ones((H, W), bool), depth_mask_inf=np.zeros((H, W), bool), intrinsics=K))
    k = q['intrinsics'].numpy(); th_, tv_ = 1/k[0, 0], 1/k[1, 1]; share_loader = th_*tv_/((1/K[0, 0])*(1/K[1, 1]))
    off, w, h, share = cutouts.view(K.astype(np.float64), tw/th)
    Kp = K.astype(np.float64).copy(); Kp[0] *= W; Kp[1] *= H; part = inside(Kp, (H, W), tw/th)
    print(f'{name}: loader field {th_:.5f} x {tv_:.5f}, view() {w:.5f} x {h:.5f}; share loader {share_loader:.4f}, view() {share:.4f}; offset {off:.2f} deg; inside() pixel share {part.mean():.4f}')
