import sys
import numpy as np
sys.path.insert(0, '/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy/code/x16')
sys.path.insert(0, '/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy/audits/A2_code_audit/scratch/C10_x16_x17')
from cutouts import view, SIZE
from share_check import rot, CAM
area = lambda c: .5*abs(np.dot(c[:, 0], np.roll(c[:, 1], 1))-np.dot(c[:, 1], np.roll(c[:, 0], 1)))
for s, (W, H, fx, fy, ox, oy) in CAM.items():
    K = np.array([[fx/W, 0, (W/2+ox)/W], [0, fy/H, (H/2+oy)/H], [0, 0, 1]]); deg, w, h, kept = view(K, SIZE[s][0]/SIZE[s][1]); R = rot(K)
    q = np.c_[[[0, 0], [0, 1], [1, 1], [1, 0]], np.ones(4)] @ np.linalg.inv(K).T @ R.T; q = q[:, :2]/q[:, 2:]
    print(f'{s:8s} code {kept:.4f}  target/turned-photo-area (both new plane) {w*h/area(q):.4f}')
