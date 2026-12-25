import sys
import numpy as np
sys.path.insert(0, '/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy/code/x16')
sys.path.insert(0, '/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy/audits/A2_code_audit/scratch/C10_x16_x17')
from cutouts import view
from share_check import rot
for (W, H) in ((1936, 790), (1936, 973), (1936, 1216)):
    for ang in (4, 5.5, 6.84, 8.75):
        for axis in ('y', 'xy'):
            f = 1057.; t = np.tan(np.radians(ang))*f; ox, oy = (0, t) if axis == 'y' else (t/np.sqrt(2), t/np.sqrt(2))
            K = np.array([[f/W, 0, (W/2+ox)/W], [0, f/H, (H/2+oy)/H], [0, 0, 1]]); deg, w, h, kept = view(K, 2.)
            R = rot(K); c = np.array([[-w/2, -h/2, 1], [w/2, -h/2, 1], [w/2, h/2, 1], [-w/2, h/2, 1]]) @ np.linalg.inv(R).T @ K.T; c = c[:, :2]/c[:, 2:]
            pix = .5*abs(np.dot(c[:, 0], np.roll(c[:, 1], 1))-np.dot(c[:, 1], np.roll(c[:, 0], 1)))
            print(f'{W}x{H} turn {deg:5.2f} ({axis:2s}) kept(code) {kept:.3f} pixel share {pix:.3f} diff {100*(pix-kept):+.1f} pts')
