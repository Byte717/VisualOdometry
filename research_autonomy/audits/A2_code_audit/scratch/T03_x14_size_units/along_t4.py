import json, numpy as np
X='/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy/experiments/X14_old_truth/'
T4={'NYUv2':.053,'KITTI':.046,'ETH3D':.041,'iBims-1':.129,'DDAD':.034,'DIODE':.047,'HAMMER':.149,'ZEDD':.286,'RELLIS-3D':.039,'FIORD':.076}
def cross(px,y,want):
    for k in range(len(px)):
        if y[k]>=want: return float(px[k]) if k==0 else float(np.exp(np.interp(want,[y[k-1],y[k]],np.log([px[k-1],px[k]]))))
for a in json.load(open(X+'along.json')):
    s=a['set']; print(s, 'stored', round(a['needed'],3), 'with T4', round(cross(a['metres'],a['scatter'],T4[s]),3), 'px', round(a['needed_px'],1), round(cross(a['px'],a['scatter'],T4[s]),1))
