"""Contact sheet of the ARKit development photos with the largest size error (mean of three seeds)."""
import cv2
import numpy as np
import common as C
d = np.load(C.HERE / 'clean.npz')
src = d['source'] == 'arkit_dev'
s = np.mean([np.median(d[m + '_q'], 1) - np.median(d[m + '_q'], 1)[src].mean() for m in ('s0', 's1', 's2')], 0)
raw = np.mean([C.absrel(d[m + '_q'].astype(float)) for m in ('s0', 's1', 's2')], 0)
ids = d['id'][src][np.argsort(-raw[src])[:20]]
photos = {p[0]: p for p in C.dev('arkit_dev')}
look = {i: j for j, i in enumerate(d['id'])}
cells = []
for i in ids:
    _, g, im, depth, K = photos[i]
    im = (cv2.resize(im, (256, 192), interpolation=cv2.INTER_AREA) * 255).astype(np.uint8)[..., ::-1].copy()
    dd = cv2.resize(depth, (256, 192), interpolation=cv2.INTER_NEAREST)
    med = np.median(depth[(depth >= .1) & (depth <= 20)])
    col = cv2.applyColorMap(np.clip(np.log(np.maximum(dd, .05) / med) * 100 + 128, 0, 255).astype(np.uint8), cv2.COLORMAP_TURBO)
    col[dd <= 0] = 0
    cell = np.concatenate((im, col), 1)
    cv2.putText(cell, '%.2fm s%+.2f raw %.2f' % (med, s[look[i]], raw[look[i]]), (4, 16), cv2.FONT_HERSHEY_SIMPLEX, .5, (0, 255, 255), 1)
    cells.append(cell)
rows = [np.concatenate(cells[k:k + 4], 1) for k in range(0, 20, 4)]
cv2.imwrite(str(C.HERE / 'worst.jpg'), np.concatenate(rows, 0), [cv2.IMWRITE_JPEG_QUALITY, 80])
print([(i, round(float(raw[look[i]]), 2), round(float(s[look[i]]), 2)) for i in ids])
