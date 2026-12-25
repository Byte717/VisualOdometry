import os, sys, hashlib, json, collections
from PIL import Image
root = sys.argv[1]
out = {}
for s in sorted(os.listdir(root)):
    p = os.path.join(root, s)
    if not os.path.isdir(p): continue
    ws = collections.Counter()
    imgs = []
    for dp, dn, fns in os.walk(p):
        if 'image.jpg' in fns or 'image.png' in fns:
            f = os.path.join(dp, 'image.jpg' if 'image.jpg' in fns else 'image.png')
            with Image.open(f) as im:
                ws[im.size] += 1
            imgs.append(dp)
    out[s] = {'n': len(imgs), 'sizes': {'%dx%d' % k: v for k, v in ws.items()}}
    if s == 'DDAD':
        h = collections.defaultdict(list); hd = {}
        for dp in imgs:
            hh = hashlib.md5(open(os.path.join(dp, 'image.jpg'), 'rb').read()).hexdigest()
            h[hh].append(os.path.relpath(dp, p))
            dfile = [x for x in os.listdir(dp) if x.startswith('depth')]
            hd[os.path.relpath(dp, p)] = hashlib.md5(open(os.path.join(dp, dfile[0]), 'rb').read()).hexdigest() if dfile else None
        dups = {k: v for k, v in h.items() if len(v) > 1}
        out['DDAD_dup_images'] = {k: [(x, hd[x]) for x in v] for k, v in dups.items()}
print(json.dumps(out, indent=1))
