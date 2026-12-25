"""X21 amendment 1: second pose file with third column = first column + 1; checks the numbering against the picture names."""
import hashlib, os, zipfile
R = os.path.expandvars('/freespace/local/$USER/x21/')
src, dst = R + 'room_bedroom/places/bedroom.log', R + 'room_bedroom/places_amended/bedroom.log'
L = open(src).read().split('\n')
n, first = 0, []
for i in range(0, len(L) - 4, 5):
    a, b, c = L[i].split()
    assert a == b and c == '21930'
    first.append(int(a)); L[i] = f'{a} {b} {int(a) + 1}'
names = sorted(os.path.basename(x) for x in zipfile.ZipFile(R + 'bedroom/sequence/try4/sequence').namelist() if x.startswith('bedroom/depth/') and x.endswith('.png'))
disk = sorted(os.listdir(R + 'room_bedroom/walk/bedroom/depth'))
print('first column is 0..21930, each once, in order:', first == list(range(21931)))
print('picture names in order equal the first column:', names == [f'{k:06d}.png' for k in first], 'same on disk:', disk == names, len(names))
os.mkdir(R + 'room_bedroom/places_amended')
open(dst, 'x').write('\n'.join(L))
S, D = open(src).read().split('\n'), open(dst).read().split('\n')
print('other lines unchanged:', len(S) == len(D) and all(x == y for k, (x, y) in enumerate(zip(S, D)) if k % 5 or k >= 5 * len(first)))
for p in (src, dst, R + 'room_bedroom/scan/bedroom.ply', R + 'room_bedroom/align.txt'):
    print(hashlib.sha256(open(p, 'rb').read()).hexdigest(), p.split('room_bedroom/')[1])
