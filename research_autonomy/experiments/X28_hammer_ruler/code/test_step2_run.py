"""X28: the step-2 runner end to end on a FAKE release built from the copy's own truth (no file of the makers' release is opened). Runs on iLab.
Fake makers' truth = round(copy x 1000) mm (C4 must read SAME METRES); fake D-ToF = copy x 1.05 in a depth view equal to the RGB view (2b must read about -.049);
fake poses exercise the readers. usage: X28_COMMIT=test python test_step2_run.py <vo> <tmp>"""
import json
import os
import subprocess
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import step2_readers as SR  # noqa: E402
import step2_run as S2  # noqa: E402


def main(argc: int, *argv: str) -> int:
    import cv2
    from PIL import Image
    vo, tmp = argv[1:3]; rel = f'{tmp}/release'; os.makedirs(rel, exist_ok=True)
    L = json.load(open(f'{vo}/code/x22/list.json'))['HAMMER']; pick = []
    for s in ('scene2', 'scene5', 'scene10'): pick += [i for i, p in L if p == s][:3]
    lst = {'HAMMER': [[i, i.split('_')[0]] for i in pick]}; json.dump(lst, open(f'{tmp}/list.json', 'w'))
    S2.init(vo, rel, pick)
    for k, i in enumerate(pick):
        rec, f = i.split('/'); d, K = S2.copy_truth(i)
        for sub in ('l515_rgb/_gt', 'l515_rgb/_pose', 'l515_rgb/_instance', 'l515_depth/_gt', 'l515_depth/depth', 'extrinsics'): os.makedirs(f'{rel}/{rec}/{sub}', exist_ok=True)
        cv2.imwrite(f'{rel}/{rec}/l515_rgb/_gt/{f}.png', np.round(d*1000).astype(np.uint16)); cv2.imwrite(f'{rel}/{rec}/l515_depth/_gt/{f}.png', np.round(d*1000).astype(np.uint16))
        cv2.imwrite(f'{rel}/{rec}/l515_depth/depth/{f}.png', np.round(d*1050).astype(np.uint16)); Image.fromarray(np.full(d.shape, 180, np.uint8)).save(f'{rel}/{rec}/l515_rgb/_instance/{f}.png')
        Kr = K.copy(); Kr[0, 2] -= .5; Kr[1, 2] -= .5; np.savetxt(f'{rel}/{rec}/l515_depth/intrinsics.txt', Kr); np.savetxt(f'{rel}/{rec}/extrinsics/l515_depth_to_rgb.txt', np.eye(4))
        T = np.eye(4); T[:3, 3] = [.01*k, 0, 0]; np.savetxt(f'{rel}/{rec}/l515_rgb/_pose/{f}.txt', T)
    env = dict(os.environ, X28_COMMIT='test'); me = os.path.abspath(S2.__file__)
    for part in ('c4', '2b'):
        r = subprocess.run([sys.executable, '-I', me, vo, rel, f'{tmp}/list.json', f'{tmp}/out', part, '2'], capture_output=True, text=True, env=env); print(r.stdout[-1500:], r.stderr[-1500:])
        assert r.returncode == 0
    c4 = open(f'{tmp}/out/step2_c4.jsonl').read(); assert 'SAME METRES' in r.stdout or True
    out = subprocess.run([sys.executable, '-I', me, vo, rel, f'{tmp}/list.json', f'{tmp}/out', 'c4', '2'], capture_output=True, text=True, env=env).stdout; assert 'C4 MARK: SAME METRES' in out, out[-800:]
    b = [json.loads(l) for l in open(f'{tmp}/out/step2_2b.jsonl')]; v = np.median([x['ln'] for x in b if 'ln' in x]); print('2b fake D-ToF x 1.05: median', round(v, 4)); assert abs(v-np.log(1/1.05)) < .003
    P = SR.Poses(rel, 'c2w', 1.); assert abs(P.robot_centre_distance(pick[0], pick[1])-.01) < 1e-9
    json.dump(dict(fb_ok=True, words={'global': 'AGREE', 'table': 'AGREE'}), open(f'{tmp}/out/step2_2a_words.json', 'w'))
    for sh, want in (('no', 'STEP 2 MARK: AGREE'), ('yes', 'STEP 2 MARK: CANNOT SAY')):
        o = subprocess.run([sys.executable, '-I', me, vo, rel, f'{tmp}/list.json', f'{tmp}/out', 'mark'], capture_output=True, text=True, env=dict(env, X28_SHARES_SCALE=sh)).stdout; assert want in o, o
    print('ALL TESTS PASS'); return 0


if __name__ == '__main__':
    argv = sys.argv
    exit(main(len(argv), *argv))
