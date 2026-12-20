"""S5-01: AV2 calibration, metric ego poses and 3D cuboid annotations for the train+dev logs ALREADY in the cohort (confirm/final logs are never touched).
Per log: calibration/intrinsics.feather, calibration/egovehicle_SE3_sensor.feather, city_SE3_egovehicle.feather, annotations.feather (anonymous S3, CC BY-NC-SA 4.0)."""
import json
import re
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import s5net
from s5net import C, S5

FILES = ['calibration/intrinsics.feather', 'calibration/egovehicle_SE3_sensor.feather', 'city_SE3_egovehicle.feather', 'annotations.feather']


def main(argc, *argv):
    recs = [json.loads(l) for l in (C.CAMPAIGN / 'manifests' / 'av2_samples.jsonl').read_text().splitlines()]
    logs = {}
    for r in recs:
        if r['bucket'] not in ('train', 'dev'):
            continue
        m = re.search(r'/sensor/(\w+)/([0-9a-f-]+)/', r['url'])
        logs[m.group(2)] = (m.group(1), r['bucket'])
    assert not any(b == 'confirm' for _, b in logs.values())
    out = S5 / 'data' / 'av2_meta'
    batch = []
    for i, (log, (split, bucket)) in enumerate(sorted(logs.items())):
        d = out / log
        d.mkdir(parents=True, exist_ok=True)
        for f in FILES:
            p = d / Path(f).name
            if p.exists():
                continue
            b = s5net.get_bytes(f'https://s3.amazonaws.com/argoverse/datasets/av2/sensor/{split}/{log}/{f}', f'AV2 {split}/{log[:8]}/{f}', 'S5 cross-view geometry (poses, calibration, moving-object cuboids)', 'CC BY-NC-SA 4.0', expected=3_000_000, batch=batch)
            p.write_bytes(b)
        if (i + 1) % 10 == 0:
            print(i + 1, len(logs), s5net.session_bytes(), flush=True)
    s5net.flush_batch(batch, f'AV2 metadata for {len(logs)} train/dev logs (calibration, poses, annotations)', 'S5 cross-view geometry', 'CC BY-NC-SA 4.0')
    (S5 / 'manifests' / 'av2_logs.json').write_text(json.dumps({l: {'split': s, 'bucket': b} for l, (s, b) in sorted(logs.items())}, indent=1))
    print('done', len(logs), 'logs; session bytes', s5net.session_bytes())
    return 0


if __name__ == '__main__':
    exit(main(len(sys.argv), *sys.argv))
