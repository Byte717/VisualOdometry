"""Small prospective close-range replay from BOP HOPE RealSense."""

from hashlib import sha256
import json
import zipfile

import numpy as np
import requests

from research_reset.data.remote_zip import Budget
from ..run import RUNS, save
from .fresh import FreshFrame, SafeRange
from .homebrewed import frame_plan, stage

OUT=RUNS/'fresh_hope_v1'
URL='https://huggingface.co/datasets/bop-benchmark/hope/resolve/main/hope_test_realsense.zip'
SENSOR='realsense'
CAP=25_000_000
COUNT=6


def acquire():
    OUT.mkdir(exist_ok=True)
    if (OUT/'manifest.json').exists():
        return
    budget=Budget(OUT/'transfer.json',CAP)
    with requests.Session() as session, zipfile.ZipFile(SafeRange(URL,budget,session)) as archive:
        source={SENSOR:archive}
        plans=frame_plan(source,COUNT,(.50,),'hope')
        path=OUT/'frozen_plan_six_groups.json'
        if path.is_file() and json.loads(path.read_text())!=plans:
            raise ValueError('HOPE publisher members changed')
        if not path.is_file():
            save(path,plans)
        names={row[key] for row in plans for key in ('rgb','depth','camera')}
        upper=sum((2+archive.getinfo(name).compress_size//SafeRange.BLOCK)*SafeRange.BLOCK for name in names)
        if upper>CAP-budget.state['bytes']:
            raise ValueError(f'HOPE frame subset projection exceeds remaining bytes: {upper}')
        rows=stage(source,plans,budget,directory=OUT,family='HOPE')
    save(OUT/'manifest.json',dict(rows=rows,url=URL,charged_bytes=budget.state['bytes'],
                                  licence='CC BY-SA 4.0',units='BOP depth_scale converted to axial metres',
                                  exposure='Project holdout. Pretrained model exposure unverified.',
                                  groups='One anchor per distinct BOP scene ID; physical environment recurrence unknown.'))


def read_hope():
    doc=json.loads((OUT/'manifest.json').read_text())
    rows=[FreshFrame(**{k:r[k] for k in FreshFrame.__dataclass_fields__}) for r in doc['rows']]
    if len(rows)!=COUNT or len({r.group for r in rows})!=COUNT:
        raise ValueError('Incomplete frozen HOPE scenes')

    def load(row):
        file=OUT/f'{row.sample_id}.npz'
        if sha256(file.read_bytes()).hexdigest()!=row.sha256:
            raise ValueError(f'HOPE replay changed: {row.sample_id}')
        with np.load(file,allow_pickle=False) as stored:
            return stored['rgb'],stored['gt'],stored['K']
    return rows,load


def main(argc:int,*argv:str)->int:
    if argc!=1:
        raise ValueError('HOPE uses the frozen default group selection')
    acquire()
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv),*argv))
