"""H18 public, range-limited DSEC diagnostic. No full archives are fetched."""

import argparse
from dataclasses import asdict, dataclass
from hashlib import sha256
import json
from pathlib import Path
import zipfile

import cv2
import numpy as np
import requests
import yaml

from research_reset.data.remote_zip import Budget, RangeFile
from ..run import RUNS, save

BASE='https://download.ifi.uzh.ch/rpg/DSEC/train'
ARCHIVE='https://dsec.ifi.uzh.ch/dsec-datasets/download/'
SEQUENCES={'interlaken_00_c':'interlaken','thun_00_a':'thun','zurich_city_01_a':'zurich'}
STAGE=RUNS/'fresh_v1'
CAP=28_000_000


@dataclass(frozen=True)
class FreshFrame:
    sample_id: str
    family: str
    group: str
    domain: str
    sha256: str


class SafeRange(RangeFile):
    """Use the repository's cache, with strict Content-Range and per-attempt caps."""
    BLOCK=1<<17

    def __init__(self,url,budget,session):
        self.url,self.budget,self.s=url,budget,session
        self.pos=0
        self._cache={}
        budget.charge(url,1)
        with session.get(url,headers={'Range':'bytes=0-0','Accept-Encoding':'identity'},
                         stream=True,timeout=(12,30)) as r:
            head=r.headers.get('Content-Range','')
            if r.status_code!=206 or not head.startswith('bytes 0-0/'):
                raise ValueError(f'Byte ranges unavailable for {url} ({r.status_code})')
            self.size=int(head.split('/')[-1])

    def _fetch(self,a,b):
        self.budget.charge(self.url,b-a)
        expected=f'bytes {a}-{b-1}/{self.size}'
        with self.s.get(self.url,headers={'Range':f'bytes={a}-{b-1}','Accept-Encoding':'identity'},
                        stream=True,timeout=(12,60)) as r:
            if r.status_code!=206 or r.headers.get('Content-Range')!=expected:
                raise ValueError(f'Unexpected range response for {self.url}: {r.status_code} {r.headers.get("Content-Range")}')
            value=r.raw.read(b-a,decode_content=False)
            if len(value)!=b-a:
                raise IOError(f'Short range from {self.url}')
            return value

    def read(self, n=-1):
        # Always cache complete blocks. A short final block in a merged
        # request can otherwise stall a later read that extends into it.
        remaining = self.size - self.pos
        size = remaining if n < 0 else min(n, remaining)
        if size <= 0:
            return b''
        start, end = self.pos, self.pos + size
        first, last = start // self.BLOCK, (end - 1) // self.BLOCK
        missing = [index for index in range(first, last + 1) if index not in self._cache]
        if missing:
            begin = missing[0] * self.BLOCK
            stop = min(self.size, (missing[-1] + 1) * self.BLOCK)
            fetched = self._fetch(begin, stop)
            for offset in range(0, len(fetched), self.BLOCK):
                self._cache[(begin + offset) // self.BLOCK] = fetched[offset:offset + self.BLOCK]
        result = b''.join(self._cache[index] for index in range(first, last + 1))
        self.pos = end
        if len(self._cache) > 256:
            self._cache = {index: self._cache[index] for index in range(max(first, last - 4), last + 1)}
        offset = start % self.BLOCK
        return result[offset:offset + size]


def items(archive):
    files=[n for n in archive.namelist() if n.endswith('.png') and Path(n).stem.isdecimal()]
    return sorted(files,key=lambda n:int(Path(n).stem))


def url(seq,suffix):
    return f'{BASE}/{seq}/{seq}_{suffix}'


def small(session,address,budget,max_bytes=200000):
    budget.charge(address,max_bytes)
    with session.get(address,headers={'Accept-Encoding':'identity'},stream=True,timeout=(12,30)) as r:
        r.raise_for_status()
        size=int(r.headers.get('Content-Length',max_bytes))
        if size>max_bytes:
            raise ValueError(f'Metadata exceeds cap: {address}')
        data=r.raw.read(max_bytes+1,decode_content=False)
    if len(data)>max_bytes:
        raise ValueError(f'Metadata exceeded cap: {address}')
    return data


def decode(blob,mode):
    output=cv2.imdecode(np.frombuffer(blob,dtype=np.uint8),mode)
    if output is None:
        raise ValueError('Unable to decode staged PNG')
    return output


def repack(disp, calibration):
    rect=calibration['intrinsics']['camRect1']
    fx,fy,cx,cy=map(float,rect['camera_matrix'])
    Q=np.asarray(calibration['disparity_to_depth']['cams_12']).reshape(4,4)
    if not np.allclose(Q[2,:3],0) or not np.allclose(Q[3,:2],0) or not np.isclose(Q[2,3],fx):
        raise ValueError('Calibration is not the expected left colour disparity projection')
    if tuple(rect['resolution'])!=disp.shape[::-1] or disp.dtype!=np.uint16:
        raise ValueError('Colour calibration / disparity size mismatch')
    zden=Q[3,2]*(disp.astype(np.float64)/256.)+Q[3,3]
    valid=(disp>0)&(zden>0)
    depth=np.divide(Q[2,3],zden,out=np.zeros_like(zden),where=valid)
    depth=np.where((depth>=.3)&(depth<=120.),depth,0.).astype(np.float32)
    if np.count_nonzero(depth)<4000:
        raise ValueError('DSEC frame has insufficient supported labels')
    K=np.array([[fx,0.,cx],[0.,fy,cy],[0.,0.,1.]])
    return depth,K


def source_plan(seq, session,budget):
    rgb=zipfile.ZipFile(SafeRange(url(seq,'images_rectified_left.zip'),budget,session))
    dep=zipfile.ZipFile(SafeRange(url(seq,'disparity_image.zip'),budget,session))
    ims,depths=items(rgb),items(dep)
    time_rgb=np.loadtxt(small(session,url(seq,'image_timestamps.txt'),budget).splitlines(),dtype=np.int64)
    time_depth=np.loadtxt(small(session,url(seq,'disparity_timestamps.txt'),budget).splitlines(),dtype=np.int64)
    time_rgb=time_rgb.reshape(-1)
    time_depth=time_depth.reshape(-1)
    if len(ims)!=len(time_rgb) or len(depths)!=len(time_depth):
        raise ValueError(f'Timestamps and ZIP members differ for {seq}: {len(ims),len(depths),len(time_rgb),len(time_depth)}')
    if not np.all(np.diff(time_rgb)>0) or not np.all(np.diff(time_depth)>0):
        raise ValueError(f'Unordered timestamps for {seq}')
    loc=np.searchsorted(time_rgb,time_depth).clip(1,len(time_rgb)-1)
    left=np.abs(time_depth-time_rgb[loc-1])
    right=np.abs(time_depth-time_rgb[loc])
    best=np.where(left<=right,loc-1,loc)
    diff=(time_rgb[best]-time_depth)
    eligible=np.flatnonzero(abs(diff)<=1000)
    if len(eligible)<len(time_depth)*.85:
        raise ValueError(f'Inadequate timestamp agreement for {seq}')
    selected=[int(eligible[round((len(eligible)-1)*u)]) for u in (.25,.50,.75)]
    cal_zip=zipfile.ZipFile(SafeRange(url(seq,'calibration.zip'),budget,session))
    name=next(n for n in cal_zip.namelist() if n.endswith('cam_to_cam.yaml'))
    calibration=cal_zip.read(name)
    cal_zip.close()
    plan=[dict(id=f'dsec_{seq}_{int(time_depth[j])}',seq=seq,group=SEQUENCES[seq],
               rgb_name=ims[best[j]],depth_name=depths[j],rgb_timestamp=int(time_rgb[best[j]]),
               disparity_timestamp=int(time_depth[j]),match_delta_us=int(diff[j]),
               rgb_url=url(seq,'images_rectified_left.zip'),disparity_url=url(seq,'disparity_image.zip'),
               calibration_url=url(seq,'calibration.zip'),calibration_sha256=sha256(calibration).hexdigest())
          for j in selected]
    return plan,rgb,dep,yaml.safe_load(calibration)


def acquire(only=None):
    STAGE.mkdir(exist_ok=True)
    budget=Budget(STAGE/'transfer.json',CAP)
    if (STAGE/'manifest.json').exists():
        return
    done=[]
    with requests.Session() as s:
        for seq in SEQUENCES:
            if only and seq!=only:
                continue
            recorded=STAGE/f'{seq}_artifacts.json'
            if recorded.exists():
                done.extend(json.loads(recorded.read_text()))
                continue
            plan,rgb,dep,cal=source_plan(seq,s,budget)
            save(STAGE/f'{seq}_frozen_plan.json',plan)
            staged=[]
            for row in plan:
                left,disparity=rgb.read(row['rgb_name']),dep.read(row['depth_name'])
                im=cv2.cvtColor(decode(left,cv2.IMREAD_COLOR),cv2.COLOR_BGR2RGB)
                actual=decode(disparity,cv2.IMREAD_UNCHANGED)
                z,K=repack(actual,cal)
                if im.shape[:2]!=z.shape:
                    raise ValueError(f'RGB mismatch {row["id"]}')
                path=STAGE/f'{row["id"]}.npz'
                with path.with_suffix('.part').open('wb') as stream:
                    np.savez_compressed(stream,rgb=im,gt=z,K=K)
                path.with_suffix('.part').replace(path)
                staged.append(dict(row,rgb_member_sha256=sha256(left).hexdigest(),
                                   disparity_member_sha256=sha256(disparity).hexdigest(),
                                   replay_sha256=sha256(path.read_bytes()).hexdigest(),
                                   shape=list(z.shape),labelled=int((z>0).sum())))
                print(row['id'],im.shape,int((z>0).sum()),budget.state['bytes'],flush=True)
            rgb.close()
            dep.close()
            save(recorded,staged)
            done.extend(staged)
    files=[STAGE/f'{seq}_artifacts.json' for seq in SEQUENCES]
    if all(p.exists() for p in files):
        manifest=[row for p in files for row in json.loads(p.read_text())]
        save(STAGE/'manifest.json',dict(rows=manifest,family='DSEC',source=ARCHIVE,license='CC BY-SA 4.0',
                                       depth='axial metres via published colour rectification Q, positive .3 to 120 m',
                                       source_absence='DSEC not named in MoGe-2 Table A.1, upstream exposure unknown',
                                       bytes_charged=budget.state['bytes'],plan='three locations; timestamp quartiles',
                                       use='frozen cohort only; no tuning or model selection'))


def read_frames():
    doc=json.loads((STAGE/'manifest.json').read_text())
    rows=[FreshFrame(e['id'],doc['family'],e['group'],e['seq'],e['replay_sha256']) for e in doc['rows']]
    def load(row):
        path=STAGE/f'{row.sample_id}.npz'
        if sha256(path.read_bytes()).hexdigest()!=row.sha256:
            raise ValueError(f'DSEC artifact changed: {row.sample_id}')
        with np.load(path,allow_pickle=False) as f:
            return f['rgb'],f['gt'],f['K']
    return rows,load


def main(argc: int,*argv: str)->int:
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--sequence',choices=tuple(SEQUENCES))
    options=ap.parse_args(argv[1:])
    acquire(options.sequence)
    return 0


if __name__=='__main__':
    argv=__import__('sys').argv
    exit(main(len(argv),*argv))
