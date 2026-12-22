"""Bounded independent room replay from non-Kinect-v1 SUN RGB-D sources."""

from dataclasses import asdict
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path, PurePosixPath
import struct
import zipfile
import zlib

import cv2
import numpy as np
import requests

from research_reset.data.remote_zip import Budget
from ..run import RUNS, save
from .fresh import FreshFrame, SafeRange, decode

OUT=RUNS/'fresh_sunrgbd_v1'
URL='https://rgbd.cs.princeton.edu/data/SUNRGBD.zip'
SENSORS=('kv2','realsense','xtion')
PER_SENSOR=6
CAP=32_000_000
CENTRAL=struct.Struct('<4s6H3I5H2I')
LOCAL=struct.Struct('<4s5H3I2H')


def sampled_directory(stream):
    # The publisher ZIP's directory alone is larger than the transfer cap.
    # Scan predetermined windows of complete records and sample recognized
    # capture folders before inspecting images or measured depth.
    end=zipfile._EndRecData(stream)
    if end is None:
        raise ValueError('SUN RGB-D archive has no ZIP directory')
    size,offset=end[zipfile._ECD_SIZE],end[zipfile._ECD_OFFSET]
    prefix=end[zipfile._ECD_LOCATION]-size-offset
    if end[zipfile._ECD_SIGNATURE]==zipfile.stringEndArchive64:
        prefix-=zipfile.sizeEndCentDir64+zipfile.sizeEndCentDir64Locator
    start=offset+prefix
    span=3*SafeRange.BLOCK
    if not 0<start<stream.size or size<span or start+size>stream.size:
        raise ValueError('Unexpected publisher ZIP directory bounds')
    candidates={}
    for f in np.linspace(0.,1.,29):
        stream.seek(start+round(float(f)*(size-span)))
        window=stream.read(span)
        cursor=0
        while True:
            pos=window.find(b'PK\x01\x02',cursor)
            if pos<0 or len(window)-pos<CENTRAL.size:
                break
            _,_,_,flags,method,_,_,crc,compressed,plain,n,x,c,disk,_,_,where=CENTRAL.unpack_from(window,pos)
            name_start=pos+CENTRAL.size
            stop=name_start+n+x+c
            cursor=stop if stop<=len(window) and 0<n<1500 else pos+4
            if stop>len(window) or disk or flags&1 or n>=1500 or method not in (0,8):
                continue
            name=window[name_start:name_start+n].decode('utf-8','replace')
            if not name.startswith('SUNRGBD/') or '\ufffd' in name or name.endswith('/'):
                continue
            if where==0xFFFFFFFF:
                extra=window[name_start+n:name_start+n+x]
                extra_cursor=0
                while extra_cursor+4<=len(extra):
                    tag,length=struct.unpack_from('<HH',extra,extra_cursor)
                    if tag==1:
                        at=extra_cursor+4+8*(plain==0xFFFFFFFF)+8*(compressed==0xFFFFFFFF)
                        if at+8<=len(extra):
                            where=struct.unpack_from('<Q',extra,at)[0]
                        break
                    extra_cursor+=4+length
            where+=prefix
            if 0<=where<start and plain!=0xFFFFFFFF and compressed!=0xFFFFFFFF:
                candidates[name]=(where,compressed,plain,method,crc)
    return candidates


def member(stream, record, name, limit):
    where,length,size,method,crc=record
    if not 0<length<=limit or not 0<size<=limit:
        raise ValueError(f'Unexpected SUN RGB-D member size: {name}')
    stream.seek(where)
    header=LOCAL.unpack(stream.read(LOCAL.size))
    if header[0]!=b'PK\x03\x04' or header[3]!=method:
        raise ValueError(f'Invalid SUN RGB-D local record: {name}')
    n,x=header[-2:]
    if stream.read(n).decode('utf-8','replace')!=name:
        raise ValueError(f'SUN RGB-D local filename changed: {name}')
    stream.seek(x,1)
    compressed=stream.read(length)
    if method==8:
        decompressor=zlib.decompressobj(-15)
        output=decompressor.decompress(compressed,limit+1)
        if not decompressor.eof:
            raise ValueError(f'Invalid DEFLATE record for {name}')
    else:
        output=compressed
    if len(output)!=size or zlib.crc32(output)!=crc:
        raise ValueError(f'Corrupted SUN RGB-D member: {name}')
    return output


def eligible(names):
    # Use one original view per independent directory/recording. Skip the
    # entire Kinect-v1 branch and all NYU, B3DO and SUN3D provenance paths.
    descriptors={}
    for filename in names:
        p=PurePosixPath(filename)
        parts=p.parts
        if len(parts)<4 or parts[0]!='SUNRGBD' or parts[1] not in SENSORS:
            continue
        if any(word in filename.lower() for word in ('nyudata','b3do','sun3d','/kv1/')):
            continue
        if p.name=='intrinsics.txt':
            folder=str(p.parent)
            descriptors.setdefault(folder,dict(k=None,depth=[],rgb=[],sensor=parts[1]))['k']=filename
        elif parts[-2] in ('image','depth'):
            kind='rgb' if parts[-2]=='image' else 'depth'
            if p.suffix.lower() not in (('.jpg','.jpeg','.png') if kind=='rgb' else ('.png',)):
                continue
            folder=str(p.parent.parent)
            descriptors.setdefault(folder,dict(k=None,depth=[],rgb=[],sensor=parts[1]))[kind].append(filename)
    return descriptors


def plan(entries):
    eligible_folders=eligible(entries)
    chosen=[]
    for sensor in SENSORS:
        matches=[]
        for folder,entry in eligible_folders.items():
            if entry['sensor']!=sensor or not entry['k'] or len(entry['rgb'])!=1 or len(entry['depth'])!=1:
                continue
            parts=PurePosixPath(folder).parts
            # SUN RGB-D stores independently chosen captures by sequence path.
            # Preserve photographer/site prefixes in each group where possible.
            scene=parts[-1]
            group=folder
            matches.append(dict(sensor=sensor,group=group,folder=folder,k=entry['k'],rgb=entry['rgb'][0],
                                depth=entry['depth'][0],name=scene))
        selected=sorted(matches,key=lambda r:sha256(('H41-v1:'+r['folder']).encode()).digest())[:PER_SENSOR]
        if len(selected)!=PER_SENSOR:
            raise ValueError(f'Insufficient raw matched folders in SUN RGB-D sensor {sensor}: {len(matches)}')
        chosen.extend(selected)
    return chosen


def calibrated(raw,k_blob):
    if raw.dtype!=np.uint16:
        raise ValueError('Expected original SUN RGB-D uint16 encoding')
    mm=(raw>>3)|(raw<<13)
    z=mm.astype(np.float32)*.001
    depth=np.where((z>=.25)&(z<=8.),z,0.).astype(np.float32)
    if np.count_nonzero(depth)<5000:
        raise ValueError('Insufficient credible measured depth')
    K=np.loadtxt(BytesIO(k_blob)).reshape(3,3)
    if not np.isfinite(K).all() or min(K[0,0],K[1,1])<=0 or not np.allclose(K[2],(0.,0.,1.)):
        raise ValueError('Invalid native intrinsics')
    K[:2,2]-=1.
    return depth,K


def acquire():
    OUT.mkdir(exist_ok=True)
    if (OUT/'manifest.json').exists():
        return
    budget=Budget(OUT/'transfer.json',CAP)
    with requests.Session() as session, SafeRange(URL,budget,session) as archive:
        entries=sampled_directory(archive)
        plans=plan(entries)
        frozen=OUT/'frozen_plan.json'
        if frozen.is_file() and json.loads(frozen.read_text())!=plans:
            raise ValueError('Changed SUN RGB-D plan')
        if not frozen.is_file():
            save(frozen,plans)
        records=[]
        for row in plans:
            sensor=row['sensor']
            key=f'sun_{sensor}_'+sha256(row['folder'].encode()).hexdigest()[:12]
            path=OUT/f'{key}.npz'
            card=OUT/f'{key}.json'
            if card.exists() and path.exists():
                records.append(json.loads(card.read_text()))
                continue
            rb=member(archive,entries[row['rgb']],row['rgb'],3_000_000)
            db=member(archive,entries[row['depth']],row['depth'],2_000_000)
            kb=member(archive,entries[row['k']],row['k'],8000)
            rgb=cv2.cvtColor(decode(rb,cv2.IMREAD_COLOR),cv2.COLOR_BGR2RGB)
            z,K=calibrated(decode(db,cv2.IMREAD_UNCHANGED),kb)
            if rgb.shape[:2]!=z.shape or not (0<K[0,2]<z.shape[1] and 0<K[1,2]<z.shape[0]):
                raise ValueError(f'Unregistered or unsupported SUN RGB-D crop {key}')
            with path.with_suffix('.part').open('wb') as stream:
                np.savez_compressed(stream,rgb=rgb,gt=z,K=K)
            path.with_suffix('.part').replace(path)
            frame=FreshFrame(key,'SUN RGB-D',row['group'],sensor,sha256(path.read_bytes()).hexdigest())
            meta=dict(asdict(frame),inputs=row,rgb_sha=sha256(rb).hexdigest(),depth_sha=sha256(db).hexdigest(),
                      k_sha=sha256(kb).hexdigest(),labelled=int(np.count_nonzero(z)))
            save(card,meta)
            records.append(meta)
            print(f'SUN {key} labels={meta["labelled"]} charged={budget.state["bytes"]}',flush=True)
    save(OUT/'manifest.json',dict(rows=records,archive=URL,charged=budget.state['bytes'],
                                  units='Raw depth PNG rotated by 3 bits, converted from mm to axial metres.',
                                  exposure='Non-Kinect-v1, NYU/B3DO/SUN3D paths excluded. Upstream exposure unknown.'))


def read_sun():
    doc=json.loads((OUT/'manifest.json').read_text())
    rows=[FreshFrame(**{k:r[k] for k in FreshFrame.__dataclass_fields__}) for r in doc['rows']]
    if len(rows)!=PER_SENSOR*len(SENSORS) or len({r.group for r in rows})!=len(rows):
        raise ValueError('Incomplete reserved SUN RGB-D plan')

    def load(row):
        path=OUT/f'{row.sample_id}.npz'
        if sha256(path.read_bytes()).hexdigest()!=row.sha256:
            raise ValueError('SUN RGB-D replay changed')
        with np.load(path,allow_pickle=False) as file:
            return file['rgb'],file['gt'],file['K']

    return rows,load


def main(argc: int,*argv: str)->int:
    if argc!=1:
        raise ValueError('The reserved SUN RGB-D plan has no runtime selection')
    acquire()
    return 0


if __name__ == '__main__':
    argv=__import__('sys').argv
    exit(main(len(argv),*argv))
