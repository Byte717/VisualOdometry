"""Read preselected TUM RGB-D frames from indexed, bounded ROS bag chunks."""

import argparse
import bz2
from dataclasses import asdict
from hashlib import sha256
import io
import json
from pathlib import Path
import struct

import numpy as np
import requests

from research_reset.data.remote_zip import Budget
from ..run import RUNS, save
from .fresh import FreshFrame, SafeRange

STAGE=RUNS/'fresh_tum_v1'
BASE='https://webshare.cvg.cit.tum.de/g/rgbd/dataset'
SEQUENCES={'freiburg1_room':'freiburg1','freiburg2_desk':'freiburg2',
           'freiburg3_long_office_household':'freiburg3'}
CAP=32_000_000
OFFICIAL_FOCAL={'freiburg1':(517.3,516.5,318.6,255.3),
                'freiburg2':(520.9,521.0,325.1,249.7),
                'freiburg3':(535.4,539.2,320.1,247.6)}


def uint(payload):
    return struct.unpack('<I',payload)[0]


def long(payload):
    return struct.unpack('<Q',payload)[0]


def timestamp(payload):
    sec,nsec=struct.unpack('<II',payload)
    return sec*1_000_000_000+nsec


def read_exact(stream,n,cap):
    if not 0<=n<=cap:
        raise ValueError(f'Exceeded ROS bag record limit: {n}')
    value=stream.read(n)
    if len(value)!=n:
        raise EOFError('Incomplete ROS bag record')
    return value


def mapping(value):
    result={}
    stream=io.BytesIO(value)
    while stream.tell()<len(value):
        size=uint(read_exact(stream,4,4))
        raw=read_exact(stream,size,2_000_000)
        k,sep,v=raw.partition(b'=')
        if not sep:
            raise ValueError('Invalid bag field')
        result[k]=v
    return result


def header(stream):
    size=stream.read(4)
    if not size:
        return None
    data=mapping(read_exact(stream,uint(size),2_000_000))
    length=uint(read_exact(stream,4,4))
    return data,length


def bag_index(stream):
    if read_exact(stream,13,13)!=b'#ROSBAG V2.0\n':
        raise ValueError('Expected ROS bag v2')
    meta,length=header(stream)
    if meta[b'op']!=b'\x03':
        raise ValueError('Invalid ROS bag file header')
    pos=long(meta[b'index_pos'])
    nconnect,nchunk=uint(meta[b'conn_count']),uint(meta[b'chunk_count'])
    if not 0<pos<stream.size or not 0<nconnect<350 or not 2<nchunk<20_000:
        raise ValueError('ROS recording has no usable bounded index')
    stream.seek(pos)
    conn={}
    chunks=[]
    for _ in range(nconnect+nchunk):
        record,size=header(stream)
        b=read_exact(stream,size,2_000_000)
        if record[b'op']==b'\x07':
            descriptor=mapping(b)
            conn[uint(record[b'conn'])]=(record[b'topic'].decode(),descriptor[b'type'].decode())
        elif record[b'op']==b'\x06':
            chunks.append((timestamp(record[b'start_time']),timestamp(record[b'end_time']),long(record[b'chunk_pos'])))
        else:
            raise ValueError(f'Unexpected indexed op {record[b"op"]!r}')
    return conn,sorted(chunks)


def ros_header(b):
    if len(b)<16:
        raise ValueError('Truncated ROS std_msgs/Header')
    t=timestamp(b[4:12])
    end=16+uint(b[12:16])
    if end>len(b):
        raise ValueError('Truncated ROS frame_id')
    return t,end


def image(b):
    t,at=ros_header(b)
    h,w,length=struct.unpack_from('<III',b,at)
    at+=12
    enc=b[at:at+length].decode()
    at+=length
    big=b[at]
    step,count=struct.unpack_from('<II',b,at+1)
    at+=9
    if not 0<h<=1200 or not 0<w<=1920 or len(b)-at!=count or count!=step*h:
        raise ValueError('Image geometry failed record checks')
    if enc in ('rgb8','bgr8') and step>=w*3:
        im=np.frombuffer(b[at:],np.uint8).reshape(h,step)[:,:w*3].reshape(h,w,3)
        return t,im if enc=='rgb8' else im[:,:,::-1].copy()
    if enc=='32FC1' and step%4==0 and step>=4*w:
        depth=np.frombuffer(b[at:],dtype='>f4' if big else '<f4').reshape(h,step//4)[:,:w]
        return t,np.asarray(depth,dtype=np.float32)
    raise ValueError(f'Metric format unverified: {enc}')


def camera_info(b):
    _,at=ros_header(b)
    h,w,size=struct.unpack_from('<III',b,at)
    at+=12+size
    count=uint(b[at:at+4])
    at+=4
    if count>16 or at+8*(count+9)>len(b):
        raise ValueError('CameraInfo dimensions are invalid')
    d=np.frombuffer(b[at:at+8*count],dtype='<f8').copy()
    at+=8*count
    K=np.frombuffer(b[at:at+72],dtype='<f8').reshape(3,3).copy()
    if min(K[0,0],K[1,1])<=0 or h!=480 or w!=640:
        raise ValueError('Unexpected camera metadata')
    return K,d


def chunk(stream,position,index):
    stream.seek(position)
    details,length=header(stream)
    if details[b'op']!=b'\x05':
        raise ValueError('Index did not point at a data chunk')
    size=uint(details[b'size'])
    if size>12_000_000:
        raise ValueError('ROS chunk uncompressed length cap exceeded')
    payload=read_exact(stream,length,5_200_000)
    if details[b'compression']==b'bz2':
        payload=bz2.BZ2Decompressor().decompress(payload,max_length=size+1)
    elif details[b'compression']!=b'none':
        raise ValueError(f'Unrecognized compression {details[b"compression"]}')
    if len(payload)!=size:
        raise ValueError('ROS decompressed chunk has inconsistent size')
    inter=io.BytesIO(payload)
    rgb,dep,cam=[],[],[]
    while True:
        data=header(inter)
        if data is None:
            break
        r,n=data
        b=read_exact(inter,n,4_000_000)
        if r[b'op']!=b'\x02':
            continue
        c=uint(r[b'conn'])
        topic,kind=index[c]
        if kind=='sensor_msgs/Image' and topic in ('/camera/rgb/image_color','/camera/rgb/image_rect_color',
                                                   '/camera/depth/image','/camera/depth_registered/image'):
            (rgb if '/rgb/' in topic else dep).append(image(b))
        if kind=='sensor_msgs/CameraInfo' and topic=='/camera/rgb/camera_info':
            cam.append(camera_info(b))
    return rgb,dep,cam


def choose(remaining,target,index,archive,group):
    pairs=[]
    all_rgb,all_depth,all_camera=[],[],[]
    for k in remaining:
        rgb,depth,camera=chunk(archive,index[k][2],target)
        all_rgb.extend(rgb)
        all_depth.extend(depth)
        all_camera.extend(camera)
        if not all_rgb or not all_depth:
            continue
        for tr,a in all_rgb:
            delta,td,b=min(((abs(tr-td),td,b) for td,b in all_depth),key=lambda e:(e[0],e[1]))
            if delta<=22_000_000:
                pairs.append((delta,tr,td,a,b))
        if pairs:
            pair=min(pairs,key=lambda p:(p[0],p[1]))
            if all_camera:
                return pair,all_camera[0],'camera_info'
            fx,fy,cx,cy=OFFICIAL_FOCAL[group]
            K=np.array([[fx,0.,cx],[0.,fy,cy],[0.,0.,1.]])
            return pair,(K,None),'publisher_sensor_calibration'
    raise ValueError(f'No timestamp-matched RGB and floating depth: rgb={len(all_rgb)} depth={len(all_depth)} topics={target}')


def stage(only=None):
    STAGE.mkdir(exist_ok=True)
    if (STAGE/'manifest.json').is_file():
        return
    budget=Budget(STAGE/'transfer.json',CAP)
    all_records=[]
    with requests.Session() as s:
        for seq,group in SEQUENCES.items():
            if only and only!=seq:
                continue
            old=STAGE/f'{seq}_records.json'
            if old.is_file():
                all_records+=json.loads(old.read_text())
                continue
            url=f'{BASE}/{group}/rgbd_dataset_{seq}.bag'
            archive=SafeRange(url,budget,s)
            conn,idx=bag_index(archive)
            targets=[round(u*(len(idx)-1)) for u in (.24,.51,.76)]
            save(STAGE/f'{seq}_frozen_plan.json',dict(sequence=seq,url=url,chunks=targets,bytes_charged_before=budget.state['bytes']))
            partial=STAGE/f'{seq}_in_progress.json'
            rows=json.loads(partial.read_text()) if partial.is_file() else []
            completed={r['chunk_index'] for r in rows}
            for j in targets:
                if j in completed:
                    continue
                # Keep the preregistered anchor. RGB and depth can alternate
                # across multiple writer chunks when either stream drops a frame.
                neighbours = [j+k for k in (0,1,-1,2,-2) if 0<=j+k<len(idx)]
                pair,(K,d),cal_source=choose(neighbours,conn,idx,archive,group)
                delta,tr,td,rgb,z=pair
                valid=np.isfinite(z)&(z>=.25)&(z<=10.)
                if rgb.shape[:2]!=z.shape or valid.sum()<12000:
                    raise ValueError(f'Invalid metric depth for timestamp {tr} in {seq}')
                key=f'tum_{seq}_{tr}'
                dst=STAGE/f'{key}.npz'
                with dst.with_suffix('.part').open('wb') as stream:
                    np.savez_compressed(stream,rgb=rgb,gt=np.where(valid,z,0.).astype(np.float32),K=K)
                dst.with_suffix('.part').replace(dst)
                meta=asdict(FreshFrame(key,'TUM_RGBD',seq,group,sha256(dst.read_bytes()).hexdigest()))
                rows.append(dict(meta,chunk_index=j,delta_ns=delta,depth_time=td,rgb_time=tr,labelled=int(valid.sum()),
                                 camera_distortion=None if d is None else d.tolist(),calibration_source=cal_source,
                                 bag=url,depth_units='32FC1 axial metres'))
                save(partial,rows)
                print(key,valid.sum(),delta,budget.state['bytes'],flush=True)
            archive.close()
            save(old,rows)
            all_records+=rows
    finished=[STAGE/f'{seq}_records.json' for seq in SEQUENCES]
    if not all(path.is_file() for path in finished):
        return
    all_records=[r for path in finished for r in json.loads(path.read_text())]
    save(STAGE/'manifest.json',dict(rows=all_records,origin='TUM RGB-D indexed ROS bag chunk reads',
                                  licence='CC BY 4.0',policy='camera stream metadata, nearest ≤22ms',
                                  exposure='TUM RGB-D is not named in MoGe-2 Table A.1. Upstream exposure unverified.',
                                  bytes_charged=budget.state['bytes'],use='reserved confirmation, never fit'))


def read_tum():
    manifest=json.loads((STAGE/'manifest.json').read_text())
    names=[FreshFrame(**{k:r[k] for k in FreshFrame.__dataclass_fields__}) for r in manifest['rows']]
    def load(row):
        path=STAGE/f'{row.sample_id}.npz'
        if sha256(path.read_bytes()).hexdigest()!=row.sha256:
            raise ValueError('TUM archive integrity mismatch')
        with np.load(path,allow_pickle=False) as f:
            return f['rgb'],f['gt'],f['K']
    return names,load


def main(argc: int,*argv: str)->int:
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sequence',choices=tuple(SEQUENCES))
    config=parser.parse_args(argv[1:])
    stage(config.sequence)
    return 0


if __name__=='__main__':
    argv=__import__('sys').argv
    exit(main(len(argv),*argv))
