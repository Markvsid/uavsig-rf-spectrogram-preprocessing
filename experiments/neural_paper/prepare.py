"""Prepare all nonoverlapping detector windows from the verified one-drone captures."""
import argparse,json,hashlib,os,time
from pathlib import Path
import numpy as np
from scipy.io import loadmat
from experiments.ieco.common import write_json,file_hash
from experiments.ieco.data.prepare_cache import raw_window
ROOT=Path('/mnt/pixstor/data/mvsx6x/uavsig_ieco')

def build(raw,index,out):
    if out.exists(): raise FileExistsError(out)
    out.mkdir(parents=True)
    old=json.loads(index.read_text())
    sources={}
    for r in old['records']:
        stem=r['capture_id']
        if stem not in sources:sources[stem]=r
    entries=[]
    for i,(stem,row) in enumerate(sorted(sources.items())):
        source=raw/(stem+'.mat')
        if file_hash(source)!=row['source_sha256']:raise ValueError(f'Source hash mismatch: {stem}')
        data=loadmat(source,squeeze_me=True)
        ident=np.asarray(data['id']).ravel()
        expected=int(row['transmitter_id'].split('_')[-1])-1
        if len(ident) and not np.all(ident==expected):raise ValueError(f'Identity mismatch: {stem}')
        count=len(np.asarray(data['data']).ravel())//(512*512)
        power=np.lib.format.open_memmap(out/(stem+'.npy'),mode='w+',dtype='float32',shape=(count,512,512))
        annotations=[]
        for segment in range(1,count+1):
            frame,boxes=raw_window(data,segment)
            power[segment-1]=frame.astype('float32')
            annotations.append(boxes.tolist())
        power.flush();del power,data
        write_json(out/(stem+'.json'),dict(capture_id=stem,transmitter_id=row['transmitter_id'],
            channel=row['channel'],fold=row['fold'],partition=row['partition'],count=count,boxes=annotations,
            source_sha256=row['source_sha256'],power_sha256=file_hash(out/(stem+'.npy'))))
        entries.append(dict(capture_id=stem,count=count,metadata_file=stem+'.json',power_file=stem+'.npy',
            partition=row['partition'],fold=row['fold'],transmitter_id=row['transmitter_id'],channel=row['channel']))
        write_json(out/'progress.json',dict(completed=len(entries),expected=len(sources),entries=entries))
        print(f'{i+1}/{len(sources)} {stem}: {count} full windows',flush=True)
    write_json(out/'index.json',dict(schema=1,source_index_sha256=file_hash(index),entries=entries,
        total_windows=sum(x['count'] for x in entries),test_capture_ids=sorted(x['capture_id'] for x in entries if x['partition']=='test'),
        note='Full nonoverlapping windows, including empty windows. Test tensors not loaded by training.'))
    print('Complete',sum(x['count'] for x in entries),'windows',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--raw',type=Path,default=ROOT/'raw');p.add_argument('--index',type=Path,default=ROOT/'cache/pilot_v4/index.json');p.add_argument('--out',type=Path,default=ROOT/'cache/detector_full_v1');a=p.parse_args();build(a.raw,a.index,a.out)
