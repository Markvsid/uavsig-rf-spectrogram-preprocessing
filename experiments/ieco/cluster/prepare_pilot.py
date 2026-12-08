"""Build balanced, label-verified caches from the 96 single-drone files."""
import argparse
import copy
import json
from pathlib import Path
import numpy as np
from scipy.io import loadmat
from ..common import file_hash,write_json
from ..data.dataset import validate_records
from ..data.prepare_cache import raw_window
from ..features.descriptors import core_slices
from .download import ROOT,LIMIT,usage,md5


def boxes_for_segment(data,segment):
    offset=(segment-1)*512*512
    centers=offset+(np.arange(512)+.5)*512
    frequencies=(np.arange(512)-256)*50e6/512
    ends=data['end_'] if 'end_' in data else data['end']
    boxes=[]
    for start,end,fc,bw in zip(np.atleast_1d(data['start']),np.atleast_1d(ends),
                              np.atleast_1d(data['fc']),np.atleast_1d(data['bw'])):
        tt=np.flatnonzero((centers>=start-1)&(centers<=end))
        ff=np.flatnonzero((frequencies>=fc-bw/2)&(frequencies<=fc+bw/2))
        if len(tt) and len(ff): boxes.append([tt[0],ff[0],tt[-1]+1,ff[-1]+1])
    return np.array(boxes,dtype=int).reshape(-1,4)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest',type=Path,required=True)
    p.add_argument('--windows',type=int,default=20)
    args=p.parse_args()
    if args.windows<2 or args.windows>190: raise ValueError('Choose 2..190 windows per capture')
    out=ROOT/'cache'/'pilot_v4'
    out.mkdir(parents=True,exist_ok=True)
    if (out/'index.json').exists(): raise ValueError('Cache already finalized; refusing to overwrite it')
    manifest=json.loads(args.manifest.read_text())
    if len(manifest['files'])!=96: raise ValueError('Expected complete single-drone subset')
    records=[];audit=[]
    for row in manifest['files']:
        source=ROOT/'raw'/row['filename']
        if source.stat().st_size!=row['size'] or md5(source)!=row['md5']:
            raise ValueError('Raw file does not match publisher checksum')
        receipt=out/(source.stem+'.json')
        if receipt.exists():
            previous=json.loads(receipt.read_text())
            if previous['windows']!=args.windows: raise ValueError('Partial cache uses a different window quota')
            for r in previous['records']:
                if file_hash(out/r['file'])!=r['sha256']: raise ValueError('Partial cache checksum mismatch')
            records.extend(previous['records']);audit.append(previous['audit']);continue
        data=loadmat(source,squeeze_me=True)
        expected=int(row['transmitter_id'].split('_')[-1])-1
        if set(np.atleast_1d(data['id']).astype(int).tolist())!={expected}:
            raise ValueError('MAT transmitter labels disagree with documented filename identity: '+row['filename'])
        valid=[]
        for segment in range(1,np.asarray(data['data']).size//(512*512)+1):
            if core_slices(boxes_for_segment(data,segment),(512,512)): valid.append(segment)
        if len(valid)<args.windows:
            raise ValueError(f'{source.name}: only {len(valid)} eligible windows; need {args.windows}')
        selected=[valid[i] for i in np.rint(np.linspace(0,len(valid)-1,args.windows)).astype(int)]
        sha=file_hash(source);capture_records=[]
        for segment in selected:
            if usage(ROOT)+4_000_000>LIMIT: raise RuntimeError('Personal experiment storage cap reached')
            power,boxes=raw_window(data,segment)
            name=f'{source.stem}_segment_{segment:03d}.npz'
            target=out/name
            if target.exists():
                with np.load(target,allow_pickle=False) as previous:
                    if not np.array_equal(previous['power'],power) or not np.array_equal(previous['boxes'],boxes):
                        raise ValueError('Existing partial cache differs; refusing overwrite')
            else:
                with target.open('xb') as stream: np.savez_compressed(stream,power=power,boxes=boxes)
            capture_records.append({'window_id':name[:-4],'capture_id':source.stem,'group_id':source.stem,
                'transmitter_id':row['transmitter_id'],'identity_verified':True,
                'identity_evidence':'UAVSig Readme filename scheme plus zero-based MAT id agreement',
                'partition':'test' if row['replicate']==5 else 'development',
                'fold':-1 if row['replicate']==5 else row['replicate'],
                'channel':row['channel'],'capture_day':'2024-05-09','segment':segment,
                'source_path':str(source),'source_sha256':sha,'file':name,'sha256':file_hash(target)})
        audit_row=dict(filename=source.name,eligible_windows=len(valid),selected_segments=selected,
                       transmitter_id=row['transmitter_id'],channel=row['channel'],mat_id=expected)
        write_json(receipt,{'windows':args.windows,'records':capture_records,'audit':audit_row})
        records.extend(capture_records);audit.append(audit_row)
        print(f'{source.name}: selected {len(selected)} of {len(valid)} eligible windows',flush=True)
        del data
    validate_records(records)
    index={'schema':1,'synthetic':False,'dataset_version':'4.0','records':records,
           'manifest_sha256':file_hash(args.manifest),'protocol':'five replicate-held-out development folds; replicate 05 locked test',
           'limitation':'All single-drone recordings are from one day. Capture-level, not session/day-independent validation.',
           'known_dataset_issue':'Publisher reports dropped IQ samples/random gaps; no continuity across a dropped gap is assumed.'}
    write_json(out/'index.json',index)
    thin=copy.deepcopy(index); thin['records']=[]
    for capture in sorted({r['capture_id'] for r in records}):
        rr=[r for r in records if r['capture_id']==capture]
        thin['records'].extend([rr[0],rr[-1]])
    thin['protocol']+='; first/last selected windows only for smoke test'
    write_json(out/'index_smoke.json',thin)
    channel=copy.deepcopy(index)
    for r in channel['records']:
        if r['partition']=='development': r['fold']=r['channel']-1
    channel['protocol']='four leave-one-channel-out development folds; replicate 05 locked test'
    validate_records(channel['records'])
    write_json(out/'index_channel_holdout.json',channel)
    write_json(out/'selection_audit.json',{'captures':audit,'total_windows':len(records)})
    print('Dataset cache and both evaluation protocols ready.',flush=True)


if __name__=='__main__': main()
