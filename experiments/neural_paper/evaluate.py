"""Paper-aligned inference on frozen captures; writes immutable predictions and metrics."""
import argparse,json,os,uuid,time
from pathlib import Path
import numpy as np
import torch
from .dataset import Windows
from .model import PaperDetector
from .metrics import decode,iou
from experiments.ieco.common import file_hash

def truth_boxes(meta,window,identity):
    return [([(f0+f1)/1024,(t0+t1)/1024,(f1-f0)/512,(t1-t0)/512],identity)
            for t0,f0,t1,f1 in meta['boxes'][window]]

def score(records):
    tp=fp=fn=right=0
    conf=np.zeros((4,4),dtype=int);itp=np.zeros(4,dtype=int);ifp=np.zeros(4,dtype=int);ifn=np.zeros(4,dtype=int)
    captures={}
    for row in records:
        used=set();truth=row['truth'];pred=row['predictions'];capture=row['capture']
        votes=captures.setdefault(capture,dict(actual=row['identity'],votes=np.zeros(4),detections=0))
        for confidence,box,klass in pred:
            votes['votes'][klass]+=confidence;votes['detections']+=1
            matches=[(iou(box,g[0]),j) for j,g in enumerate(truth) if j not in used]
            quality,j=max(matches,default=(0.,-1))
            if quality>=.5:
                used.add(j);tp+=1;actual=truth[j][1];right+=actual==klass;conf[actual,klass]+=1
                if actual==klass:itp[actual]+=1
                else:ifn[actual]+=1;ifp[klass]+=1
            else:fp+=1;ifp[klass]+=1
        fn+=len(truth)-len(used)
        for j,g in enumerate(truth):
            if j not in used:ifn[g[1]]+=1
    f1=2*itp/np.maximum(2*itp+ifp+ifn,1)
    capture_rows=[];correct=0
    for name,v in sorted(captures.items()):
        predicted=int(np.argmax(v['votes'])) if v['detections'] else None
        correct+=predicted==v['actual']
        capture_rows.append(dict(capture=name,actual=v['actual'],predicted=predicted,
            detections=v['detections'],votes=v['votes'].tolist()))
    return dict(precision=tp/max(tp+fp,1),recall=tp/max(tp+fn,1),
        conditional_identity_accuracy=right/max(tp,1),identity_macro_f1=float(f1.mean()),
        identity_per_drone_f1=f1.tolist(),tp=tp,fp=fp,fn=fn,confusion=conf.tolist(),
        capture_accuracy=correct/max(len(capture_rows),1),captures=capture_rows)

def main():
    p=argparse.ArgumentParser();p.add_argument('--index',type=Path,required=True)
    p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--partition',choices=['validation','test'],required=True);a=p.parse_args()
    if a.output.exists():p.error('Output must be a new unique directory')
    if not a.checkpoint.is_file():p.error('Checkpoint missing')
    checkpoint=torch.load(a.checkpoint,map_location='cpu',weights_only=False)
    config=checkpoint['config'];dataset=Windows(a.index,config['version']['parameters'],a.partition)
    if config['index_sha256']!=file_hash(a.index):raise ValueError('Dataset index changed')
    device='cuda' if torch.cuda.is_available() else 'cpu';model=PaperDetector().to(device)
    model.load_state_dict(checkpoint['model']);model.eval()
    a.output.mkdir(parents=True)
    manifest=dict(partition=a.partition,checkpoint=str(a.checkpoint),checkpoint_sha256=file_hash(a.checkpoint),
        version=config['version'],index_sha256=file_hash(a.index),threshold=.5,nms_iou=.5,matching_iou=.5,
        capture_rule='Confidence-weighted vote of all decoded transmissions; no detections means unknown',
        source_sha256={f.name:file_hash(f) for f in sorted(Path(__file__).parent.glob('*.py'))})
    with (a.output/'manifest.json').open('x') as stream:json.dump(manifest,stream,indent=2)
    records=[];start=time.perf_counter()
    with torch.no_grad(),(a.output/'predictions.jsonl').open('x') as stream:
        for ix in range(len(dataset)):
            tensor,_,capture,window=dataset[ix]
            grid=model(tensor[None].to(device)).cpu().numpy()[0]
            identity=int(dataset.meta[capture]['transmitter_id'].split('_')[-1])-1
            row=dict(capture=capture,window=window,identity=identity,
                truth=truth_boxes(dataset.meta[capture],window,identity),predictions=decode(grid))
            records.append(row);stream.write(json.dumps(row)+'\n')
        stream.flush();os.fsync(stream.fileno())
    results=score(records);results['seconds']=time.perf_counter()-start;results['windows']=len(records)
    results['prediction_sha256']=file_hash(a.output/'predictions.jsonl')
    with (a.output/'metrics.json').open('x') as stream:json.dump(results,stream,indent=2)
    print(json.dumps({k:v for k,v in results.items() if k!='captures'}),flush=True)

if __name__=='__main__':main()
