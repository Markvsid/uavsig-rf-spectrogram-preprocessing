"""Development smoke/training runner with immutable checkpoints."""
import argparse,json,os,sys,uuid,hashlib,time,random
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader
from experiments.ieco.common import write_json,file_hash
from .dataset import Windows
from .model import PaperDetector
from .loss import detection_loss
from .metrics import evaluate as evaluate_detections
from experiments.ieco.cluster.download import ROOT, LIMIT, usage

def free_bytes(root):
    st=os.statvfs(root);return st.f_bavail*st.f_frsize

def planned_epoch_checkpoints(start_epoch,end_epoch,stage,final_interval):
    return [e for e in range(start_epoch+1,end_epoch+1)
            if stage=='development' or e%final_interval==0 or e==end_epoch]

def save_checkpoint(run,model,optimizer,epoch,step,metrics,config):
    if free_bytes(run)<int(config['min_free_bytes']) or usage(ROOT)>LIMIT-int(config['projected_checkpoint_bytes'])*2:
        raise RuntimeError('Storage headroom too low under filesystem or personal 450 GB cap; retaining all models')
    name=f'epoch_{epoch:03d}_step_{step:08d}_{uuid.uuid4().hex}.pt';path=run/name
    payload=dict(model=model.state_dict(),optimizer=optimizer.state_dict(),epoch=epoch,step=step,
        torch_rng=torch.get_rng_state(),numpy_rng=np.random.get_state(),python_rng=random.getstate(),
        cuda_rng=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,config=config,metrics=metrics)
    # Exclusive creation retains even an interrupted or failed checkpoint write.
    # No model-bearing temporary file is removed or overwritten.
    with path.open('xb') as stream:
        torch.save(payload,stream)
        stream.flush();os.fsync(stream.fileno())
    best_path=run/'best.json'
    previous=json.loads(best_path.read_text())['metrics'] if best_path.exists() else None
    is_best=(config['stage']=='development' and
        (previous is None or (metrics.get('identity_macro_f1',-1),-metrics['validation_loss'])>
         (previous.get('identity_macro_f1',-1),-previous['validation_loss'])))
    event=dict(path=name,sha256=file_hash(path),epoch=epoch,step=step,metrics=metrics,
        latest_reference=True,best_reference=is_best)
    with (run/'checkpoint_events.jsonl').open('a') as stream:stream.write(json.dumps(event)+'\n');stream.flush();os.fsync(stream.fileno())
    write_json(run/'latest.json',event)
    if is_best:write_json(best_path,event)
    return path

def main():
    p=argparse.ArgumentParser();p.add_argument('--index',type=Path,required=True);p.add_argument('--versions',type=Path,required=True)
    p.add_argument('--version',type=int,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--seed',type=int,default=11);p.add_argument('--epochs',type=int,default=1);p.add_argument('--limit',type=int)
    p.add_argument('--resume-from',type=Path)
    p.add_argument('--stage',choices=['development','final'],default='development')
    p.add_argument('--final-checkpoint-every',type=int,default=1)
    p.add_argument('--batch-size',type=int,default=1);p.add_argument('--min-free-gb',type=int,default=100)
    args=p.parse_args()
    if args.output.exists():p.error('Output must be a new unique directory')
    if args.epochs<1 or args.batch_size<1 or args.final_checkpoint_every<1:p.error('Positive epochs, batch size and checkpoint interval required')
    if args.stage=='development' and args.final_checkpoint_every!=1:p.error('Development saves every epoch for matched checkpoint selection')
    v=next(x for x in json.loads(args.versions.read_text())['versions'] if x['version']==args.version)
    torch.manual_seed(args.seed);np.random.seed(args.seed);random.seed(args.seed)
    train=Windows(args.index,v['parameters'],'train' if args.stage=='development' else 'final',args.limit)
    valid=Windows(args.index,v['parameters'],'validation',args.limit) if args.stage=='development' else None
    device='cuda' if torch.cuda.is_available() else 'cpu';model=PaperDetector().to(device)
    optimizer=torch.optim.Adam(model.parameters(),lr=1e-4)
    resume=torch.load(args.resume_from,map_location='cpu',weights_only=False) if args.resume_from else None
    if resume:
        if (resume['config']['version']['candidate_id']!=v['candidate_id'] or resume['config']['seed']!=args.seed
                or resume['config']['stage']!=args.stage or resume['config']['index_sha256']!=file_hash(args.index)):
            raise ValueError('Resume candidate, seed, stage or data mismatch')
        model.load_state_dict(resume['model']);optimizer.load_state_dict(resume['optimizer'])
        torch.set_rng_state(resume['torch_rng']);np.random.set_state(resume['numpy_rng']);random.setstate(resume['python_rng'])
        if torch.cuda.is_available() and resume['cuda_rng'] is not None:torch.cuda.set_rng_state_all(resume['cuda_rng'])
    projected_checkpoint=sum(x.numel()*x.element_size() for x in model.state_dict().values())*3
    start_epoch=int(resume['epoch']) if resume else 0
    if args.epochs<=start_epoch:raise ValueError('Requested end epoch must exceed resume checkpoint epoch')
    save_epochs=planned_epoch_checkpoints(start_epoch,args.epochs,args.stage,args.final_checkpoint_every)
    planned_checkpoint_bytes=projected_checkpoint*(len(save_epochs)+2)
    required=max(args.min_free_gb*1_000_000_000,planned_checkpoint_bytes)
    if free_bytes(args.output.parent)<required or usage(ROOT)+planned_checkpoint_bytes>LIMIT-10_000_000_000:
        raise RuntimeError('Insufficient storage for immutable checkpoint budget')
    args.output.mkdir(parents=True)
    config=dict(version=v,seed=args.seed,stage=args.stage,epochs=args.epochs,batch_size=args.batch_size,limit=args.limit,
        final_checkpoint_every=args.final_checkpoint_every,index_sha256=file_hash(args.index),
        min_free_bytes=args.min_free_gb*1_000_000_000,torch=torch.__version__,device=device,model_parameters=sum(x.numel() for x in model.parameters()),
        projected_checkpoint_bytes=projected_checkpoint,resume_source=str(args.resume_from) if args.resume_from else None,
        resume_source_sha256=file_hash(args.resume_from) if args.resume_from else None,
        requirements_sha256=file_hash(Path(__file__).parent/'requirements.lock'),
        source_sha256={f.name:file_hash(f) for f in sorted(Path(__file__).parent.glob('*.py'))},
        notice='Training uses development captures only; no locked test data loaded')
    write_json(args.output/'config.json',config)
    loader=DataLoader(train,batch_size=args.batch_size,shuffle=True,num_workers=0)
    validation=DataLoader(valid,batch_size=args.batch_size,shuffle=False,num_workers=0) if valid is not None else None
    step=int(resume['step']) if resume else 0
    save_checkpoint(args.output,model,optimizer,start_epoch,step,dict(validation_loss=1e9,identity_macro_f1=-1),config)
    for epoch in range(start_epoch+1,args.epochs+1):
        start=time.perf_counter();model.train();total=0.;n=0
        for x,y,_,_ in loader:
            x=x.to(device);y=y.to(device);optimizer.zero_grad(set_to_none=True)
            pred=model(x);loss=detection_loss(pred,y)
            if not torch.isfinite(loss):raise RuntimeError('Nonfinite loss')
            loss.backward();optimizer.step();step+=1;total+=float(loss.item());n+=1
        metrics=dict(train_loss=total/n,seconds=time.perf_counter()-start,
            max_gpu_allocated_bytes=torch.cuda.max_memory_allocated() if device=='cuda' else 0)
        if validation is not None:
            model.eval();vtotal=0.;vn=0;all_pred=[];all_target=[]
            with torch.no_grad():
                for x,y,_,_ in validation:
                    prediction=model(x.to(device));vtotal+=float(detection_loss(prediction,y.to(device)).item());vn+=1
                    all_pred.extend(prediction.cpu().numpy());all_target.extend(y.numpy())
            metrics.update(validation_loss=vtotal/vn,**evaluate_detections(all_pred,all_target))
        if epoch in save_epochs:
            save_checkpoint(args.output,model,optimizer,epoch,step,metrics,config)
        print(json.dumps(dict(epoch=epoch,step=step,**metrics)),flush=True)
    write_json(args.output/'COMPLETE.json',dict(epochs=args.epochs,steps=step))

if __name__=='__main__':main()
