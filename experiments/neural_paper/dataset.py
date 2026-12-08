"""Full-window detector dataset; only selected partitions are opened."""
import json
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import Dataset
from experiments.ieco.preprocessing.transforms import representation,transform
from .contour import FAMILY as CONTOUR_FAMILY, apply as contour_transform

class Windows(Dataset):
    def __init__(self,index,parameters,mode='train',limit=None):
        if mode not in ('train','validation','final','test'):raise ValueError(mode)
        self.index=Path(index);self.parameters=parameters;self.entries=[];self.mem={};self.meta={}
        manifest=json.loads(self.index.read_text())
        for r in manifest['entries']:
            rep=r['fold'];part=r['partition']
            take=(part=='test') if mode=='test' else (part=='development' and
                (rep<4 if mode=='train' else rep==4 if mode=='validation' else True))
            if not take:continue
            meta=json.loads((self.index.parent/r['metadata_file']).read_text())
            self.meta[r['capture_id']]=meta
            for i in range(r['count']):
                self.entries.append((r['capture_id'],i,r['transmitter_id']))
                if limit and len(self.entries)>=limit:break
            if limit and len(self.entries)>=limit:break
        if not self.entries:raise ValueError(f'No windows for {mode}')
    def __len__(self):return len(self.entries)
    def __getitem__(self,ix):
        capture,i,label=self.entries[ix]
        if capture not in self.mem:self.mem[capture]=np.load(self.index.parent/(capture+'.npy'),mmap_mode='r')
        power=np.asarray(self.mem[capture][i],dtype='float64')
        base=representation(power,self.parameters['domain'])
        x=(contour_transform(base,self.parameters) if self.parameters['family']==CONTOUR_FAMILY
           else transform(base,self.parameters))
        boxes=self.meta[capture]['boxes'][i]
        target=np.zeros((15,15,9),dtype='float32');box_list=[]
        for t0,f0,t1,f1 in boxes:
            cx=(f0+f1)/1024;cy=(t0+t1)/1024;w=(f1-f0)/512;h=(t1-t0)/512
            row=min(14,int(cy*15));col=min(14,int(cx*15));
            # Paper grid permits one object per cell. Keep the larger annotated box.
            if target[row,col,8]>0 and target[row,col,6]*target[row,col,7]>=w*h:
                continue
            target[row,col,int(label.split('_')[-1])-1]=1
            target[row,col,4:8]=[cx*15-col,cy*15-row,w,h];target[row,col,8]=1
            box_list.append([cx,cy,w,h,int(label.split('_')[-1])-1])
        return torch.from_numpy(x[None].copy()),torch.from_numpy(target),capture,i
