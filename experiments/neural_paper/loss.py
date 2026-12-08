"""Explicit YOLO-style loss choice where paper equation is ambiguous."""
import torch

def detection_loss(pred,target):
    obj=target[...,8]>0;no=~obj
    xy=((pred[...,4:6][obj]-target[...,4:6][obj])**2).sum()
    wh=((pred[...,6:8][obj].clamp_min(1e-6).sqrt()-target[...,6:8][obj].clamp_min(1e-6).sqrt())**2).sum()
    cls=((pred[...,:4][obj]-target[...,:4][obj])**2).sum()
    conf=((pred[...,8][obj]-1)**2).sum()+.1*(pred[...,8][no]**2).sum()
    return (xy+wh+cls+conf)/max(1,int(obj.sum()))
