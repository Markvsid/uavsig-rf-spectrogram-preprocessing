"""Paper-matched detection precision/recall and conditional drone accuracy."""
import numpy as np

def iou(a,b):
    x0=max(a[0]-a[2]/2,b[0]-b[2]/2);y0=max(a[1]-a[3]/2,b[1]-b[3]/2)
    x1=min(a[0]+a[2]/2,b[0]+b[2]/2);y1=min(a[1]+a[3]/2,b[1]+b[3]/2)
    inter=max(0,x1-x0)*max(0,y1-y0)
    return inter/max(a[2]*a[3]+b[2]*b[3]-inter,1e-12)

def decode(grid,threshold=.5):
    records=[]
    for r,c in zip(*np.where(grid[...,8]>=threshold)):
        z=grid[r,c];box=[float((c+z[4])/15),float((r+z[5])/15),float(z[6]),float(z[7])]
        records.append((float(z[8]),box,int(np.argmax(z[:4]))))
    records.sort(key=lambda x:-x[0]);kept=[]
    for p in records:
        if all(iou(p[1],q[1])<.5 for q in kept):kept.append(p)
    return kept

def ground_truth(target):
    return [(1.,[(c+z[4])/15,(r+z[5])/15,z[6],z[7]],int(np.argmax(z[:4])))
            for r,c in zip(*np.where(target[...,8]>0)) for z in [target[r,c]]]

def evaluate(preds,targets):
    tp=fp=fn=right=0;conf=np.zeros((4,4),dtype=int)
    identity_tp=np.zeros(4,dtype=int);identity_fp=np.zeros(4,dtype=int);identity_fn=np.zeros(4,dtype=int)
    for p,t in zip(preds,targets):
        used=set();truth=ground_truth(t)
        for candidate in decode(p):
            options=[(iou(candidate[1],g[1]),j) for j,g in enumerate(truth) if j not in used]
            match=max(options,default=(0.,-1))
            if match[0]>=.5:
                tp+=1;used.add(match[1]);actual=truth[match[1]][2];predicted=candidate[2]
                right+=actual==predicted;conf[actual,predicted]+=1
                if actual==predicted:identity_tp[actual]+=1
                else:identity_fn[actual]+=1;identity_fp[predicted]+=1
            else:fp+=1;identity_fp[candidate[2]]+=1
        for j,g in enumerate(truth):
            if j not in used:identity_fn[g[2]]+=1
        fn+=len(truth)-len(used)
    f1=2*identity_tp/np.maximum(2*identity_tp+identity_fp+identity_fn,1)
    return dict(precision=tp/max(tp+fp,1),recall=tp/max(tp+fn,1),
                conditional_identity_accuracy=right/max(tp,1),identity_macro_f1=float(f1.mean()),
                identity_per_drone_f1=f1.tolist(),tp=tp,fp=fp,fn=fn,confusion=conf.tolist())
