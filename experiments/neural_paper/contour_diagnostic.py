"""Development-only stage figures and numerical checks for the contour input."""
import argparse,json,time
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw
from experiments.ieco.preprocessing.transforms import representation
from experiments.ieco.common import file_hash
from .contour import apply


def panel(rows, title):
    labels=('dB input','median','Otsu mask','closed mask','contour map')
    width=512*5;height=(512+30)*len(rows)
    canvas=Image.new('RGB',(width,height),'white');draw=ImageDraw.Draw(canvas)
    for row,(description,views) in enumerate(rows):
        y=row*(512+30)
        for col,(label,array) in enumerate(zip(labels,views)):
            x=col*512
            draw.text((x+8,y+8),f'{title}: {description} | {label}',fill='black')
            gray=np.uint8(np.rint(np.clip(array,0,1)*255))
            canvas.paste(Image.fromarray(gray,mode='L').convert('RGB'),(x,y+30))
    return canvas


def main():
    p=argparse.ArgumentParser();p.add_argument('--index',type=Path,required=True)
    p.add_argument('--versions',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    if a.output.exists():p.error('Output directory must be new')
    candidate=json.loads(a.versions.read_text())['versions'][0]
    params=candidate['parameters'];manifest=json.loads(a.index.read_text())
    a.output.mkdir(parents=True)
    records=[];selected={};start=time.perf_counter()
    for row in manifest['entries']:
        identity=row['transmitter_id']
        if row['partition']!='development' or identity in selected:continue
        meta=json.loads((a.index.parent/row['metadata_file']).read_text())
        labeled=next((i for i,boxes in enumerate(meta['boxes']) if boxes),None)
        empty=next((i for i,boxes in enumerate(meta['boxes']) if not boxes),None)
        if labeled is None or empty is None:continue
        selected[identity]=row['capture_id']
        power=np.load(a.index.parent/row['power_file'],mmap_mode='r')
        views=[]
        for kind,window in (('labeled',labeled),('empty',empty)):
            base=representation(power[window],params['domain'])
            contour,stages=apply(base,params,return_stages=True)
            views.append((f'{kind} window {window}',(base,stages['median'],
                stages['otsu_mask'],stages['closed_mask'],contour)))
            records.append(dict(identity=identity,capture=row['capture_id'],window=window,
                source_kind=kind,annotations=len(meta['boxes'][window]),threshold=stages['threshold'],
                otsu_foreground_fraction=float(stages['otsu_mask'].mean()),
                closed_foreground_fraction=float(stages['closed_mask'].mean()),
                contour_count=len(stages['contours']),contour_pixels=int(contour.sum()),
                contour_fraction=float(contour.mean())))
        panel(views,identity).save(a.output/(identity+'.png'))
    if len(selected)!=4:raise RuntimeError(f'Expected four drone identities; found {sorted(selected)}')
    report=dict(candidate_id=candidate['candidate_id'],candidate_parameters=params,
        index_sha256=file_hash(a.index),versions_sha256=file_hash(a.versions),
        seconds=time.perf_counter()-start,records=records)
    with (a.output/'diagnostics.json').open('x') as stream:json.dump(report,stream,indent=2)
    print(json.dumps(dict(windows=len(records),figures=len(selected),seconds=report['seconds'],
        contour_pixels=[r['contour_pixels'] for r in records])),flush=True)

if __name__=='__main__':main()
