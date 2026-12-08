"""Read metadata only; verify full-window labels and capture split."""
import json,sys
from pathlib import Path
from collections import Counter

def audit(index):
    index=Path(index);manifest=json.loads(index.read_text());capture=set();counts=Counter();windows=Counter();collisions=[]
    for row in manifest['entries']:
        stem=row['capture_id'];assert stem not in capture;capture.add(stem)
        meta=json.loads((index.parent/row['metadata_file']).read_text())
        assert meta['count']==row['count']==len(meta['boxes'])
        assert meta['transmitter_id']==row['transmitter_id']
        assert meta['partition']==row['partition'] and meta['fold']==row['fold']
        expected='test' if row['fold']==-1 else 'development'
        assert row['partition']==expected
        counts[(row['partition'],row['transmitter_id'])]+=1
        windows[row['partition']]+=row['count']
        for i,boxes in enumerate(meta['boxes']):
            cells=set()
            for t0,f0,t1,f1 in boxes:
                assert 0<=t0<t1<=512 and 0<=f0<f1<=512
                cell=(min(14,int((t0+t1)/1024*15)),min(14,int((f0+f1)/1024*15)))
                if cell in cells:collisions.append((stem,i,cell))
                cells.add(cell)
    assert len(capture)==96 and len(manifest['entries'])==96
    assert all(counts[('development',f'drone_{i}')]==20 for i in range(1,5))
    assert all(counts[('test',f'drone_{i}')]==4 for i in range(1,5))
    return dict(captures=len(capture),windows=dict(windows),collisions=len(collisions),
        collision_examples=collisions[:5],policy='Largest box wins within one grid cell; source annotations retained')
if __name__=='__main__':print(json.dumps(audit(Path(sys.argv[1]))))
