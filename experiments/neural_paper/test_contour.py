"""Input geometry, empty-window, and reproducibility checks for contour v1."""
import json
from pathlib import Path
import numpy as np
from experiments.ieco.common import digest
from .contour import apply


def main():
    path=Path(__file__).parent/'config/contour_v1.json'
    version=json.loads(path.read_text())['versions'][0]
    p=version['parameters']
    assert version['candidate_id']==digest(p)

    blank=np.zeros((512,512),dtype=np.float32)
    assert np.count_nonzero(apply(blank,p))==0
    impulse=blank.copy();impulse[256,256]=1
    assert np.count_nonzero(apply(impulse,p))==0

    vertical=blank.copy();vertical[100:400,200:240]=1
    out,stages=apply(vertical,p,return_stages=True)
    assert out.shape==(512,512) and out.dtype==np.float32
    assert set(np.unique(out))=={0.,1.} and np.array_equal(out,apply(vertical,p))
    assert len(stages['contours'])==1 and out[250,220]==0
    rows,cols=np.nonzero(out)
    assert rows.min()>=98 and rows.max()<=401 and cols.min()>=198 and cols.max()<=241

    border=blank.copy();border[:30,100:200]=1
    assert np.count_nonzero(apply(border,p)[0])>0
    try:apply(np.zeros((256,256),dtype=np.float32),p)
    except ValueError:pass
    else:raise AssertionError('Invalid geometry accepted')
    print('contour transform checks passed')


if __name__=='__main__':main()
