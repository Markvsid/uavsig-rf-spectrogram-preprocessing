"""Evaluate preprocessing artifacts without needing or guessing drone identity labels."""
import argparse
from pathlib import Path
import numpy as np
from scipy.io import loadmat, savemat
from .common import write_json
from .data.prepare_cache import exported_window
from .objectives.diagnostics import measure
from .preprocessing.transforms import representation, transform


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--inputs', nargs='+', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    if args.output.exists():
        p.error('Choose a new output directory')
    args.output.mkdir(parents=True)
    rows = []
    for number,path in enumerate(args.inputs):
        data = loadmat(path,squeeze_me=True)
        power,boxes = exported_window(data)
        for domain in ('linear','db'):
            u = representation(power,domain)
            configs = [{'family':'baseline','domain':domain},
                {'family':'clahe_'+domain,'domain':domain,'clip':.005,'time_tiles':8,
                 'frequency_tiles':8,'bins':256,'blend':1.},
                {'family':'clahe_'+domain,'domain':domain,'clip':.005,'time_tiles':16,
                 'frequency_tiles':16,'bins':256,'blend':1.}]
            for j,params in enumerate(configs):
                v = transform(u,params)
                metrics = measure(u,v,boxes,params,[(0,7),(0,-7),(5,0),(-5,0),(0,-102)])
                rows.append({'input':str(path),'parameters':params,'metrics':metrics})
                savemat(args.output/f'sample_{number}_{domain}_{j}.mat',
                        {'baseline':u,'filtered':v,'boxes':boxes,'parameters_json':str(params)})
    write_json(args.output/'artifact_metrics.json',{'notice':'Artifact audit only; no identity score or model training.',
                                                  'rows':rows})
    print(f'Saved {len(rows)} artifact measurements and float MATLAB arrays to {args.output}')


if __name__=='__main__':
    main()
