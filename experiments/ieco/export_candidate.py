"""Export development examples of a selected pipeline as float MATLAB tensors."""
import argparse
import json
from pathlib import Path
from scipy.io import savemat
from .common import write_json
from .data.dataset import load_dataset
from .preprocessing.transforms import representation, transform


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',type=Path,required=True)
    p.add_argument('--candidate',default='best',help='best, recommended, or a candidate hash from cache/')
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--limit',type=int,default=3)
    args=p.parse_args()
    if args.limit<1 or args.output.exists():
        p.error('Use a positive limit and a new output directory')
    run=json.loads((args.run/'run_config.json').read_text())
    summary=json.loads((args.run/'summary.json').read_text())
    if args.candidate in ('best','recommended'):
        item=summary['optimizer_best' if args.candidate=='best' else 'recommended_including_baselines']
    else:
        if len(args.candidate)!=64 or any(c not in '0123456789abcdef' for c in args.candidate):
            p.error('Invalid candidate hash')
        item=json.loads((args.run/'cache'/f'{args.candidate}.json').read_text())
    if item is None:
        p.error('No feasible recommendation exists for this run')
    params=item['parameters']
    _,records=load_dataset(run['dataset'])
    args.output.mkdir(parents=True)
    for i,row in enumerate(records[:args.limit]):
        u=representation(row['power'],params['domain'])
        v=transform(u,params)
        savemat(args.output/f'example_{i:03d}.mat',
                {'baseline':u,'filtered':v,'boxes':row['boxes'],
                 'window_id':row['window_id'],'parameters_json':json.dumps(params)},do_compression=True)
    write_json(args.output/'parameters.json',{'parameters':params,'run':str(args.run),
                    'candidate_id':item['candidate_id'],'synthetic':run['synthetic'],
                    'notice':'Development examples, not final test results. Arrays use time rows/frequency columns.'})
    print(f'Exported {min(args.limit,len(records))} float MATLAB examples to {args.output}')


if __name__=='__main__':
    main()
