"""Collect feasible, distinct proxy finalists from compatible completed searches."""
import argparse
import json
from pathlib import Path
from .common import digest, write_json


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--runs', nargs='+',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--count',type=int,default=5)
    args = p.parse_args()
    if args.count<1 or args.output.exists():
        p.error('Use a positive count and a new output file')
    protocol = None; all_candidates = {}
    for folder in args.runs:
        run = json.loads((folder/'run_config.json').read_text())
        evaluation_config = {k:v for k,v in run['config'].items() if k not in ('seed','population','iterations')}
        key = digest({'data':run['index_sha256'],'code':run['code'],
                      'versions':run['versions'],'evaluation_config':evaluation_config})
        if protocol is not None and protocol!=key:
            p.error('Runs use different data, evaluator versions, or diagnostic thresholds')
        protocol = key
        for path in (folder/'cache').glob('*.json'):
            r = json.loads(path.read_text())
            if r['status']=='feasible' and r['parameters']['family']!='baseline':
                all_candidates[r['candidate_id']] = dict(r,source_run=str(folder))
    ranked = sorted(all_candidates.values(),key=lambda r:(r['fitness'],r['candidate_id']))
    chosen=[]; families=set()
    for r in ranked:
        family=r['parameters']['family']
        if family not in families:
            chosen.append(r); families.add(family)
        if len(chosen)==args.count: break
    for r in ranked:
        if len(chosen)>=args.count: break
        if r['candidate_id'] not in {c['candidate_id'] for c in chosen}: chosen.append(r)
    write_json(args.output,{'notice':'Development proxy shortlist, not validated deep-model winners. '
                           'Family diversity is prioritized; train both reference baselines separately.',
                           'protocol':protocol,'candidates':chosen})
    print(f'Saved {len(chosen)} feasible configurations to {args.output}')


if __name__=='__main__':
    main()
