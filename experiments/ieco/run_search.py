"""Run IECO/random search with no model training. Invoke as a module from repo root."""
import argparse
import csv
import importlib.metadata
import json
from pathlib import Path
import platform
import sys
import time
import numpy as np
from .common import digest, file_hash, write_json
from .data.dataset import load_dataset
from .objectives.evaluate import Evaluator
from .optimizers.ieco import run
from .search_spaces.families import DIMENSIONS, decode


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset', type=Path, required=True, help='Prepared index.json')
    p.add_argument('--output', type=Path, required=True, help='New run directory, or existing one with --resume')
    p.add_argument('--config', type=Path, default=Path(__file__).parent/'config/pilot.json')
    p.add_argument('--family', choices=DIMENSIONS, default='clahe_linear')
    p.add_argument('--optimizer', choices=('ieco','random'), default='ieco')
    p.add_argument('--population', type=int)
    p.add_argument('--iterations', type=int)
    p.add_argument('--seed', type=int)
    p.add_argument('--workers', type=int, default=1, help='Parallel windows per candidate')
    p.add_argument('--resume', action='store_true')
    args = p.parse_args()
    if args.workers < 1:
        p.error('workers must be positive')
    config = json.loads(args.config.read_text())
    for key in ('population','iterations','seed'):
        if getattr(args,key) is not None:
            config[key] = getattr(args,key)
    if config['population']<4 or config['iterations']<3:
        p.error('population must be >=4; iterations must be >=3')
    allowed = {'shift_mae','weak_loss_increase','saturation_increase'}
    if not config['guardrails'] or not set(config['guardrails']) <= allowed or any(
            not np.isfinite(v) or v<=0 for v in config['guardrails'].values()):
        p.error('Guardrails must contain positive finite thresholds for supported deterministic metrics')
    try:
        index, records = load_dataset(args.dataset)
    except ValueError as error:
        p.error(str(error))
    if not index.get('synthetic') and not config.get('guardrails_calibrated'):
        p.error('Calibrate development-data guardrails and set guardrails_calibrated=true in a copied config first')
    root = Path(__file__).parent
    sources = {str(f.relative_to(root)):file_hash(f) for f in sorted(root.rglob('*.py'))}
    versions = {k:importlib.metadata.version(k) for k in ('numpy','scipy','scikit-image')}
    namespace = {'config':config, 'index_sha256':file_hash(args.dataset), 'code':sources,
                 'versions':versions, 'family':args.family, 'optimizer':args.optimizer}
    run_id = digest(namespace)
    if args.resume:
        saved = json.loads((args.output/'run_config.json').read_text())
        if saved['run_id'] != run_id:
            p.error('Resume rejected: data/config/code/backend changed; use a new run directory')
    else:
        if args.output.exists():
            p.error('Output already exists; choose a new directory or use --resume')
        args.output.mkdir(parents=True)
        write_json(args.output/'run_config.json', dict(namespace,run_id=run_id,
            dataset=str(args.dataset.resolve()), synthetic=bool(index.get('synthetic'))))
        write_json(args.output/'provenance.json', {'python':sys.version,'platform':platform.platform(),'workers':args.workers,
                                                 'notice':'No neural model is trained in this search.'})
    evaluator = Evaluator(records,config,args.output,workers=args.workers)
    import atexit
    atexit.register(evaluator.close)
    baseline_results = [evaluator.evaluate({'family':'baseline','domain':d},role='baseline') for d in ('linear','db')]
    checkpoint_path = args.output/'checkpoint.json'
    state = json.loads(checkpoint_path.read_text()) if args.resume and checkpoint_path.exists() else None
    last_print = [0.]
    def objective(z):
        result = evaluator.evaluate(decode(args.family,z),z)
        if time.monotonic()-last_print[0]>15:
            print(f'{args.optimizer}: request {evaluator.requests}, fitness={result["fitness"]:.6f}, '
                  f'status={result["status"]}',flush=True)
            last_print[0] = time.monotonic()
        return result['fitness']
    def checkpoint(s):
        write_json(checkpoint_path,s)
    if args.optimizer=='ieco':
        state = run(objective,DIMENSIONS[args.family],config['population'],config['iterations'],
                    config['seed'],state,checkpoint)
    else:
        rng = np.random.default_rng(config['seed'])
        if state is None:
            state = {'evaluations':0,'overall_score':None,'overall_position':None,'history':[]}
        else:
            rng.bit_generator.state = state['rng']
        budget = config['population']*(config['iterations']+2)
        for i in range(state['evaluations'],budget):
            z = rng.random(DIMENSIONS[args.family]); value = objective(z)
            if state['overall_score'] is None or value<state['overall_score']:
                state.update(overall_score=value,overall_position=z.tolist())
            state['evaluations'] += 1
            state['rng'] = rng.bit_generator.state
            state['history'].append({'evaluations':state['evaluations'],'best':state['overall_score']})
            checkpoint(state)
    best = evaluator.evaluate(decode(args.family,state['overall_position']),role='optimizer_best')
    # No-op baselines remain eligible even when the searched family has no exact identity member.
    eligible = [r for r in [*baseline_results,best] if r['status']=='feasible']
    recommended = min(eligible,key=lambda r:r['fitness']) if eligible else None
    summary = {'optimizer':args.optimizer,'family':args.family,'evaluations':state['evaluations'],
               'optimizer_best':best,'reference_baselines':baseline_results,
               'recommended_including_baselines':recommended,'synthetic':bool(index.get('synthetic')),
               'notice':'Proxy results only. No deep-learning or untouched-test accuracy was measured.'}
    write_json(args.output/'summary.json',summary)
    with (args.output/'generation_history.csv').open('w',newline='') as stream:
        fields = ['phase','iteration','evaluations','best']
        writer = csv.DictWriter(stream,fieldnames=fields)
        writer.writeheader()
        writer.writerows(state['history'])
    heading = 'SYNTHETIC ENGINEERING TEST' if index.get('synthetic') else 'Development proxy search'
    report = [f'# {heading}', '', summary['notice'], '',
              f'Optimizer: {args.optimizer}; family: {args.family}; optimizer calls: {state["evaluations"]}.',
              'Two external baseline evaluations are additional and equal for all optimizers.', '',
              '| Candidate | Status | Retrieval accuracy | Fitness |','|---|---|---:|---:|']
    for r in [*baseline_results,best]:
        acc = 'unavailable' if r['accuracy'] is None else f'{r["accuracy"]:.6f}'
        report.append(f'| {r["parameters"]} | {r["status"]} | {acc} | {r["fitness"]:.6f} |')
    report.extend(['','Full per-capture predictions, descriptor scores, and artifact metrics are in `cache/*.json`.',
                   'Every attempted evaluation is in `trials.jsonl`; optimizer history and RNG state are in `checkpoint.json`.',
                   'Test tensors were not loaded. No fingerprinting-generalization claim follows from synthetic results.'])
    (args.output/'report.md').write_text('\n'.join(report)+'\n')
    print(f'Completed {state["evaluations"]} optimizer calls. Report: {args.output}/report.md')


if __name__=='__main__':
    main()
