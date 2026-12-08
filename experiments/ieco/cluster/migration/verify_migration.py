"""Validate one real cached candidate against the new four-worker evaluator."""
import json
from pathlib import Path
from experiments.ieco.common import canonical,write_json
from experiments.ieco.data.dataset import load_dataset
from experiments.ieco.objectives.evaluate import Evaluator
from experiments.ieco.cluster.benchmark import scientific_result
ROOT=Path('/mnt/pixstor/data/mvsx6x/uavsig_ieco')
output=ROOT/'results/replicate_parallel_v1_clahe_linear_ieco_seed0'
config=json.loads((output/'run_config.json').read_text())
_,records=load_dataset(Path(config['dataset']))
candidates=[json.loads(p.read_text()) for p in (output/'cache').glob('*.json')]
old=min((r for r in candidates if r['parameters']['family']=='clahe_linear' and r['status']=='feasible'),key=lambda r:r['fitness'])
evaluator=Evaluator(records,config['config'],output,workers=4)
try:
    new=evaluator.compute(old['parameters'])
finally:
    evaluator.close()
expected={k:v for k,v in old.items() if k not in ('parameters','candidate_id')}
assert canonical(scientific_result(new))==canonical(scientific_result(expected)), 'Migration equivalence failed'
write_json(output/'migration_verified.json',dict(candidate_id=old['candidate_id'],windows=len(records),workers=4,equivalent=True))
print('Full-development-data migration equivalence PASSED',flush=True)
