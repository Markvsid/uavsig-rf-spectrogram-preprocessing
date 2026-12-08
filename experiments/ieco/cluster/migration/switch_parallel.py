"""One-time migration; run only after the original Slurm job has stopped."""
import json
import shutil
import importlib.metadata
from pathlib import Path
from experiments.ieco.common import digest, file_hash, write_json
ROOT=Path('/mnt/pixstor/data/mvsx6x/uavsig_ieco')
source=ROOT/'results/replicate_19598524_12_clahe_linear_ieco_seed0'
target=ROOT/'results/replicate_parallel_v1_clahe_linear_ieco_seed0'
old=json.loads((source/'run_config.json').read_text())
code=ROOT/'code_parallel_v1/experiments/ieco'
hashes={str(f.relative_to(code)):file_hash(f) for f in sorted(code.rglob('*.py'))}
changed={p for p in set(old['code'])|set(hashes) if old['code'].get(p)!=hashes.get(p)}
allowed={'objectives/evaluate.py','run_search.py','cluster/launch_search.py','cluster/benchmark.py','tests/test_core.py'}
assert changed<=allowed, changed
assert file_hash(Path(old['dataset']))==old['index_sha256']
assert json.loads((ROOT/'pilot_config.json').read_text())==old['config']
assert all(importlib.metadata.version(k)==v for k,v in old['versions'].items())
assert json.loads((ROOT/'results/benchmark_19603623/COMPLETE.json').read_text())['equivalent']
checkpoint=json.loads((source/'checkpoint.json').read_text())
for f in (source/'cache').glob('*.json'):
    r=json.loads(f.read_text())
    assert digest(r['parameters'])==f.stem==r['candidate_id']
shutil.copytree(source,target)
shutil.copy2(source/'run_config.json',target/'original_run_config.json')
shutil.copy2(source/'provenance.json',target/'original_provenance.json')
namespace={k:old[k] for k in ('config','index_sha256','versions','family','optimizer')}
namespace['code']=hashes
new=dict(old,code=hashes,run_id=digest(namespace))
write_json(target/'run_config.json',new)
provenance=json.loads((target/'provenance.json').read_text())
provenance.update(workers=4,migrated_from=str(source))
write_json(target/'provenance.json',provenance)
write_json(target/'migration.json',dict(source=str(source),old_run_id=old['run_id'],new_run_id=new['run_id'],
    changed_files=sorted(changed),checkpoint_evaluations=checkpoint['evaluations'],
    checkpoint_sha256=file_hash(source/'checkpoint.json'),
    cache_files=len(list((target/'cache').glob('*.json'))),
    note='Original retained; partial generation replay uses copied cache. Full-data equivalence required before resume.'))
print(target,flush=True)
