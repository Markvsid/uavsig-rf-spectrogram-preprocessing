"""Copy a stopped run, preserving its complete history and checkpoint."""
import json,shutil,importlib.metadata
from pathlib import Path
from experiments.ieco.common import digest,file_hash,write_json
ROOT=Path('/mnt/pixstor/data/mvsx6x/uavsig_ieco')
source=ROOT/'results/replicate_parallel_v1_clahe_linear_ieco_seed0'
target=ROOT/'results/replicate_clahe_fix_v1_ieco_seed0'
validation=ROOT/'results/clahe_fix_validation_v1/COMPLETE.json'
assert json.loads(validation.read_text())['equivalent']
old=json.loads((source/'run_config.json').read_text())
code=ROOT/'code_clahe_fix_v1/experiments/ieco'
hashes={str(f.relative_to(code)):file_hash(f) for f in sorted(code.rglob('*.py'))}
changed={p for p in set(old['code'])|set(hashes) if old['code'].get(p)!=hashes.get(p)}
allowed={'preprocessing/transforms.py','preprocessing/fast_clahe.py','objectives/evaluate.py',
         'cluster/launch_search.py','tests/test_fast_clahe.py'}
assert all(p in allowed or p.startswith(('cluster/migration/','cluster/clahe_fix/')) for p in changed),changed
assert file_hash(Path(old['dataset']))==old['index_sha256']
assert json.loads((ROOT/'pilot_config.json').read_text())==old['config']
assert all(importlib.metadata.version(k)==v for k,v in old['versions'].items())
checkpoint=json.loads((source/'checkpoint.json').read_text())
for f in (source/'cache').glob('*.json'):
 r=json.loads(f.read_text());assert digest(r['parameters'])==f.stem==r['candidate_id']
shutil.copytree(source,target)
for name in ('run_config.json','provenance.json','migration.json'):
 shutil.copy2(source/name,target/('pre_clahe_fix_'+name))
namespace={k:old[k] for k in ('config','index_sha256','versions','family','optimizer')};namespace['code']=hashes
write_json(target/'run_config.json',dict(old,code=hashes,run_id=digest(namespace)))
p=json.loads((source/'provenance.json').read_text());p.update(workers=4,migrated_from=str(source),clahe_fix_validation=str(validation))
write_json(target/'provenance.json',p)
write_json(target/'migration.json',dict(source=str(source),old_run_id=old['run_id'],new_run_id=digest(namespace),
 changed_files=sorted(changed),checkpoint_evaluations=checkpoint['evaluations'],
 checkpoint_sha256=file_hash(source/'checkpoint.json'),cache_files=len(list((target/'cache').glob('*.json'))),
 validation=json.loads(validation.read_text()),note='Output-equivalent histogram shortcut; RNG, scores and budget unchanged.'))
assert file_hash(source/'checkpoint.json')==file_hash(target/'checkpoint.json')
print(json.dumps(json.loads((target/'migration.json').read_text())),flush=True)
