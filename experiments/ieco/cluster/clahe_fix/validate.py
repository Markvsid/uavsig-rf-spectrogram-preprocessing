"""Real-data equivalence and timing, before checkpoint migration."""
import json,time
from pathlib import Path
from types import FunctionType
import numpy as np
from skimage.exposure import equalize_adapthist as original_clahe
from experiments.ieco.common import canonical,write_json
from experiments.ieco.data.dataset import load_dataset
from experiments.ieco.preprocessing.transforms import representation,transform
from experiments.ieco.objectives.diagnostics import measure
from experiments.ieco.objectives.evaluate import Evaluator
from experiments.ieco.cluster.benchmark import scientific_result
ROOT=Path('/mnt/pixstor/data/mvsx6x/uavsig_ieco')
OUT=ROOT/'results/clahe_fix_validation_v1'
OUT.mkdir(exist_ok=False)
old_transform=FunctionType(transform.__code__,dict(transform.__globals__,equalize_adapthist=original_clahe))
old_measure=FunctionType(measure.__code__,dict(measure.__globals__,transform=old_transform))
_,rows=load_dataset(ROOT/'cache/pilot_v4/index_smoke.json')
selected={}
for row in rows: selected.setdefault(row['transmitter_id'],row)
config=json.loads((ROOT/'pilot_config.json').read_text())
report={'tests':[]}
cases=[(.0012582150476937995,8,16,512),(.001,16,16,256),(.001,4,4,2048),
       (.005477225575051661,8,8,1024),(.03,4,16,256),(.03,16,4,2048)]
for domain in ('linear','db'):
 for clip,tt,ft,bins in cases:
  p=dict(family='clahe_'+domain,domain=domain,clip=clip,time_tiles=tt,frequency_tiles=ft,bins=bins,blend=.5)
  for row in selected.values():
   u=representation(row['power'],domain)
   t=time.perf_counter();before=old_transform(u,p); d_before=old_measure(u,before,row['boxes'],p,config['offsets']);original=time.perf_counter()-t
   t=time.perf_counter();after=transform(u,p);d_after=measure(u,after,row['boxes'],p,config['offsets']);optimized=time.perf_counter()-t
   np.testing.assert_array_equal(before,after)
   assert canonical(d_before)==canonical(d_after)
   report['tests'].append(dict(parameters=p,window_id=row['window_id'],original_seconds=original,optimized_seconds=optimized))
  write_json(OUT/'real_image_checks.json',report)
  print('Image and shift diagnostics exact:',p,flush=True)
# Full development result comparison with a completed original candidate.
source=ROOT/'results/replicate_parallel_v1_clahe_linear_ieco_seed0'
candidates=[json.loads(p.read_text()) for p in (source/'cache').glob('*.json')]
old=min((r for r in candidates if r['parameters']['family']=='clahe_linear' and r['status']=='feasible'),key=lambda r:r['fitness'])
_,rows=load_dataset(ROOT/'cache/pilot_v4/index.json')
e=Evaluator(rows,config,OUT/'full_evaluation',workers=4)
try: new=e.compute(old['parameters'])
finally: e.close()
expected={k:v for k,v in old.items() if k not in ('parameters','candidate_id')}
assert canonical(scientific_result(new))==canonical(scientific_result(expected))
write_json(OUT/'COMPLETE.json',dict(equivalent=True,image_checks=len(report['tests']),full_windows=len(rows),candidate_id=old['candidate_id']))
print('All real-data validation PASSED',flush=True)
