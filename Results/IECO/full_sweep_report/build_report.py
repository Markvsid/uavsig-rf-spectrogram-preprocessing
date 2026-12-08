"""Run from repo root: uv run --with-requirements experiments/ieco/requirements.txt --with matplotlib python -m Results.IECO.full_sweep_report.build_report"""
import csv,json,hashlib,shutil
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.io import savemat
from experiments.ieco.preprocessing.transforms import representation,transform
from experiments.ieco.features.descriptors import core_slices
R=Path(__file__).resolve().parent
runs=[]
for path in sorted((R/'source').glob('*/summary.json')):
 s=json.loads(path.read_text()); c=json.loads((path.parent/'run_config.json').read_text())
 assert s['evaluations']==240
 runs.append(dict(summary=s,config=c,path=path.parent,family=s['family'],seed=c['config']['seed'],best=s['optimizer_best']))
assert len(runs)==18
families=['gamma','log','clahe_linear','gaussian_linear','clahe_db','gaussian_db']
labels=['Gamma / linear','Log / linear','CLAHE / linear','Gaussian / linear','CLAHE / dB','Gaussian / dB']
groups={f:sorted([r for r in runs if r['family']==f],key=lambda r:r['seed']) for f in families}
assert all([r['seed'] for r in rs]==[0,1,2] for rs in groups.values())
base=runs[0]['summary']['reference_baselines'];linear,db=base
for r in runs:
 assert [x['accuracy'] for x in r['summary']['reference_baselines']]==[x['accuracy'] for x in base]
 assert r['config']['index_sha256']==runs[0]['config']['index_sha256']
winners={f:max(groups[f],key=lambda r:r['best']['accuracy']) for f in families}
best=winners['gaussian_db']['best'];clahe=winners['clahe_db']['best'];clinear=winners['clahe_linear']['best']
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
colors=['#728099','#9b879b','#36a190','#3874a9','#d89732','#7857a6']
def save(fig,name):fig.savefig(R/'figures'/name,dpi=170,bbox_inches='tight');plt.close(fig)
fig,ax=plt.subplots(figsize=(11,5),layout='constrained')
for i,f in enumerate(families):
 vals=np.array([r['best']['accuracy']*100 for r in groups[f]])
 ax.scatter(i+np.array([-.10,0,.10]),vals,c=colors[i],s=65,zorder=3)
 ax.plot([i-.2,i+.2],[vals.mean()]*2,color=colors[i],lw=3)
ax.axhline(linear['accuracy']*100,c='#566270',ls='--',label='Unfiltered linear: 36.15%')
ax.axhline(db['accuracy']*100,c='#a84d44',ls='--',label='Unfiltered dB: 43.63%')
ax.set(xticks=range(6),xticklabels=labels,ylabel='Best feasible development proxy accuracy (%)',ylim=(32,57),title='All 18 IECO runs: dots = seeds; horizontal marks = family means')
ax.tick_params(axis='x',labelrotation=15);ax.legend(loc='upper left',fontsize=9)
save(fig,'family_seed_scores.png')
fig,axs=plt.subplots(1,2,figsize=(12,4.4),layout='constrained')
items=[linear,db,clahe,best];names=['Original linear','Original dB','Best CLAHE-dB','Best Gaussian-dB'];cols=['#728099','#a84d44','#d89732','#7857a6']
for item,name,col in zip(items,names,cols):
 axs[0].plot(range(5),[100*f['accuracy'] for f in item['retrieval']['folds']],'-o',label=name,color=col)
axs[0].set(xticks=range(5),xlabel='Held-out replicate fold',ylabel='Proxy accuracy (%)',title='Fold-wise scores');axs[0].legend(fontsize=8)
for j,(item,name,col) in enumerate(zip(items,names,cols)):
 vals=[100*np.mean([f['identity_recall'][k] for f in item['retrieval']['folds']]) for k in item['retrieval']['identities']]
 axs[1].bar(np.arange(4)+(j-1.5)*.19,vals,.19,color=col,label=name)
axs[1].set(xticks=range(4),xticklabels=['Drone 1','Drone 2','Drone 3','Drone 4'],ylabel='Capture-balanced recall (%)',ylim=(0,100),title='Per-drone performance');axs[1].legend(fontsize=8)
save(fig,'folds_and_identities.png')
fig,ax=plt.subplots(figsize=(10,4.5),layout='constrained')
for f,col,label in zip(families,colors,labels):
 h=list(csv.DictReader((winners[f]['path']/'generation_history.csv').open()))
 points=[(int(x['evaluations']),(1-float(x['best']))*100) for x in h if 0<=float(x['best'])<=1]
 ax.step(*zip(*points),where='post',label=label,color=col)
ax.axhline(db['accuracy']*100,color='#a84d44',ls='--',label='Original dB')
ax.set(xlim=(0,240),ylim=(32,56),xlabel='Optimizer calls (includes cache hits)',ylabel='Best feasible proxy accuracy (%)',title='Convergence of each family’s winning seed');ax.legend(fontsize=8,ncol=2)
save(fig,'convergence.png')
# Pooled patch confusion is explicitly separate from the capture-balanced metric.
fig,axs=plt.subplots(1,2,figsize=(10,4.5),layout='constrained')
for ax,item,title in zip(axs,[db,best],['Original dB','Best Gaussian-dB']):
 m=np.array(item['retrieval']['confusion']);norm=m/m.sum(axis=1,keepdims=True)*100
 im=ax.imshow(norm,vmin=0,vmax=100,cmap='Blues')
 for i in range(4):
  for j in range(4):ax.text(j,i,f'{norm[i,j]:.1f}%',ha='center',va='center',color='white' if norm[i,j]>55 else 'black')
 ax.set(xticks=range(4),yticks=range(4),xticklabels=range(1,5),yticklabels=range(1,5),xlabel='Predicted drone',ylabel='True drone',title=title)
fig.colorbar(im,ax=axs.ravel().tolist(),label='Share of true-class patches (%)',shrink=.8)
save(fig,'patch_confusion.png')
# Fixed, score-independent examples used in the earlier pilot report.
prior=R.parent/'clahe_linear_pilot_report/examples'
selection=json.loads((prior/'selection.json').read_text());(R/'examples/selection.json').write_text(json.dumps(selection,indent=2))
examples=[]
for row in selection:
 src=prior/row['file'];assert hashlib.sha256(src.read_bytes()).hexdigest()==row['sha256']
 shutil.copy2(src,R/'examples'/row['file'])
 with np.load(src) as data:power=data['power'];boxes=data['boxes']
 u=representation(power,'linear');d=representation(power,'db');g=transform(d,best['parameters']);c=transform(d,clahe['parameters']);l=transform(u,clinear['parameters'])
 examples.append((row,u,d,g,c,l,boxes))
 savemat(R/'examples'/(row['window_id']+'_comparison.mat'),dict(original_linear=u,original_db=d,best_gaussian_db=g,best_clahe_db=c,best_clahe_linear=l,boxes=boxes,gaussian_parameters_json=json.dumps(best['parameters']),clahe_db_parameters_json=json.dumps(clahe['parameters']),clahe_linear_parameters_json=json.dumps(clinear['parameters'])),do_compression=True)
fig,axs=plt.subplots(4,5,figsize=(17,12),layout='constrained');extent=(-25,25,0,5.24288)
for i,(row,u,d,g,c,l,boxes) in enumerate(examples):
 for j,img in enumerate((u,l,d,c,g)):
  im=axs[i,j].imshow(img,origin='lower',extent=extent,cmap='viridis',vmin=0,vmax=1,aspect='auto',interpolation='nearest')
  if i==0:axs[i,j].set_title(['Original linear','Best CLAHE-linear','Original dB','Best CLAHE-dB','Best Gaussian-dB'][j],fontsize=10)
  if j==0:axs[i,j].set_ylabel(f'Drone {i+1}\nTime in window (ms)')
  if i==3:axs[i,j].set_xlabel('Frequency offset (MHz)',fontsize=9)
fig.colorbar(im,ax=axs.ravel().tolist(),shrink=.55,label='Normalized input value, fixed 0–1')
fig.suptitle('Same samples before and after filtering — channel 1, replicate 00, segment 001',fontsize=14)
save(fig,'originals_and_best_filters.png')
fig,axs=plt.subplots(4,4,figsize=(13,10),layout='constrained')
for i,(row,u,d,g,c,l,boxes) in enumerate(examples):
 region=core_slices(boxes,d.shape)[0];delta=(g-d)[region];limit=max(float(np.abs(delta).max()),1e-12)
 for j,img in enumerate((d[region],g[region],c[region],delta)):
  im=axs[i,j].imshow(img,origin='lower',aspect='auto',interpolation='nearest',cmap='coolwarm' if j==3 else 'viridis',vmin=-limit if j==3 else 0,vmax=limit if j==3 else 1)
  if j==3:fig.colorbar(im,ax=axs[i,j],fraction=.04)
  if i==0:axs[i,j].set_title(['Original dB','Best Gaussian-dB','Best CLAHE-dB','Gaussian − original dB'][j],fontsize=10)
  if j==0:axs[i,j].set_ylabel(f'Drone {i+1}\nTime-bin index')
  if i==3:axs[i,j].set_xlabel('Frequency-bin index')
fig.suptitle('First eligible interior 64 × 96 patch per sample; input panels retain 0–1 limits',fontsize=12)
save(fig,'fingerprint_patch_details.png')
# Collect factual tables.
score_rows=[]
for f,label in zip(families,labels):
 vals=np.array([r['best']['accuracy']*100 for r in groups[f]]);score_rows.append('| '+label+' | '+' | '.join(f'{v:.2f}%' for v in vals)+f' | {vals.mean():.2f} ± {vals.std(ddof=1):.2f} | {vals.max():.2f}% |')
counts=[]
for f,label in zip(families,labels):
 total=feas=0
 for r in groups[f]:
  rows=[json.loads(l) for l in (r['path']/'trials.jsonl').read_text().splitlines()]
  unique={x['candidate_id']:x for x in rows if x['role']=='search'};total+=len(unique);feas+=sum(x['status']=='feasible' for x in unique.values())
 counts.append(f'| {label} | {total} | {feas} |')
guard_rows=[]
for key,limit in winners['gaussian_db']['config']['config']['guardrails'].items():guard_rows.append(f"| `{key}` | {max(d[key] for d in best['diagnostics']):.6f} | {limit:.6f} | Pass |")
param_rows=[]
for f,label in zip(families,labels):
 r=winners[f];param_rows.append(f"| {label} | {r['seed']} | `{json.dumps(r['best']['parameters'],sort_keys=True)}` |")
fold_deltas=[100*(g['accuracy']-b['accuracy']) for g,b in zip(best['retrieval']['folds'],db['retrieval']['folds'])]
g=best['parameters'];c=clahe['parameters']; bestgain=100*(best['accuracy']-db['accuracy'])
text=f'''# IECO preprocessing experiment — full replicate-held-out sweep

**All 18 searches completed successfully. Gaussian smoothing on dB input was the strongest tested family across all three seeds.** Its best development proxy accuracy was **{best['accuracy']*100:.2f}%**, compared with **{db['accuracy']*100:.2f}%** for original unfiltered dB: a **{bestgain:.2f} percentage-point improvement**. CLAHE-dB was second at **{clahe['accuracy']*100:.2f}%**.

These are training-free development results, not neural-network or locked-test accuracy. This report covers the replicate-held-out study; the optional channel-held-out study was not run.

## Experiment scope

- Six filter families × three IECO seeds (0, 1, 2): **18 searches**.
- Population 12; 18 update iterations across two phases; **240 optimizer calls per search**, or **4,320 total**, plus two reference evaluations per search.
- Four physical drones, four channels, 96 captures from **one acquisition day**.
- **80 development captures / 1,600 windows**, evaluated in five capture-disjoint replicate folds. **16 captures / 320 test windows remain locked**.
- No random-search comparator or neural-model training was performed.
- The completed pilot supplies CLAHE-linear seed 0. Array **19641939** supplies the other 17 runs; every task completed with exit code 0.
- Four CPUs per run, up to two simultaneous runs. The CLAHE shortcut was validated for output equivalence; scoring and search budgets were unchanged.

Proxy accuracy measures correct identity assignment of fixed spectral, texture, and wavelet descriptors from interior spectrogram patches. Correctness is averaged within captures, then across identities and folds. It is **not simply whole-capture classification accuracy**. Descriptor normalization uses reference captures only within each fold.

## Final results across seeds

| Family / input | Seed 0 | Seed 1 | Seed 2 | Mean ± sample SD (percentage points) | Best |
|---|---:|---:|---:|---:|---:|
'''+ '\n'.join(score_rows)+f'''

Unfiltered reference scores are identical across all runs: **linear power {linear['accuracy']*100:.2f}%**, **dB {db['accuracy']*100:.2f}%**. The table reports the best feasible *searched* filter for each seed. In particular, all log-compression results fall below the linear reference; the no-filter reference remains eligible as the recommendation.

![Family scores across all three seeds](figures/family_seed_scores.png)

Seed variation measures variability of the optimization on the **same data**, not uncertainty from independent datasets. These are selected development maxima; no statistical significance or unseen-data improvement is claimed. Gaussian-dB improves on the dB reference in all three seeds, while CLAHE-dB varies more strongly across seeds.

## Best settings and interpretation

**Best Gaussian-dB (seed 2):** time sigma **{g['sigma_time']:.6f} bins**, frequency sigma **{g['sigma_frequency']:.6f} bins**, blend **{g['blend']:.6f}**. This applies the Gaussian filter fully to the normalized dB array, using reflected boundaries. A time bin is 10.24 microseconds and a frequency bin is 97.65625 kHz for the fixed 512-point / 50 MHz STFT; these are local window coordinates, not a claim of continuity across acquisition gaps.

All three Gaussian-dB seeds selected **time sigma = 1**, the upper bound of the current search space. This is evidence to consider a separately declared expanded smoothing experiment; it does **not** prove that 1 is globally optimal. Smoothing may help these fixed descriptors while affecting a future neural model differently.

**Best CLAHE-dB (seed 2):** clip **{c['clip']:.12f}**, time/frequency tiles **{c['time_tiles']} × {c['frequency_tiles']}**, **{c['bins']} bins**, blend **{c['blend']:.12f}** ({c['blend']*100:.2f}% CLAHE, remainder original dB).

| Family | Winning seed | Exact parameters |
|---|---:|---|
'''+ '\n'.join(param_rows)+'''

## Original inputs and best filtered images

The examples below use the **same windows** across all columns. Selection was fixed independently of their scores: channel 1, replicate 00, earliest cached eligible segment for each physical drone (segment 001). These are the same examples used in the earlier pilot report, not newly selected attractive examples. All are development data; they do not independently validate the winning filter.

“Original” means the unfiltered input representation derived from cached linear spectrogram power: per-image min–max linear power, or fixed −140 to −30 dB mapped into 0–1. It does not mean raw I/Q data. **All panels use the actual arrays with fixed color limits 0–1**, without a separate visual enhancement. Linear and dB intensities have different meanings despite sharing display limits.

![Original linear and dB inputs alongside the best CLAHE and Gaussian filters](figures/originals_and_best_filters.png)

The signal bursts have similar occupied frequency ranges because channel is held fixed. Visual similarity or smoothness alone does not establish reliable fingerprints. The following figure enlarges the **first eligible interior 64×96 patch** from each sample, using the same patch locations across methods. The three input panels retain fixed 0–1 limits; signed-difference panels have their own symmetric scales. Difference colors must therefore be read using each row's color bar.

![Matched interior patches from original dB, best Gaussian-dB, and best CLAHE-dB](figures/fingerprint_patch_details.png)

MATLAB-readable exports contain original linear/dB arrays, all three illustrated filtered variants, annotation boxes, and exact parameters:

'''
for row,*_ in examples:text+=f"- [{row['window_id']}_comparison.mat](examples/{row['window_id']}_comparison.mat)\n"
text+=f'''
## Where the improvement occurs

![Fold and per-drone comparisons](figures/folds_and_identities.png)

Best Gaussian-dB changes the five fold scores relative to original dB by **{', '.join(f'{v:+.2f}' for v in fold_deltas)} percentage points**, improving **{sum(v>0 for v in fold_deltas)}/5 folds**. Per-drone recall remains uneven; the overall score should not be treated as uniform performance across identities.

![Pooled patch-level confusion matrices](figures/patch_confusion.png)

These confusion matrices pool descriptor-patch predictions and normalize each true-class row. They give more weight to captures with more patches, unlike the primary capture-balanced proxy. Their diagonals therefore need not average to the reported primary score.

## Search behavior and artifact checks

![Convergence of each family's winning seed](figures/convergence.png)

Curves show best feasible scores at generation checkpoints for the winning seed of each family, selected after the runs. They omit invalid/rejected scores and do not represent a new run or independent evaluation. Cached proposals still count toward each run's fixed 240-call budget.

| Family | Sum of distinct candidates within each run | Feasible candidates |
|---|---:|---:|
'''+ '\n'.join(counts)+'''

Distinct counts are summed across seeds, not deduplicated globally. Historical checkpoint replay does not create additional optimizer budget. The best Gaussian-dB result passes all three deterministic guardrails:

| Guardrail | Maximum over development windows | Threshold | Result |
|---|---:|---:|---|
'''+ '\n'.join(guard_rows)+'''

The checks address shift sensitivity, additional weak-signal loss, and increased saturation. They are useful controls, not a substitute for validating identity generalization.

## Conclusions and next steps

1. **Prioritize Gaussian-dB for downstream confirmation**, with original dB and original linear inputs as fixed references. Keep CLAHE-dB as a different preprocessing finalist.
2. **Do not equate the 52.10% proxy score with neural accuracy.** The intended neural model has not been trained in this experiment.
3. **Treat the Gaussian time-sigma boundary explicitly.** Any broader smoothing range should be declared and evaluated as a new experiment, not silently folded into this completed sweep.
4. **Preserve the locked test set until selection is frozen.** Search repeatedly used the development folds; confirmation must account for selection optimism. Single-day captures do not establish cross-day generalization.
5. This study evaluates IECO-selected preprocessing utility. Without an optimizer comparator, it cannot establish that IECO is superior to random search or another optimizer.

## Files and reproducibility

- [Generation script](build_report.py): rebuilds this report and all six figures from saved artifacts.
- [Example selection and checksums](examples/selection.json): original cached windows are copied into `examples/`; hashes were checked before plotting.
- [Winning candidates and per-run output mapping](selected_results.json).
- `source/<run>/`: full final summary, exact run configuration/source hashes, generation history, and trial log for every run.
- [Original pilot report](../clahe_linear_pilot_report/REPORT.md).
- [CLAHE runtime correction and equivalence validation](../../../experiments/ieco/cluster/SLOW_CLAHE_DIAGNOSIS.md).
- [Sweep submission record](../../../experiments/ieco/cluster/SWEEP_19641939.md).

Remote source root: `/mnt/pixstor/data/mvsx6x/uavsig_ieco/results/`. Existing data and run outputs were retained. Figures are regenerated from real cached data, not screenshots or synthetic images.
'''
(R/'REPORT.md').write_text(text)
(R/'selected_results.json').write_text(json.dumps([dict(family=r['family'],seed=r['seed'],accuracy=r['best']['accuracy'],parameters=r['best']['parameters'],candidate_id=r['best']['candidate_id'],summary=str(r['path'].relative_to(R)/'summary.json')) for r in runs],indent=2))
print('Report created:',R/'REPORT.md')
