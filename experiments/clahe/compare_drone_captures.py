"""Compare CLAHE between two drone captures after removing box-position confounds."""
import csv
import hashlib
import itertools
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from scipy.io import loadmat
from scipy.ndimage import binary_dilation, binary_erosion, gaussian_filter
from scipy.spatial.distance import jensenshannon
from skimage.feature import graycoprops
from skimage.metrics import structural_similarity
from skimage.exposure import equalize_adapthist

PROJECT=Path(__file__).resolve().parents[2]
ROOTS=[PROJECT/'Results/CLAHE/segment_001',PROJECT/'Results/CLAHE/drone_3000_02/segment_001']
OUT=PROJECT/'Results/CLAHE/drone_comparison'
OUT.mkdir(exist_ok=True)


def csv_write(path,rows):
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def histogram(values,bins=64):
    h=np.histogram(values,bins=bins,range=(0,1))[0].astype(float)
    return h/h.sum()


def cooccurrence(patch,axis,levels=32):
    q=np.minimum((patch*levels).astype(int),levels-1)
    a,b=(q[:,:-1],q[:,1:]) if axis==1 else (q[:-1,:],q[1:,:])
    counts=np.bincount((a*levels+b).ravel(),minlength=levels**2).reshape(levels,levels)
    p=(counts+counts.T).astype(float);return p/p.sum()


def js(a,b):
    return float(jensenshannon(a.ravel(),b.ravel(),base=2))


def descriptors(patch):
    hist=histogram(patch,256);p=hist[hist>0]
    f=dict(mean=float(patch.mean()),std=float(patch.std()),entropy_bits=float(-sum(p*np.log2(p))),
           near_ceiling_pct=float(100*np.mean(patch>=.99)),near_floor_pct=float(100*np.mean(patch<=.01)))
    for name,axis in [('frequency',1),('time',0)]:
        glcm=cooccurrence(patch,axis)[:,:,None,None]
        for prop in ('contrast','homogeneity','energy','correlation'):
            f[name+'_'+prop]=float(graycoprops(glcm,prop)[0,0])/(31**2 if prop=='contrast' else 1)
    return f


def ratio(a,b):return float(a/b) if b>1e-15 else None


loaded={};regions={};geometry=[];sources=[]
for domain,sub in [('linear',Path()),('db',Path('db_visualization'))]:
    for label,root in zip(['A','B'],ROOTS):
        folder=root/sub/'drone/data'
        src=loadmat(folder/'input.mat',squeeze_me=True);data=loadmat(folder/'processed.mat',squeeze_me=True)
        x,y=np.meshgrid(src['frequencyMHz'],src['timeMs']);union=np.zeros((512,512),bool)
        ranges=[]
        for number,(left,top,w,h) in enumerate(src['boxes'].reshape(-1,4),1):
            mask=(x>=left)&(x<=left+w)&(y>=top)&(y<=top+h);union|=mask
            interior=binary_erosion(mask,iterations=2);r,c=np.nonzero(interior)
            ranges.append((int(r.min()),int(r.max()+1),int(c.min()),int(c.max()+1)))
            if domain=='linear':geometry.append(dict(capture=label,source_file=Path(str(src['sourceFile'])).name,
                event=number,center_MHz=float(left+w/2),bandwidth_MHz=float(w),start_ms=float(top),
                end_ms=float(top+h),interior_height=int(r.max()-r.min()+1),interior_width=int(c.max()-c.min()+1)))
        regions[label,domain]=(ranges,~binary_dilation(union,iterations=5),binary_erosion(union,iterations=3))
        loaded[label,domain]=(src,data)
        sources.append(dict(capture=label,domain=domain,processed_path=str((folder/'processed.mat').relative_to(PROJECT)),
                            sha256=hashlib.sha256((folder/'processed.mat').read_bytes()).hexdigest()))

# Equal native-resolution patches: no resizing, no whitening, no post-CLAHE
# per-patch normalization. Thus differences in contrast remain measurable.
height=min(64,min(r1-r0 for ranges,_,_ in regions.values() for r0,r1,c0,c1 in ranges))
width=min(96,min(c1-c0 for ranges,_,_ in regions.values() for r0,r1,c0,c1 in ranges))
height-=height%2;width-=width%2
patch_slices={}
for key,(ranges,_,_) in regions.items():
    patch_slices[key]=[]
    for r0,r1,c0,c1 in ranges:
        top=(r0+r1-height)//2;left=(c0+c1-width)//2
        patch_slices[key].append((slice(top,top+height),slice(left,left+width)))

rows=[];events=[];plot_data={};placement_patches={}
B_to_A_frequency_shift=int(round((geometry[0]['center_MHz']-geometry[2]['center_MHz'])/.09765625))
for domain in ('linear','db'):
    names=[str(x) for x in loaded['A',domain][1]['names']]
    assert names==[str(x) for x in loaded['B',domain][1]['names']]
    for i,name in enumerate(names):
        patches={};hists={};glcms={};stats={};fidelities={};background_hists={};background_gain={}
        for label in ('A','B'):
            src,data=loaded[label,domain];image=data['images'][:,:,i].astype(float)
            baseline=data['images'][:,:,0].astype(float)
            patches[label]=[image[s] for s in patch_slices[label,domain]]
            baselines=[baseline[s] for s in patch_slices[label,domain]]
            hists[label]=[histogram(p) for p in patches[label]]
            glcms[label]={axis:[cooccurrence(p,axis) for p in patches[label]] for axis in [0,1]}
            stats[label]=[descriptors(p) for p in patches[label]]
            fidelities[label]=[float(structural_similarity(a,b,data_range=1,win_size=7)) for a,b in zip(baselines,patches[label])]
            bg=regions[label,domain][1]
            background_hists[label]=histogram(image[bg])
            residual=image-gaussian_filter(image,1,mode='reflect')
            residual_base=baseline-gaussian_filter(baseline,1,mode='reflect')
            background_gain[label]=ratio(np.sqrt(np.mean(residual[bg]**2)),np.sqrt(np.mean(residual_base[bg]**2)))
            for j,(features,similarity) in enumerate(zip(stats[label],fidelities[label]),1):
                s=patch_slices[label,domain][j-1]
                events.append(dict(domain=domain,variant=name,capture=label,event=j,height_px=height,width_px=width,
                                   top_row_0based=s[0].start,left_col_0based=s[1].start,
                                   baseline_ssim=similarity,**features))
        row=dict(domain=domain,variant=name,height_px=height,width_px=width,
                 between_intensity_js_mean=float(np.mean([js(a,b) for a,b in itertools.product(hists['A'],hists['B'])])),
                 within_A_intensity_js=js(*hists['A']),within_B_intensity_js=js(*hists['B']),
                 between_background_js=js(background_hists['A'],background_hists['B']),
                 A_background_highpass_gain=background_gain['A'],B_background_highpass_gain=background_gain['B'],
                 A_baseline_ssim=float(np.mean(fidelities['A'])),B_baseline_ssim=float(np.mean(fidelities['B'])),
                 A_entropy_bits=float(np.mean([d['entropy_bits'] for d in stats['A']])),
                 B_entropy_bits=float(np.mean([d['entropy_bits'] for d in stats['B']])))
        for axis,direction in [(1,'frequency'),(0,'time')]:
            between=[js(a,b) for a,b in itertools.product(glcms['A'][axis],glcms['B'][axis])]
            within=[js(*glcms[label][axis]) for label in ('A','B')]
            row[f'between_{direction}_glcm_js']=float(np.mean(between))
            row[f'within_{direction}_glcm_js']=float(np.mean(within))
            row[f'{direction}_between_within_ratio']=ratio(np.mean(between),np.mean(within))
        # Placement control: translate B to A's frequency location, apply
        # the identical CLAHE, then undo the translation. Contents, labels
        # and crop pixels are identical before CLAHE; only tile placement
        # relative to the original image changes.
        b_base=loaded['B',domain][1]['images'][:,:,0]
        shifted=np.roll(b_base,B_to_A_frequency_shift,axis=1)
        if i==0:
            controlled=np.roll(shifted,-B_to_A_frequency_shift,axis=1)
        else:
            tiles=int(name[6:8]);clip=float(name.split('clip_')[1].replace('p','.'))
            # Check that the implementation reproduces the saved output.
            reproduced=equalize_adapthist(b_base,kernel_size=(512//tiles,512//tiles),clip_limit=clip,nbins=256).astype(np.float32)
            assert np.array_equal(reproduced,loaded['B',domain][1]['images'][:,:,i])
            controlled=np.roll(equalize_adapthist(shifted,kernel_size=(512//tiles,512//tiles),
                               clip_limit=clip,nbins=256),-B_to_A_frequency_shift,axis=1)
        controlled_patches=[controlled[s] for s in patch_slices['B',domain]]
        placement_patches[domain,name]=controlled_patches
        placement_change=[];recentered_between=[];recentered_within=[]
        for axis in [0,1]:
            control_glcm=[cooccurrence(p,axis) for p in controlled_patches]
            placement_change.extend(js(a,b) for a,b in zip(glcms['B'][axis],control_glcm))
            recentered_between.extend(js(a,b) for a,b in itertools.product(glcms['A'][axis],control_glcm))
            recentered_within.extend([js(*glcms['A'][axis]),js(*control_glcm)])
        row['B_recenter_shift_bins']=B_to_A_frequency_shift
        row['B_placement_change_glcm_js']=float(np.mean(placement_change))
        row['recentered_between_glcm_js']=float(np.mean(recentered_between))
        row['recentered_within_glcm_js']=float(np.mean(recentered_within))
        row['recentered_between_within_ratio']=ratio(np.mean(recentered_between),np.mean(recentered_within))
        row['B_placement_control_ssim']=float(np.mean([structural_similarity(a,b,data_range=1,win_size=7)
                                                     for a,b in zip(patches['B'],controlled_patches)]))
        rows.append(row);plot_data[domain,name]=(patches,stats)
    baseline=next(r for r in rows if r['domain']==domain and r['variant']=='baseline')
    for row in [r for r in rows if r['domain']==domain]:
        for metric in ['between_intensity_js_mean','between_frequency_glcm_js','between_time_glcm_js']:
            row[metric+'_gain']=ratio(row[metric],baseline[metric])
        row['mean_between_glcm_js']=(row['between_frequency_glcm_js']+row['between_time_glcm_js'])/2
        row['mean_within_glcm_js']=(row['within_frequency_glcm_js']+row['within_time_glcm_js'])/2
        row['between_within_glcm_ratio']=ratio(row['mean_between_glcm_js'],row['mean_within_glcm_js'])

csv_write(OUT/'setting_comparison.csv',rows)
csv_write(OUT/'aligned_burst_descriptors.csv',events)
(OUT/'geometry.json').write_text(json.dumps(geometry,indent=2)+'\n')
(OUT/'provenance.json').write_text(json.dumps(dict(sources=sources,patch_height=height,patch_width=width,
    time_resolution_us=10.24,frequency_resolution_kHz=97.65625,
    histogram_bins=64,glcm_levels=32,glcm_distances_pixels=1,
    B_to_A_frequency_shift_bins=B_to_A_frequency_shift,
    notes='Two bursts per capture. Central native-resolution equal-size crops; no image resizing or extra intensity normalization. '
          'Between distances average all four A-B burst pairs; within averages the A-A and B-B burst pairs. '
          'Jensen-Shannon DISTANCE (square root of divergence), base 2. Descriptive only; no identity classification.'),indent=2)+'\n')

fig,axes=plt.subplots(2,3,figsize=(17,9),constrained_layout=True)
for domain,axs in zip(['linear','db'],axes):
    group=[r for r in rows if r['domain']==domain]
    labels=['baseline' if r['variant']=='baseline' else r['variant'][6:11]+'/'+r['variant'].split('clip_')[1].replace('p','.') for r in group]
    for ax,keys,title in [(axs[0],['mean_between_glcm_js','mean_within_glcm_js'],'Texture distance between captures vs between bursts'),
                          (axs[1],['A_baseline_ssim','B_baseline_ssim'],'Preservation of original burst appearance'),
                          (axs[2],['A_background_highpass_gain','B_background_highpass_gain'],'Fine background variation amplification')]:
        for key,label,color in zip(keys,['between captures','within capture'] if ax is axs[0] else ['capture A','capture B'],['#0072B2','#D55E00']):
            ax.plot(range(10),[r[key] for r in group],'o-',label=label,color=color)
        ax.set_xticks(range(10),labels,rotation=60,ha='right',fontsize=8);ax.grid(alpha=.2)
        ax.set_title(domain+': '+title,fontsize=11);ax.legend(fontsize=9)
fig.suptitle('Drone capture comparison: position removed with 64x96 native-resolution burst crops',fontsize=15)
fig.savefig(OUT/'comparison_metrics.png',dpi=160);plt.close(fig)

fig,axes=plt.subplots(2,2,figsize=(14,9),constrained_layout=True)
for domain,axs in zip(['linear','db'],axes):
    group=[r for r in rows if r['domain']==domain]
    labels=['baseline' if r['variant']=='baseline' else r['variant'][6:11]+'/'+r['variant'].split('clip_')[1].replace('p','.') for r in group]
    axs[0].plot(range(10),[r['between_within_glcm_ratio'] for r in group],'o-',label='original positions',color='#0072B2')
    axs[0].plot(range(10),[r['recentered_between_within_ratio'] for r in group],'o-',label='B frequency position aligned before CLAHE',color='#D55E00')
    axs[0].axhline(1,color='gray',linestyle='--',linewidth=.8)
    axs[0].set_title(domain+': between-capture / within-capture texture distance')
    axs[1].plot(range(10),[r['B_placement_change_glcm_js'] for r in group],'o-',color='#6B3FA0')
    axs[1].set_title(domain+': change in SAME capture B caused by tile placement')
    for ax in axs:
        ax.set_xticks(range(10),labels,rotation=60,ha='right',fontsize=8);ax.grid(alpha=.2)
    axs[0].legend(fontsize=8);axs[1].set_ylabel('Jensen-Shannon texture distance')
fig.suptitle('Placement control: move the image, apply CLAHE, undo the move; same source pixels',fontsize=14)
fig.savefig(OUT/'tile_placement_control.png',dpi=170);plt.close(fig)

domain,name='db','tiles_08x08_clip_0p005'
fig,axes=plt.subplots(1,4,figsize=(15,3.8),constrained_layout=True)
examples=[('B unprocessed dB',plot_data['db','baseline'][0]['B'][0]),
          ('A filtered at original position',plot_data[domain,name][0]['A'][0]),
          ('B filtered at original position',plot_data[domain,name][0]['B'][0]),
          ('B filtered after frequency-placement control',placement_patches[domain,name][0])]
for ax,(title,patch) in zip(axes,examples):
    im=ax.imshow(patch,vmin=0,vmax=1,cmap='viridis',interpolation='nearest',aspect='auto')
    ax.set_title(title,fontsize=10);ax.set_xlabel('Relative frequency bin');ax.set_ylabel('Relative time frame')
fig.colorbar(im,ax=axes,shrink=.8,label='Normalized intensity')
fig.suptitle('dB / 8x8 / clip 0.005: apparent A-B separation depends on image placement',fontsize=13)
fig.savefig(OUT/'placement_artifact_example.png',dpi=170);plt.close(fig)

selected=[('linear','baseline'),('linear','tiles_16x16_clip_0p005'),('linear','tiles_04x04_clip_0p030'),
          ('db','baseline'),('db','tiles_04x04_clip_0p005'),('db','tiles_08x08_clip_0p005')]
fig,axes=plt.subplots(len(selected),4,figsize=(15,17),constrained_layout=True)
for axs,(domain,name) in zip(axes,selected):
    patches,_=plot_data[domain,name]
    title='baseline' if name=='baseline' else name.replace('tiles_','').replace('_clip_',' / ').replace('p','.')
    for ax,label in zip(axs[:2],['A','B']):
        ax.imshow(patches[label][0],vmin=0,vmax=1,cmap='viridis',aspect='auto',interpolation='nearest')
        ax.set_title(f'{domain} {title}: capture {label}',fontsize=10)
        ax.set_xlabel('Relative frequency bin');ax.set_ylabel('Relative time frame')
    for label,color in [('A','#0072B2'),('B','#D55E00')]:
        samples=patches[label]
        hist=np.mean([histogram(p) for p in samples],axis=0)
        axs[2].plot((np.arange(64)+.5)/64,hist,label=label,color=color)
        profiles=np.array([p.mean(axis=0) for p in samples])
        x=(np.arange(width)-(width-1)/2)*.09765625
        axs[3].plot(x,profiles.mean(axis=0),label=label,color=color)
        axs[3].fill_between(x,profiles.min(axis=0),profiles.max(axis=0),color=color,alpha=.13)
    axs[2].set_title('Burst intensity distribution (2 bursts)',fontsize=10)
    axs[2].set_xlabel('Normalized intensity');axs[2].set_ylabel('Bin probability');axs[2].legend(fontsize=8)
    axs[3].set_title('Centered in-channel spectral profile',fontsize=10)
    axs[3].set_xlabel('Frequency offset from crop center (MHz)');axs[3].set_ylabel('Mean intensity');axs[3].legend(fontsize=8)
    for ax in axs[2:]:ax.grid(alpha=.2)
fig.suptitle('Comparing transmission interiors: A = drone_2000_02; B = drone_3000_02\nEach image is the first burst core; histogram/profile use both burst cores. Same [0,1] color limits.',fontsize=14)
fig.savefig(OUT/'aligned_texture_comparison.png',dpi=150);plt.close(fig)

report=['# Comparison of the two drone captures\n',
 'A = drone_2000_02.mat; B = drone_3000_02.mat. Compared all nine matched CLAHE settings plus baseline in both linear and dB input domains.\n',
 '## Main findings\n',
 '**The largest apparent CLAHE separation is not the most trustworthy.** dB / 8x8 / clip 0.005 gives a between-capture versus within-capture texture-distance ratio of 6.70, but the ratio falls to 1.29 when B is repositioned to A\x27s frequency location before filtering. No underlying image values are changed before CLAHE. This diagnoses strong tile-position dependence.\n',
 '**Linear / 16x16 / clip 0.005 is the most defensible mild enhancement to investigate from these samples:** core SSIM is about 0.964 for both captures; the texture-distance ratio is 1.11 at original positions and 1.13 in the placement control. This is a small descriptive gain over the linear baseline ratio of 1.00, not evidence of identity discrimination. Linear histogram quantization loss remains a limitation.\n',
 '**The unprocessed dB baseline already exposes differences without adding tile-position effects:** its between/within ratio is 1.54. None of the tested dB CLAHE settings exceeds that ratio after the placement control. dB / 16x16 / 0.005 is a gentle alternative (core SSIM about 0.983 in both captures) but does not improve this separation diagnostic.\n',
 'Linear / 4x4 / 0.03 appears to give strong capture separation (ratio 1.55), but this falls to 1.11 in the placement control, while core SSIM changes to 0.406 in A and 0.648 in B. It is less convincing than the milder setting. Linear / 16x16 / 0.01 was previously a useful detection/edge candidate, but has no clear advantage in the present cross-capture texture comparison (ratio about 1.00). The screening objective matters.\n',
 '## Removing the obvious differences\n',
 f'The captures occupy different channels: approximately {geometry[0]["center_MHz"]:.3f} and {geometry[2]["center_MHz"]:.3f} MHz. Burst timing and observed duration also differ. These alone can dominate whole-image comparisons. They are not established hardware fingerprints.\n',
 f'To compare interior texture, extracted a central {height}x{width} pixel patch from each of two annotated transmissions per capture, after excluding a two-pixel boundary. Patches retain native 10.24 us and 97.65625 kHz spacing; there is no resizing, extra intensity normalization, or artificial alignment of random payload pixels. Each patch covers {height*.01024:.5f} ms by {width*.09765625:.3f} MHz. One partial burst in each capture still contributes a core: these are interior comparisons, not complete-packet comparisons.\n',
 '## What the measurements mean\n',
 '- Intensity JS distance compares fixed 64-bin [0,1] histograms. It is unaffected by absolute time/frequency position.\n'
 '- GLCM JS distance compares normalized symmetric 32-level adjacent-pixel co-occurrence distributions along time and frequency. It measures differences in local intensity-pair statistics.\n'
 '- Between-capture distance averages all four A-B burst pairings. Within-capture distance averages the one A-A and one B-B pairing. Mean GLCM distances average the two directions equally.\n'
 '- Between/within ratio >1 means these captures differ more than their two bursts differ internally under that descriptor. It is not a statistical effect size, classifier accuracy or identity-generalization result.\n'
 '- Baseline SSIM measures transformation of each burst core relative to its same-domain original. Lower values can reflect intended contrast change as well as texture change.\n'
 '- Background highpass gain measures RMS(image-Gaussian(image,sigma=1px)) in a guarded background mask relative to the same-domain baseline. Near-zero gain in the linear sweep accompanies quantization collapse.\n',
 '## All matched settings\n']
for domain in ['linear','db']:
    report.append(f'### {domain}\n\n| Setting | Between texture JS | Within texture JS | Between/within | A core SSIM | B core SSIM | A bg gain | B bg gain |\n|---|---:|---:|---:|---:|---:|---:|---:|')
    for r in [r for r in rows if r['domain']==domain]:
        name=r['variant'].replace('tiles_','').replace('_clip_',' / ').replace('p','.')
        keys=['mean_between_glcm_js','mean_within_glcm_js','between_within_glcm_ratio','A_baseline_ssim','B_baseline_ssim','A_background_highpass_gain','B_background_highpass_gain']
        report.append('| '+name+' | '+' | '.join('n.a.' if r[k] is None else f'{r[k]:.4f}' for k in keys)+' |')
    report.append('')
report.extend(['## Limits\n',
 'Only two short bursts from each of two recordings are represented. Different RF channels, receiver propagation, payload content, and burst position may cause the measured texture differences. CLAHE is spatially adaptive: a center crop of its full-image output retains dependence on tile placement and surrounding occupancy even after crop alignment. Extra apparent separation can therefore be an artifact. None of these comparisons isolates transmitter identity.\n',
 'A useful next check would compare multiple captures of each known identity across the same and different channels, keeping captures separated across data partitions. A filter is promising if it increases consistent between-identity separation without similarly increasing within-identity variation, losing weak transmissions, or exaggerating the background.\n',
 'Files: setting_comparison.csv (20 rows), aligned_burst_descriptors.csv (80 rows), geometry.json, provenance.json, comparison_metrics.png, aligned_texture_comparison.png, tile_placement_control.png, placement_artifact_example.png.\n',
 'Sources: [GLCM definitions](https://scikit-image.org/docs/stable/api/skimage.feature.html#skimage.feature.graycoprops), [SSIM](https://scikit-image.org/docs/stable/api/skimage.metrics.html#skimage.metrics.structural_similarity). Jensen-Shannon distances use base 2 and are the square root of divergence.'])
(OUT/'comparison_report.md').write_text('\n'.join(report)+'\n')
control_report=['\n## Channel-position control\n',
    f'Moved capture B by {B_to_A_frequency_shift} frequency bins (about {B_to_A_frequency_shift*.09765625:.3f} MHz) to align its channel with capture A, applied the same CLAHE, then undid the shift before extracting the exact same pixels. This changes where the signal falls relative to the contextual tiles without changing its underlying image values. Background wraps at the image edge; these signal channels stay away from the wrapped boundary. The experiment diagnoses image-coordinate sensitivity, not physical RF channel invariance.\n',
    '| Domain / setting | Original between/within | Recentered between/within | Same-B placement-change JS | Same-B placement SSIM |\n|---|---:|---:|---:|---:|']
for r in rows:
    name=r['variant'].replace('tiles_','').replace('_clip_',' / ').replace('p','.')
    control_report.append(f'| {r["domain"]} / {name} | {r["between_within_glcm_ratio"]:.4f} | {r["recentered_between_within_ratio"]:.4f} | {r["B_placement_change_glcm_js"]:.4f} | {r["B_placement_control_ssim"]:.4f} |')
with (OUT/'comparison_report.md').open('a') as f:f.write('\n'.join(control_report)+'\n')
assert len(rows)==20 and len(events)==80
for r in rows:
    print(r['domain'],r['variant'],*[f'{r[k]:.4f}' for k in ['mean_between_glcm_js','mean_within_glcm_js','between_within_glcm_ratio','recentered_between_within_ratio','B_placement_change_glcm_js','B_placement_control_ssim']])
print('Saved capture comparison to',OUT)
