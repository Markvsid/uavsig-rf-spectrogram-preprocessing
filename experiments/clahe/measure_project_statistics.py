"""Project-specific image measurements for all 36 CLAHE applications and baselines."""
import csv
import hashlib
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import scipy
from scipy.io import loadmat
from scipy.ndimage import binary_dilation, binary_erosion, gaussian_filter, sobel
from scipy.stats import rankdata, spearmanr
import skimage
from skimage.feature import graycoprops
from skimage.metrics import structural_similarity

PROJECT = Path(__file__).resolve().parents[2]
ROOT = PROJECT/'Results'/'CLAHE'/'segment_001'
OUT = ROOT/'statistics'
OUT.mkdir(exist_ok=True)
DEFINITIONS = {}


def define(key, units, purpose, definition, interpretation):
    DEFINITIONS[key] = dict(metric=key, units=units, project_relevance=purpose,
                            definition=definition, interpretation=interpretation)


def ratio(a, b):
    return float(a/b) if b > 1e-15 else None


def entropy(values, bins=256):
    counts = np.histogram(values, bins=bins, range=(0,1))[0]
    prob = counts[counts>0]/counts.sum()
    return float(-np.sum(prob*np.log2(prob)))


def corr(a, b):
    if np.std(a)<1e-15 or np.std(b)<1e-15: return None
    return float(np.corrcoef(a,b)[0,1])


def rank_corr(a,b):
    if np.ptp(a)==0 or np.ptp(b)==0: return None
    return float(spearmanr(a,b).statistic)


def texture(image, mask, axis):
    # Count only adjacent pairs whose two pixels are inside the same ROI.
    quantized = np.minimum((image*32).astype(int),31)
    if axis == 1:
        valid = mask[:,:-1] & mask[:,1:]
        a,b=quantized[:,:-1][valid],quantized[:,1:][valid]
    else:
        valid = mask[:-1,:] & mask[1:,:]
        a,b=quantized[:-1,:][valid],quantized[1:,:][valid]
    if not a.size: return dict(contrast=None,homogeneity=None,energy=None,correlation=None)
    counts = np.bincount(a*32+b,minlength=1024).reshape(32,32)
    counts = counts+counts.T
    glcm=(counts/counts.sum())[:,:,None,None]
    return {name:float(graycoprops(glcm,name)[0,0])/(31**2 if name=='contrast' else 1)
            for name in ('contrast','homogeneity','energy','correlation')}


def get_masks(src):
    x,y=np.meshgrid(src['frequencyMHz'],src['timeMs'])
    events=[]
    for box in src['boxes'].reshape(-1,4):
        left,top,w,h=box
        events.append((x>=left)&(x<=left+w)&(y>=top)&(y<=top+h))
    union=np.logical_or.reduce(events)
    return events,union,binary_erosion(union,iterations=2),~binary_dilation(union,iterations=5)


def detection(image,signal,background):
    a,b=image[signal],image[background]
    ranks=rankdata(np.r_[a,b])
    threshold=float(np.quantile(b,.99,method='higher'))
    return dict(signal_pixels=int(a.size),background_pixels=int(b.size),
                signal_mean=float(a.mean()),signal_std=float(a.std()),
                background_mean=float(b.mean()),background_std=float(b.std()),
                cnr=float((a.mean()-b.mean())/np.sqrt(a.var()+b.var())),
                pixel_auc=float((ranks[:a.size].sum()-a.size*(a.size+1)/2)/(a.size*b.size)),
                threshold_at_1pct_fpr=threshold,
                tpr_at_1pct_fpr=float(np.mean(a>threshold)),
                actual_fpr=float(np.mean(b>threshold)),
                robust_separation=float(np.quantile(a,.1)-np.quantile(b,.99)),
                signal_entropy_bits=entropy(a), background_entropy_bits=entropy(b),
                signal_dynamic_range_90=float(np.quantile(a,.95)-np.quantile(a,.05)),
                signal_near_ceiling_pct=float(100*np.mean(a>=.99)),
                signal_near_floor_pct=float(100*np.mean(a<=.01)),
                signal_unique_levels=int(np.unique(a).size),background_unique_levels=int(np.unique(b).size),
                signal_below_bg_median_pct=float(100*np.mean(a<=np.median(b))))


def boundary_jumps(image,event,all_events):
    rr,cc=np.nonzero(event)
    r0,r1,c0,c1=rr.min(),rr.max()+1,cc.min(),cc.max()+1
    rlo,rhi=min(r0+2,r1-1),max(r1-2,r0+1)
    clo,chi=min(c0+2,c1-1),max(c1-2,c0+1)
    jumps={'frequency':[],'time':[]}
    def add(direction,inside,outside):
        valid=~all_events[outside]
        if valid.any(): jumps[direction].append(float(image[inside].mean()-image[outside][valid].mean()))
    if c0>=2: add('frequency',(slice(rlo,rhi),slice(c0,min(c0+2,c1))), (slice(rlo,rhi),slice(c0-2,c0)))
    if c1+2<=512: add('frequency',(slice(rlo,rhi),slice(max(c1-2,c0),c1)),(slice(rlo,rhi),slice(c1,c1+2)))
    if r0>=2: add('time',(slice(r0,min(r0+2,r1)),slice(clo,chi)),(slice(r0-2,r0),slice(clo,chi)))
    if r1+2<=512: add('time',(slice(max(r1-2,r0),r1),slice(clo,chi)),(slice(r1,r1+2),slice(clo,chi)))
    return {f'{d}_boundary_jump':float(np.mean(v)) if v else None for d,v in jumps.items()} | {
        f'{d}_measured_sides':len(v) for d,v in jumps.items()}


def write_csv(path,rows):
    with path.open('w',newline='') as file:
        writer=csv.DictWriter(file,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


all_rows,event_rows,sources=[],[],[]
for domain,folder in [('linear',ROOT),('db',ROOT/'db_visualization')]:
    params=list(csv.DictReader((folder/'parameters.csv').open()))
    for sample in ('controller','drone'):
        inp=folder/sample/'data/input.mat'; processed=folder/sample/'data/processed.mat'
        src=loadmat(inp,squeeze_me=True); data=loadmat(processed,squeeze_me=True)
        events,union,signal,background=get_masks(src)
        base=data['images'][:,:,0].astype(float)
        baseline_detection=detection(base,signal,background)
        base_residual=base-gaussian_filter(base,1,mode='reflect')
        base_sobel=np.hypot(sobel(base,axis=0)/8,sobel(base,axis=1)/8)
        sources.append(dict(domain=domain,sample=sample,input=str(inp.relative_to(PROJECT)),
                            processed=str(processed.relative_to(PROJECT)),
                            input_sha256=sha256(inp),processed_sha256=sha256(processed)))
        for i,name in enumerate(data['names']):
            name=str(name); image=data['images'][:,:,i].astype(float)
            parameter=next(r for r in params if r['sample']==sample and Path(r['image']).stem==name)
            row=dict(domain=domain,sample=sample,variant=name,method='baseline' if i==0 else 'CLAHE',
                     tile_grid=parameter['tile_grid'],clip_limit=float(parameter['clip_limit']) if i else None,
                     histogram_bins=256 if i else None,processing_seconds=float(parameter['elapsed_seconds']),
                     segment=1,segment_ms=5.24288,source_file=Path(str(src['sourceFile'])).name,
                     **detection(image,signal,background))
            row['cnr_gain']=ratio(row['cnr'],baseline_detection['cnr'])
            row['background_std_gain']=ratio(row['background_std'],baseline_detection['background_std'])
            row['signal_rank_retention']=rank_corr(base[signal],image[signal])
            row['signal_rmse']=float(np.sqrt(np.mean((image[signal]-base[signal])**2)))
            row['ssim_global'],similarity=structural_similarity(base,image,data_range=1,win_size=7,full=True)
            ssim_signal=binary_erosion(union,iterations=3)
            ssim_signal[:3]=False;ssim_signal[-3:]=False;ssim_signal[:,:3]=False;ssim_signal[:,-3:]=False
            row['ssim_signal_pixels']=int(ssim_signal.sum())
            row['ssim_signal']=float(similarity[ssim_signal].mean()) if ssim_signal.any() else None
            residual=image-gaussian_filter(image,1,mode='reflect')
            grad=np.hypot(sobel(image,axis=0)/8,sobel(image,axis=1)/8)
            row['signal_sobel_mean']=float(grad[signal].mean())
            row['background_sobel_mean']=float(grad[background].mean())
            row['signal_gradient_gain']=ratio(row['signal_sobel_mean'],float(base_sobel[signal].mean()))
            row['background_gradient_gain']=ratio(row['background_sobel_mean'],float(base_sobel[background].mean()))
            row['signal_highpass_rms']=float(np.sqrt(np.mean(residual[signal]**2)))
            row['background_highpass_rms']=float(np.sqrt(np.mean(residual[background]**2)))
            row['background_highpass_gain']=ratio(row['background_highpass_rms'],float(np.sqrt(np.mean(base_residual[background]**2))))
            for region,mask in [('signal',signal),('background',background)]:
                for direction,axis in [('frequency',1),('time',0)]:
                    row.update({f'{region}_glcm_{direction}_{prop}':v for prop,v in texture(image,mask,axis).items()})
            temporal_base=base.mean(axis=1);spectral_base=base.mean(axis=0)
            row['temporal_profile_correlation']=corr(temporal_base,image.mean(axis=1))
            row['spectral_profile_correlation']=corr(spectral_base,image.mean(axis=0))
            box_results=[]
            for j,event in enumerate(events):
                interior=binary_erosion(event,iterations=2)
                if not interior.any(): interior=event.copy()
                result=dict(domain=domain,sample=sample,variant=name,event=j+1,
                            clip_limit=row['clip_limit'],tile_grid=row['tile_grid'],
                            **detection(image,interior,background),**boundary_jumps(image,event,union))
                event_baseline=detection(base,interior,background)
                result['cnr_gain']=ratio(result['cnr'],event_baseline['cnr'])
                result['signal_rank_retention']=rank_corr(base[interior],image[interior])
                event_ssim=binary_erosion(event,iterations=3)&ssim_signal
                result['ssim_valid_pixels']=int(event_ssim.sum())
                result['ssim_signal']=float(similarity[event_ssim].mean()) if event_ssim.any() else None
                baseline_jumps=boundary_jumps(base,event,union)
                for direction in ('frequency','time'):
                    key=f'{direction}_boundary_jump'
                    result[key+'_gain']=ratio(result[key],baseline_jumps[key]) if result[key] is not None else None
                event_rows.append(result);box_results.append(result)
            for direction in ('frequency','time'):
                key=f'{direction}_boundary_jump'
                values=[b[key] for b in box_results if b[key] is not None]
                row[key]=float(np.mean(values)) if values else None
                row[f'{direction}_boundary_measured_sides']=sum(b[f'{direction}_measured_sides'] for b in box_results)
            row['quantization_flag']='Background collapsed to one level' if row['background_unique_levels']==1 else ''
            # Pareto status will be computed only within each source/domain.
            row['detection_pareto']=None
            all_rows.append(row)
        print(f'Measured all 10 {domain}/{sample} images and their individual transmissions.',flush=True)

# No arbitrary weighted score: retain nondominated detection candidates on
# CNR, threshold recall, and equal-event boundary contrast in each domain.
for domain in ('linear','db'):
    for sample in ('controller','drone'):
        group=[r for r in all_rows if r['domain']==domain and r['sample']==sample]
        def objectives(row):
            return np.array([row['cnr'],row['tpr_at_1pct_fpr'],row['frequency_boundary_jump']])
        for r in group:
            a=objectives(r)
            r['detection_pareto']=not any(np.all(objectives(other)>=a) and np.any(objectives(other)>a) for other in group if other is not r)

# Ratios of the equal-event boundary means to their matching baseline.
lookup={(r['domain'],r['sample'],r['variant']):r for r in all_rows}
for row in all_rows:
    baseline=lookup[row['domain'],row['sample'],'baseline']
    for direction in ('frequency','time'):
        key=f'{direction}_boundary_jump'
        row[key+'_gain']=ratio(row[key],baseline[key]) if row[key] is not None else None

define('cnr','dimensionless','Transmission detection','(mean(S)-mean(B))/sqrt(var(S)+var(B)); population variances','Higher separation; not RF SNR; can rise from detail loss.')
define('cnr_gain','ratio','Relative contrast change','Output CNR divided by same-domain baseline CNR','Above 1 improves this diagnostic only.')
define('pixel_auc','0 to 1','Intensity separability','P(signal pixel > background pixel), half credit for ties','Higher; not detector AP or classifier accuracy.')
define('tpr_at_1pct_fpr','fraction','Weak transmission visibility','Fraction of signal interior strictly greater than the per-image 99th percentile of background (higher quantile method)','Higher; diagnostic threshold is annotation-calibrated, not a deployable detector.')
define('actual_fpr','fraction','Verify threshold operating point','Fraction of background strictly exceeding the diagnostic threshold','At most 1%; ties can make it much lower.')
define('robust_separation','normalized intensity','Weak-signal separation','P10(signal)-P99(background)','Positive means most signal exceeds nearly all background.')
define('frequency_boundary_jump','normalized intensity','Bandwidth boundary visibility','Mean inside-minus-outside intensity in two-pixel strips on each visible frequency edge; equal average per event','Higher positive contrast; absent sides are excluded, not zero.')
define('time_boundary_jump','normalized intensity','Burst timing visibility','Same inside-minus-outside strip contrast at visible start/end time boundaries','Higher positive contrast; clipped image boundaries excluded.')
define('ssim_global','SSIM','Overall structural change','7x7 structural similarity to same-domain baseline, data_range=1','Fidelity measure, not clean-reference image quality; background dominates whole-image values.')
define('ssim_signal','SSIM','Transmission structure preservation','Mean 7x7 SSIM map where the complete window is inside an annotated box and the image','Higher means less change; not evidence of identity separability.')
define('signal_rank_retention','Spearman rho','Within-burst intensity ordering','Correlation between baseline and output values in the same signal interior','Higher retention, not transmitter classification accuracy.')
define('signal_entropy_bits','bits','Intensity diversity within transmissions','Shannon entropy of 256 fixed-width bins across [0,1]','Neither maximize nor minimize blindly; quantization and nuisance variation affect it.')
define('background_entropy_bits','bits','Background variation','Same fixed-bin entropy in guarded background','Higher may reflect amplified noise/interference.')
define('signal_dynamic_range_90','normalized intensity','Within-transmission detail spread','P95(signal)-P5(signal)','Interpret with saturation and fidelity; no universal optimal direction.')
define('signal_std','normalized intensity','RMS intensity contrast','Population standard deviation inside signal mask','Contrast change, not RF SNR.')
define('signal_gradient_gain','ratio','Fine image detail change','Mean Sobel magnitude in transmission interiors divided by baseline','Both RF detail and random variation contribute.')
define('background_gradient_gain','ratio','High-frequency nuisance amplification','Mean Sobel magnitude in guarded background divided by baseline','Large increase is undesirable; zero may instead mean quantization loss.')
define('background_highpass_gain','ratio','Fine background variation amplification','RMS(image-Gaussian(image,sigma=1px)) in background divided by baseline','Cannot be interpreted as physical noise without a clean reference.')
define('signal_near_ceiling_pct','percent','Intensity compression risk','100 * fraction of interior pixels >=0.99','Large values indicate compression near the display ceiling.')
define('signal_near_floor_pct','percent','Weak-detail loss risk','100 * fraction of interior pixels <=0.01','Low intensities alone are not failure; compare with baseline and quantization.')
define('signal_unique_levels','count','Quantization audit','Exact distinct float values inside signal interior','More values do not necessarily mean useful fingerprint information.')
define('background_unique_levels','count','Quantization audit','Exact distinct float values in guarded background','One level documents collapse, not demonstrated denoising.')
define('signal_rmse','normalized intensity','Transformation magnitude','sqrt(mean((output-input)^2)) in signal interior','Fidelity only. Input is not a noise-free target.')
define('temporal_profile_correlation','Pearson r','Temporal envelope preservation','Correlation of baseline and output mean-intensity-per-time-row profiles','Higher preserves global burst timing pattern, not fingerprint separability.')
define('spectral_profile_correlation','Pearson r','Spectral envelope preservation','Correlation of baseline and output mean-intensity-per-frequency-column profiles','Higher preserves global occupied-band shape.')
define('detection_pareto','boolean','Detection tradeoff shortlist','Nondominated within source/domain on CNR, threshold TPR, and mean frequency boundary jump, including baseline','No weighted score; excludes texture and artifact criteria, so not a training ranking.')
define('background_std_gain','ratio','Background amplification','Output population background standard deviation / same-domain baseline','High means more variation; zero can mean quantization loss.')
for key,description in {
    'domain':'linear: min-max normalized linear power; db: log power clipped to [-140,-30] dB and mapped to [0,1]',
    'sample':'Source category: controller or drone',
    'variant':'Unique processing configuration name within the sample and domain',
    'method':'Unprocessed baseline or CLAHE',
    'tile_grid':'Number of contextual tiles per axis; 4x4, 8x8 or 16x16 on a 512x512 image',
    'clip_limit':'scikit-image normalized CLAHE clip limit; not interchangeable with other implementations',
    'histogram_bins':'Number of histogram bins used by CLAHE; 256 for these applications',
    'processing_seconds':'Previously recorded CLAHE processing time; excludes loading and rendering',
    'segment':'One-based source segment index; 1 for this experiment',
    'segment_ms':'Duration of the analyzed segment in milliseconds',
    'source_file':'Original MAT capture filename',
    'event':'One-based annotated transmission box within the segment',
    'quantization_flag':'Explicit finding when all guarded-background pixels have one exact intensity'
}.items():
    units={'processing_seconds':'seconds','segment_ms':'ms','clip_limit':'normalized fraction',
           'histogram_bins':'bins','tile_grid':'tiles per axis','segment':'index','event':'index'}
    define(key,units.get(key,'metadata'),'Configuration and provenance',description,
           'Missing baseline filter parameters are blank.' if key in ('clip_limit','tile_grid','histogram_bins')
           else 'Recorded configuration, identifier or provenance.')
for key in ('signal_pixels','background_pixels','ssim_signal_pixels','ssim_valid_pixels'):
    define(key,'pixels','Measurement support','Number of pixels contributing to the named region or valid SSIM centres','Pixels are correlated and are not independent captures.')
for key in ('signal_mean','background_mean','background_std'):
    define(key,'normalized intensity','Intensity distribution',key.replace('_',' ')+' inside the respective fixed annotation mask; std uses population definition','Compare within the same input domain.')
define('threshold_at_1pct_fpr','normalized intensity','Diagnostic detection threshold','P99 of the guarded background, with higher quantile convention','Different for each output; annotation-calibrated, not a trained operating threshold.')
define('signal_below_bg_median_pct','percent','Quantization and weak-signal overlap','100 * fraction of signal pixels <= median background','Higher indicates more overlap under this brightness diagnostic.')
for key in ('signal_sobel_mean','background_sobel_mean'):
    define(key,'normalized intensity per pixel','Spatial variation','Mean hypot(Sobel(time)/8,Sobel(frequency)/8) inside named region','Includes both structure and random variation.')
for key in ('signal_highpass_rms','background_highpass_rms'):
    define(key,'normalized intensity','Fine spatial variation','sqrt(mean((image-Gaussian(image,sigma=1pixel))^2)) inside named region','Includes both detail and nuisance variation.')
for direction in ('time','frequency'):
    define(direction+'_boundary_jump_gain','ratio','Boundary visibility','Boundary jump divided by the matching same-domain baseline value','Higher stronger signed contrast, not localization accuracy.')
    define(direction+'_boundary_measured_sides','count','Boundary support','Number of measured sides across events; omit sides truncated by image limits or without unlabeled exterior','No invented values for absent sides.')
    define(direction+'_measured_sides','count','Individual boundary support','Number of measured sides of this event in the named direction','At most two; image-truncated sides omitted.')
for region in ('signal','background'):
    for direction in ('frequency','time'):
        for prop,definition in [('contrast','sum P(i,j)*(i-j)^2 / 31^2'),('homogeneity','sum P(i,j)/(1+(i-j)^2)'),('energy','sqrt(sum P(i,j)^2)'),('correlation','Correlation of the two gray levels under P')]:
            define(f'{region}_glcm_{direction}_{prop}','dimensionless','Texture in '+region,
                   f'{definition}; symmetric, normalized, 32 fixed levels; adjacent pairs along {direction}, both inside mask',
                   'Descriptor, not a quality score. Compare with matching baseline and the other direction.')

write_csv(OUT/'all_applications.csv',all_rows)
write_csv(OUT/'per_transmission.csv',event_rows)
write_csv(OUT/'metric_definitions.csv',list(DEFINITIONS.values()))
(OUT/'measurements.json').write_text(json.dumps(dict(images=all_rows,events=event_rows,definitions=list(DEFINITIONS.values())),indent=2,allow_nan=False)+'\n')
(OUT/'provenance.json').write_text(json.dumps(dict(scope='First 5.24288 ms of each source; all existing 36 filter applications plus 4 baselines',
    source_files=sources,versions=dict(numpy=np.__version__,scipy=scipy.__version__,skimage=skimage.__version__),
    masks=dict(signal_erosion_pixels=2,background_guard_pixels=5,ssim_window=7,glcm_levels=32,entropy_bins=256),
    references=['https://scikit-image.org/docs/stable/api/skimage.metrics.html#skimage.metrics.structural_similarity',
                'https://scikit-image.org/docs/stable/api/skimage.feature.html#skimage.feature.graycoprops']),indent=2)+'\n')

variants=[r['variant'] for r in all_rows if r['domain']=='linear' and r['sample']=='drone']
labels=['Baseline' if name=='baseline' else name[6:11]+' / '+name.split('clip_')[1].replace('p','.') for name in variants]
fig,axes=plt.subplots(2,3,figsize=(17,10),constrained_layout=True)
for ax,(metric,title,domain) in zip(axes.flat,[
    ('cnr_gain','Transmission/background contrast gain','linear'),
    ('frequency_boundary_jump_gain','Frequency-edge contrast gain','linear'),
    ('ssim_signal','Transmission-region SSIM','linear'),
    ('cnr_gain','Transmission/background contrast gain','db'),
    ('background_highpass_gain','Background fine-variation amplification','db'),
    ('ssim_signal','Transmission-region SSIM','db')]):
    for sample,color in [('controller','#0072B2'),('drone','#D55E00')]:
        ax.plot(range(10),[lookup[domain,sample,name][metric] for name in variants],'o-',label=sample,color=color)
    ax.set_xticks(range(10),labels,rotation=55,ha='right',fontsize=8)
    ax.set_title(domain+' input: '+title,fontsize=11)
    ax.grid(alpha=.2);ax.legend(fontsize=9);ax.axhline(1,color='gray',linestyle='--',linewidth=.8)
fig.suptitle('Project-relevant statistics for every CLAHE application (one segment per sample)',fontsize=15)
fig.savefig(OUT/'statistics_overview.png',dpi=160);plt.close(fig)

report=['# Project-specific CLAHE measurements\n',
        'Coverage: all 36 existing filter applications plus four baselines. Source data: the first 5.24288 ms of each capture. Measurements use float arrays, not screenshots. Every transmission has its own measurements in per_transmission.csv.\n',
        'The tables contain direct image measurements. SSIM and GLCM descriptors are computed using scikit-image; detection and boundary measurements use the original annotations. No clean signal or multiple transmitter identities are available, so neither physical SNR improvement nor fingerprint classification accuracy is inferred.\n',
        'Signal masks exclude a two-pixel box boundary. Background excludes a five-pixel guard around every box. SSIM uses only complete 7x7 windows inside boxes. Boundary contrasts use two-pixel strips, exclude other labeled transmissions outside the box, and skip image-truncated sides. GLCM uses 32 fixed intensity levels and separate adjacent time/frequency pairs; pairs crossing ROI edges are excluded. Entropy uses 256 fixed bins.\n',
        '## Measured results for every application\n',
        'CNR gain, boundary gain and background fine-variation gain are relative to the matching unprocessed baseline. TPR is signal-pixel recall at an annotation-calibrated threshold with background false-positive rate <=1%; this is not trained-detector recall. SSIM is change relative to the input, not comparison to a clean target.\n']
for domain in ('linear','db'):
    for sample in ('controller','drone'):
        report.append(f'### {sample}, {domain} input\n\n| Setting | CNR gain | TPR at <=1% FPR | Frequency-edge gain | Signal SSIM | Signal entropy (bits) | Background highpass gain |\n|---|---:|---:|---:|---:|---:|---:|')
        for name,label in zip(variants,labels):
            r=lookup[domain,sample,name]
            vals=[r['cnr_gain'],r['tpr_at_1pct_fpr'],r['frequency_boundary_jump_gain'],r['ssim_signal'],r['signal_entropy_bits'],r['background_highpass_gain']]
            report.append('| '+label+' | '+' | '.join('n.a.' if v is None else f'{v:.4f}' for v in vals)+' |')
        report.append('')
report.extend(['## Interpretation\n',
    'Use CNR and boundary contrast to screen for detection/localization, and signal SSIM, rank retention, profile preservation and directional GLCM changes to audit distortion of potential fingerprint texture. Entropy, gradient strength and GLCM contrast are descriptors: increasing them can mean either exposed detail or amplified nuisance. There is no justified scalar score converting these quantities into expected training accuracy.\n',
    'A background gain of zero in the linear sweep accompanies collapse to one background intensity. Do not count that as demonstrated noise removal. Missing event SSIM means the event is too short/narrow for a fully contained 7x7 window, not poor SSIM. Values are unavailable rather than invented in these cases.\n',
    'The added structural measurements refine the shortlist: linear 16x16 / 0.005 is a fidelity-focused candidate (drone SSIM 0.964, frequency edge gain 1.163, CNR gain 1.003). Linear 16x16 / 0.01 doubles frequency-edge contrast and increases CNR 17%, but SSIM is 0.617. Linear 8x8 / 0.03 increases CNR 55% and frequency-edge contrast 3.81x, but SSIM is 0.339. Lower SSIM documents transformation, not proven loss of identity information. For dB input, 16x16 / 0.005 retains drone SSIM 0.983, boosts frequency edges 11%, and amplifies fine background variation 1.225x while reducing CNR. The unprocessed baseline remains required. These are distinct tradeoffs rather than a validated ranking of training accuracy.\n',
    '## Files and reproducibility\n',
    '- all_applications.csv: one record per image, all measured values.\n- per_transmission.csv: one record per event per image.\n- metric_definitions.csv: units, formulas, interpretation.\n- provenance.json: source hashes, versions and measurement protocol.\n- statistics_overview.png: detection, boundary and SSIM comparisons.\n',
    'Run: `uv run --no-project --with numpy==2.5.4 --with scipy==1.18.1 --with scikit-image==0.26.0 --with matplotlib python experiments/clahe/measure_project_statistics.py`\n',
    'Sources: [SSIM documentation](https://scikit-image.org/docs/stable/api/skimage.metrics.html#skimage.metrics.structural_similarity), [GLCM descriptors](https://scikit-image.org/docs/stable/api/skimage.feature.html#skimage.feature.graycoprops).'])
(OUT/'measurement_report.md').write_text('\n'.join(report)+'\n')
assert len(all_rows)==40 and len(event_rows)==80
assert len({(r['domain'],r['sample'],r['variant']) for r in all_rows})==40
print(f'Saved {len(all_rows)} image records ({len(all_rows[0])} fields) and {len(event_rows)} transmission records to {OUT}',flush=True)
for domain,sample in [('linear','drone'),('db','drone')]:
    for name in ['baseline','tiles_16x16_clip_0p010','tiles_08x08_clip_0p030','tiles_16x16_clip_0p005']:
        r=lookup[domain,sample,name]
        print(domain,sample,name,{k:round(r[k],5) if r[k] is not None else None for k in ['cnr_gain','frequency_boundary_jump_gain','time_boundary_jump_gain','ssim_signal','background_highpass_gain','tpr_at_1pct_fpr']})
