"""Freeze guardrails from label-free mild-transform controls on development captures only."""
import json
import numpy as np
from ..common import file_hash,write_json
from ..data.dataset import load_dataset
from ..preprocessing.transforms import representation,transform
from ..objectives.diagnostics import measure
from .download import ROOT


def main():
    index_path=ROOT/'cache/pilot_v4/index_smoke.json'
    _,records=load_dataset(index_path)
    chosen={}
    for r in records: chosen.setdefault(r['capture_id'],r)
    measurements=[]
    offsets=[[0,7],[0,-7],[5,0],[-5,0]]
    for row in chosen.values():
        for domain in ('linear','db'):
            u=representation(row['power'],domain)
            controls=[{'family':'baseline','domain':domain},
                {'family':'gaussian_'+domain,'domain':domain,'sigma_time':.25,'sigma_frequency':.25,'blend':.25},
                {'family':'clahe_'+domain,'domain':domain,'clip':.005,'time_tiles':16,'frequency_tiles':16,'bins':1024,'blend':.1}]
            if domain=='linear': controls.append({'family':'gamma','domain':domain,'gamma':.8})
            for parameters in controls:
                m=measure(u,transform(u,parameters),row['boxes'],parameters,offsets)
                measurements.append({'capture_id':row['capture_id'],'parameters':parameters,'metrics':m})
    thresholds={}
    rule={'shift_mae':(.005,.05),'weak_loss_increase':(.02,.1),'saturation_increase':(.02,.15)}
    for metric,(floor,cap) in rule.items():
        observed=max(r['metrics'][metric] for r in measurements)
        proposed=max(floor,observed*1.25+.001)
        if proposed>cap:
            raise RuntimeError(f'Mild reference exceeds predeclared ceiling for {metric}: {proposed}; inspect calibration')
        thresholds[metric]=proposed
    config={'population':12,'iterations':18,'seed':0,'offsets':offsets,'guardrails_calibrated':True,
            'guardrail_note':'Development only: first selected window from each of 80 captures. '
            'Baseline/gamma0.8/mild Gaussian/blended CLAHE controls; max(control)*1.25+0.001, '
            'with predeclared floors and hard ceilings. Identity retrieval not used for calibration.',
            'guardrails':thresholds,'calibration_index_sha256':file_hash(index_path)}
    write_json(ROOT/'calibration.json',{'config':config,'measurements':measurements,'threshold_rules':rule})
    write_json(ROOT/'pilot_config.json',config)
    print(json.dumps(config,indent=2),flush=True)


if __name__=='__main__': main()
