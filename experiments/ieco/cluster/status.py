"""One read-only command for this experiment's download/preparation status."""
import json
from pathlib import Path
import subprocess

ROOT=Path('/mnt/pixstor/data/mvsx6x/uavsig_ieco')

def main():
    files=list((ROOT/'raw').glob('*.mat'))
    result={'personal_root':str(ROOT),'downloaded_files':len(files),'expected_files':96,
            'downloaded_GB':round(sum(p.stat().st_size for p in files)/1e9,3),
            'downloads_verified':(ROOT/'download_complete.json').exists(),
            'cache_finalized':(ROOT/'cache/pilot_v4/index.json').exists(),
            'calibrated':(ROOT/'pilot_config.json').exists(),
            'ready':(ROOT/'READY.txt').exists()}
    jobs=subprocess.run(['squeue','-u','mvsx6x','-h','-o','%i %j %T %M %R'],capture_output=True,text=True,check=True)
    result['experiment_jobs']=[line for line in jobs.stdout.splitlines() if 'cs4650_ieco_' in line]
    print(json.dumps(result,indent=2))

if __name__=='__main__':main()
