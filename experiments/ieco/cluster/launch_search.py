"""Map a Slurm array index to family/optimizer/seed, with bounded isolated outputs."""
import os
from pathlib import Path
import subprocess
import sys
from .download import ROOT,LIMIT,usage


def main():
    task=int(os.environ['SLURM_ARRAY_TASK_ID'])
    families=['gamma','log','clahe_linear','clahe_db','gaussian_linear','gaussian_db']
    if task<0 or task>=36: raise ValueError('Array task must be in 0..35')
    if (task//3)%2 != 0:
        raise ValueError('Random-search task IDs are excluded from this IECO-only experiment')
    seed=task%3;optimizer='ieco';family=families[task//6]
    if ROOT.resolve()!=ROOT or not (ROOT/'EXPERIMENT_SCOPE.txt').exists():
        raise RuntimeError('Personal experiment root check failed')
    if not (ROOT/'READY.txt').exists():
        raise RuntimeError('Preparation/smoke validation has not completed; inspect the setup and prepare job logs')
    if usage(ROOT)>LIMIT-10_000_000_000:
        raise RuntimeError('Less than 10 GB headroom under authorized experiment cap')
    protocol=os.environ.get('IECO_PROTOCOL','replicate')
    if protocol not in ('replicate','channel'): raise ValueError('Unknown protocol')
    filename='index.json' if protocol=='replicate' else 'index_channel_holdout.json'
    batch=os.environ['SLURM_ARRAY_JOB_ID']
    output=ROOT/'results'/f'{protocol}_{batch}_{task}_{family}_{optimizer}_seed{seed}'
    command=[sys.executable,'-m','experiments.ieco.run_search','--dataset',str(ROOT/'cache/pilot_v4'/filename),
             '--config',str(ROOT/'pilot_config.json'),'--family',family,'--optimizer',optimizer,'--seed',str(seed),
             '--output',str(output),'--workers',os.environ.get('SLURM_CPUS_PER_TASK','1')]
    if output.exists(): command.append('--resume')
    subprocess.run(command,check=True)


if __name__=='__main__': main()
