"""Build a new immutable inventory of every retained neural run/checkpoint."""
import argparse,json,time
from pathlib import Path
from experiments.ieco.common import file_hash

def build(root,verify_hashes=False):
    rows=[]
    for run in sorted(Path(root).iterdir()):
        if not run.is_dir() or not (run/'config.json').is_file():continue
        config=json.loads((run/'config.json').read_text())
        event_file=run/'checkpoint_events.jsonl'
        events=[json.loads(s) for s in event_file.read_text().splitlines()] if event_file.exists() else []
        checkpoints=[]
        for event in events:
            path=run/event['path']
            if not path.is_file():raise FileNotFoundError(path)
            if verify_hashes and file_hash(path)!=event['sha256']:raise ValueError(f'Hash mismatch: {path}')
            checkpoints.append(dict(path=str(path),bytes=path.stat().st_size,sha256=event['sha256'],
                epoch=event['epoch'],step=event['step'],logged=True))
        logged={c['path'] for c in checkpoints}
        for path in sorted(run.glob('*.pt')):
            if str(path) not in logged:
                checkpoints.append(dict(path=str(path),bytes=path.stat().st_size,
                    sha256=file_hash(path),epoch=None,step=None,logged=False))
        refs={}
        for name in ('best','latest'):
            marker=run/(name+'.json')
            if marker.is_file():
                selected=json.loads(marker.read_text())
                target=run/selected['path']
                if not target.is_file():raise FileNotFoundError(target)
                refs[name]=str(target)
        rows.append(dict(run=str(run),version=config['version']['version'],seed=config['seed'],
            stage=config['stage'],complete=(run/'COMPLETE.json').is_file(),
            source_sha256=config['source_sha256'],index_sha256=config['index_sha256'],
            resume_source=config['resume_source'],references=refs,checkpoints=checkpoints))
    return dict(created_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),
        model_root=str(root),runs=rows,checkpoint_count=sum(len(r['checkpoints']) for r in rows),
        checkpoint_bytes=sum(c['bytes'] for r in rows for c in r['checkpoints']))

def main():
    p=argparse.ArgumentParser();p.add_argument('--models',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--verify-hashes',action='store_true');a=p.parse_args()
    result=build(a.models,a.verify_hashes)
    with a.output.open('x') as stream:json.dump(result,stream,indent=2)
    print(json.dumps(dict(runs=len(result['runs']),checkpoints=result['checkpoint_count'],
        checkpoint_bytes=result['checkpoint_bytes'],output=str(a.output))),flush=True)

if __name__=='__main__':main()
