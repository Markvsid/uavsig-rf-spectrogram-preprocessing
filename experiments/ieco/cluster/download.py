"""Download only the pinned single-drone manifest into this personal experiment."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import time
import urllib.request
import fcntl

ROOT = Path('/mnt/pixstor/data/mvsx6x/uavsig_ieco')
LIMIT = 450_000_000_000


def usage(root):
    total = 0
    for directory, dirs, files in os.walk(str(root), followlinks=False):
        dirs[:] = [d for d in dirs if not (Path(directory)/d).is_symlink()]
        for name in files:
            p = Path(directory)/name
            if not p.is_symlink():
                total += p.stat().st_size
    return total


def md5(path):
    h = hashlib.md5()
    with path.open('rb') as stream:
        for b in iter(lambda:stream.read(4*1024*1024), b''): h.update(b)
    return h.hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest',type=Path,required=True)
    args = p.parse_args()
    if ROOT.resolve()!=ROOT or not (ROOT/'EXPERIMENT_SCOPE.txt').is_file():
        raise RuntimeError('Refusing a path outside the isolated personal experiment')
    manifest = json.loads(args.manifest.read_text())
    if manifest['raw_bytes'] + usage(ROOT) + 20_000_000_000 > LIMIT:
        raise RuntimeError('Insufficient headroom under the authorized 450 GB cap')
    with (ROOT/'download.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        def fetch(row):
            target = ROOT/'raw'/row['filename']
            if Path(row['filename']).name!=row['filename']: raise ValueError('Unsafe filename')
            if target.exists():
                if target.stat().st_size!=row['size'] or md5(target)!=row['md5']:
                    raise RuntimeError('Existing file mismatch; refusing overwrite: '+str(target))
                return {'filename':row['filename'],'status':'verified_existing','bytes':row['size']}
            for attempt in range(3):
                if usage(ROOT)+row['size']+4_000_000_000>LIMIT:
                    raise RuntimeError('450 GB experiment storage ceiling reached')
                partial = target.with_name(target.name+'.'+str(time.time_ns())+'.part')
                try:
                    request=urllib.request.Request('https://dataverse.ucla.edu/api/access/datafile/'+str(row['file_id']))
                    h=hashlib.md5(); count=0
                    with urllib.request.urlopen(request,timeout=120) as response, partial.open('xb') as out:
                        while True:
                            block=response.read(4*1024*1024)
                            if not block: break
                            count+=len(block)
                            if count>row['size']: raise RuntimeError('Download exceeded declared size')
                            h.update(block);out.write(block)
                    if count!=row['size'] or h.hexdigest()!=row['md5']:
                        raise RuntimeError('Size or publisher checksum mismatch')
                    if target.exists(): raise RuntimeError('Destination appeared unexpectedly')
                    partial.rename(target)
                    result={'filename':row['filename'],'status':'downloaded_verified','bytes':count,'md5':h.hexdigest()}
                    print(json.dumps(result),flush=True)
                    return result
                except Exception:
                    if attempt==2: raise
                    time.sleep(3*(attempt+1))
            raise RuntimeError('Unreachable')
        with ThreadPoolExecutor(max_workers=2) as pool:
            records=list(pool.map(fetch,manifest['files']))
        report={'dataset_version':manifest['version'],'files':records,'raw_bytes':sum(x['bytes'] for x in records),
                'experiment_apparent_bytes':usage(ROOT),'budget_bytes':LIMIT}
        (ROOT/'download_complete.json').write_text(json.dumps(report,indent=2)+'\n')
        print('All '+str(len(records))+' files verified.',flush=True)


if __name__=='__main__': main()
