"""Import raw UAVSig captures or MATLAB input.mat exports using an explicit CSV manifest.

Run from project root: python -m experiments.ieco.data.prepare_cache --help
"""
import argparse
import csv
from pathlib import Path
import numpy as np
from scipy.io import loadmat
from ..common import file_hash, write_json


def exported_window(data):
    power = np.asarray(data['linearPower'], dtype=float)
    frequency = np.asarray(data['frequencyMHz']).ravel()
    times = np.asarray(data['timeMs']).ravel()
    boxes = []
    for left, top, width, height in np.asarray(data['boxes']).reshape(-1,4):
        # Select pixel centers inside the same physical annotation as the MATLAB plots.
        fs = np.flatnonzero((frequency>=left)&(frequency<=left+width))
        ts = np.flatnonzero((times>=top)&(times<=top+height))
        if len(fs) and len(ts):
            boxes.append([int(ts[0]),int(fs[0]),int(ts[-1]+1),int(fs[-1]+1)])
    return power, np.array(boxes, dtype=int).reshape(-1,4)


def raw_window(data, segment):
    n = 512; count = n*n; offset = (segment-1)*count
    signal = np.asarray(data['data']).ravel()
    if segment<1 or offset+count>len(signal):
        raise ValueError(f'Segment {segment} is out of bounds')
    frames = signal[offset:offset+count].reshape(n,n)
    spectra = np.fft.fftshift(np.fft.fft(frames*np.hamming(n)[None,:], axis=1), axes=1)/n
    power = np.abs(spectra)**2
    fs = 50e6
    # All annotations use original sample indices; window time-bin centers are zero-based.
    centers = offset+(np.arange(n)+.5)*n
    frequencies = (np.arange(n)-n/2)*fs/n
    ends = data['end_'] if 'end_' in data else data['end']
    boxes = []
    for start,end,fc,bw in zip(np.atleast_1d(data['start']),np.atleast_1d(ends),
                              np.atleast_1d(data['fc']),np.atleast_1d(data['bw'])):
        ts = np.flatnonzero((centers>=start-1)&(centers<=end))
        ff = np.flatnonzero((frequencies>=fc-bw/2)&(frequencies<=fc+bw/2))
        if len(ts) and len(ff):
            boxes.append([int(ts[0]),int(ff[0]),int(ts[-1]+1),int(ff[-1]+1)])
    return power, np.array(boxes,dtype=int).reshape(-1,4)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Output must be a new directory (source/cache overwrite is disabled)')
    with args.manifest.open(newline='') as stream:
        rows = list(csv.DictReader(stream))
    required = {'source_path','capture_id','group_id','transmitter_id','identity_verified','partition','fold','segments'}
    if not rows or not required <= rows[0].keys():
        parser.error(f'Manifest requires {sorted(required)}')
    args.output.mkdir(parents=True)
    records = []
    for row in rows:
        path = (args.manifest.resolve().parent/row['source_path']).resolve()
        source_hash = file_hash(path)
        data = loadmat(path, squeeze_me=True)
        exported = 'linearPower' in data
        # Exported input.mat files from a single source retain the same capture provenance.
        if exported and 'sourceFile' in data and Path(str(data['sourceFile'])).exists():
            source_hash = file_hash(Path(str(data['sourceFile'])))
        segments = [int(s) for s in row['segments'].split(';')]
        if exported and (len(segments)!=1 or segments[0]!=int(data['segmentIndex'])):
            raise ValueError('For an exported input.mat, segments must match its segmentIndex')
        for segment in segments:
            power, boxes = exported_window(data) if exported else raw_window(data, segment)
            filename = f'window_{len(records):05d}.npz'
            target = args.output/filename
            np.savez_compressed(target, power=power, boxes=boxes)
            records.append({'window_id': f'{row["capture_id"]}:segment_{segment}',
                            'capture_id': row['capture_id'], 'group_id': row['group_id'],
                            'transmitter_id': row['transmitter_id'],
                            'identity_verified': row['identity_verified'].lower()=='true',
                            'partition': row['partition'], 'fold': int(row['fold']),
                            'source_path': str(path), 'source_sha256': source_hash,
                            'segment': segment, 'file': filename, 'sha256': file_hash(target)})
        del data
    write_json(args.output/'index.json', {'schema': 1, 'synthetic': False,
        'manifest_sha256': file_hash(args.manifest), 'records': records,
        'stft': {'sample_rate_hz': 50000000, 'nfft': 512, 'hop': 512,
                 'window': 'symmetric Hamming', 'frames': 512}})
    print(f'Prepared {len(records)} windows at {args.output}/index.json; identity suitability is checked by the search runner.')


if __name__ == '__main__':
    main()
