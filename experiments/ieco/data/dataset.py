"""Read-only cache loading and strict capture/fold validation."""
import json
from pathlib import Path
import numpy as np
from ..common import file_hash
from ..features.descriptors import core_slices


def load_dataset(index_path, require_identity=True):
    index_path = Path(index_path).resolve()
    index = json.loads(index_path.read_text())
    rows = [r for r in index['records'] if r['partition'] == 'development']
    if not rows:
        raise ValueError('No development records')
    if require_identity:
        validate_records(index['records'])
    loaded = []
    for row in rows:
        path = index_path.parent/row['file']
        if file_hash(path) != row['sha256']:
            raise ValueError(f'Cache hash mismatch: {path}')
        with np.load(path, allow_pickle=False) as data:
            power, boxes = data['power'], data['boxes'].astype(int)
        if power.ndim != 2 or not np.isfinite(power).all() or power.min()<0:
            raise ValueError('Invalid power tensor')
        cores = core_slices(boxes, power.shape)
        if not cores:
            raise ValueError(f'No eligible 64x96 core in {row["window_id"]}; prepare eligible windows explicitly')
        loaded.append(dict(row, power=power, boxes=boxes, cores=cores))
    return index, loaded


def validate_records(rows):
    capture, source, group, windows = {}, {}, {}, set()
    for row in rows:
        if row['window_id'] in windows:
            raise ValueError('Duplicate window_id')
        windows.add(row['window_id'])
        if row['partition'] not in ('development', 'test'):
            raise ValueError('Partition must be development or test')
        if row.get('identity_verified') is not True or not row.get('transmitter_id'):
            raise ValueError('Verified physical transmitter identities are required for retrieval search')
        if not isinstance(row.get('fold'),int) or isinstance(row.get('fold'),bool):
            raise ValueError('Fold IDs must be integers')
        if not row.get('group_id') or not row.get('capture_id'):
            raise ValueError('Capture and acquisition group IDs are required')
        split = (row['partition'], row['fold'])
        info = (row['transmitter_id'], row['group_id'], *split)
        for mapping, key, value in ((capture, row['capture_id'], info),
                                    (source, row['source_sha256'], (row['capture_id'], *info)),
                                    (group, row['group_id'], split)):
            if key in mapping and mapping[key] != value:
                raise ValueError('Capture/source/session crosses identities or partitions/folds')
            mapping[key] = value
    dev = [r for r in rows if r['partition']=='development']
    labels = {r['transmitter_id'] for r in dev}
    folds = {r['fold'] for r in dev}
    if len(labels)<2 or len(folds)<2:
        raise ValueError('Need >=2 identities and >=2 capture-disjoint development folds')
    for fold in folds:
        if {r['transmitter_id'] for r in dev if r['fold']==fold} != labels:
            raise ValueError('Every development fold must contain every identity')
        if {r['transmitter_id'] for r in dev if r['fold']!=fold} != labels:
            raise ValueError('Each reference split must contain every identity')
    if {r['transmitter_id'] for r in rows if r['partition']=='test'} != labels:
        raise ValueError('Reserve independent test captures for every identity before searching')
