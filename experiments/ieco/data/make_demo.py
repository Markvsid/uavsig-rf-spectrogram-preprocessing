"""Generate clearly labeled synthetic data for engineering tests, not RF evidence."""
import argparse
from pathlib import Path
import numpy as np
from ..common import file_hash, write_json


def make_demo(output, seed=42):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    rng = np.random.default_rng(seed)
    records = []
    for identity in range(3):
        for capture in range(4):
            # Every capture has independent noise; identity has repeated spectral structure.
            x = np.linspace(-1,1,104)
            profile = .5+.13*np.cos((identity+1)*np.pi*x)+.07*x*(identity-1)
            power = rng.exponential(1e-11, (128,128))
            texture = rng.normal(1, .12, (88,104))
            power[20:108,12:116] += (profile[None,:]*texture)**2*1e-6
            boxes = np.array([[20,12,108,116]])
            name = f'demo_{identity}_{capture}.npz'
            np.savez_compressed(output/name, power=power, boxes=boxes)
            records.append({'window_id': name[:-4], 'capture_id': name[:-4],
                            'group_id': f'synthetic_session_{capture}',
                            'transmitter_id': f'synthetic_drone_{identity}', 'identity_verified': True,
                            'partition': 'test' if capture==3 else 'development',
                            'fold': -1 if capture==3 else capture,
                            'source_sha256': file_hash(output/name), 'source_path': 'synthetic',
                            'file': name, 'sha256': file_hash(output/name)})
    write_json(output/'index.json', {'schema':1, 'synthetic':True, 'seed':seed,
                                    'notice':'ENGINEERING TEST ONLY: not measured drone fingerprints',
                                    'records':records})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', required=True, type=Path)
    args = p.parse_args()
    make_demo(args.output)
    print(args.output/'index.json')


if __name__=='__main__':
    main()
