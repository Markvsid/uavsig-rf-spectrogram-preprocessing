"""Benchmark identical development windows; never load locked test tensors."""
import argparse
import copy
import json
import time
from pathlib import Path
import numpy as np
from ..common import digest, write_json
from ..data.dataset import load_dataset
from ..objectives.evaluate import Evaluator
from ..search_spaces.families import DIMENSIONS, decode


def scientific_result(result):
    result = copy.deepcopy(result)
    for row in result['diagnostics']:
        row.pop('transform_seconds', None)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', type=Path, required=True)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    _, records = load_dataset(args.dataset)
    # Equal capture weighting; fixed first development window from each capture.
    selected = {}
    for row in records:
        selected.setdefault(row['capture_id'], row)
    records = list(selected.values())
    config = json.loads(args.config.read_text())
    report = {'windows': len(records), 'workers': [1,2,4,8], 'measurements': [],
              'notice': 'Subset throughput estimate, not full-search runtime or model accuracy.'}
    references = {}
    for workers in report['workers']:
        evaluator = Evaluator(records, config, args.output / f'workers_{workers}', workers=workers)
        try:
            for family, dimension in DIMENSIONS.items():
                parameters = decode(family, np.full(dimension, .5))
                for repeat in range(2):
                    start = time.perf_counter()
                    result = evaluator.compute(parameters)  # Bypass cache for measured work.
                    elapsed = time.perf_counter() - start
                    fingerprint = digest(scientific_result(result))
                    references.setdefault(family, fingerprint)
                    if fingerprint != references[family]:
                        raise RuntimeError(f'Parallel scientific result mismatch: {family}/{workers}')
                    measurement = dict(family=family, workers=workers, repeat=repeat,
                                       seconds=elapsed, result_digest=fingerprint, parameters=parameters)
                    report['measurements'].append(measurement)
                    write_json(args.output/'benchmark.json', report)
                    print(json.dumps(measurement), flush=True)
        finally:
            evaluator.close()
    write_json(args.output/'COMPLETE.json', {'equivalent': True})


if __name__ == '__main__':
    main()
