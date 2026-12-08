"""Cached deterministic fitness; no neural-network framework or training."""
from pathlib import Path
import json
import time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from ..common import digest, write_json
from ..features.descriptors import describe, GROUPS
from ..preprocessing.transforms import representation, transform
from .diagnostics import measure
from .retrieval import score


class Evaluator:
    def __init__(self, records, config, output, workers=1):
        if workers < 1:
            raise ValueError("workers must be positive")
        self.pool = ThreadPoolExecutor(max_workers=workers) if workers > 1 else None
        self.records, self.config, self.output = records, config, Path(output)
        (self.output/'cache').mkdir(parents=True, exist_ok=True)
        self.bases = {domain: [representation(r['power'], domain) for r in records]
                      for domain in ('linear', 'db')}
        self.requests = 0

    def close(self):
        if self.pool is not None:
            self.pool.shutdown(wait=True, cancel_futures=True)

    def evaluate(self, parameters, vector=None, role='search'):
        key = digest(parameters)
        path = self.output/'cache'/f'{key}.json'
        cached = path.exists()
        start = time.perf_counter()
        if cached:
            result = json.loads(path.read_text())
        else:
            try:
                result = self.compute(parameters)
            except (ValueError, FloatingPointError) as error:
                result = {'fitness': 100., 'status': 'invalid', 'reason': str(error), 'accuracy': None}
            result.update(parameters=parameters, candidate_id=key)
            write_json(path, result)
        self.requests += 1
        trial = {'candidate_id': key, 'role': role, 'cached': cached,
                 'parameters': parameters, 'vector': None if vector is None else list(map(float, vector)),
                 'fitness': result['fitness'], 'accuracy': result['accuracy'],
                 'status': result['status'], 'elapsed_seconds': time.perf_counter()-start}
        with (self.output/'trials.jsonl').open('a') as stream:
            stream.write(json.dumps(trial, allow_nan=False)+'\n')
        return result

    def compute(self, parameters):
        features = {g: [] for g in GROUPS}
        metadata, diagnostics, degenerate = [], [], 0
        tasks = ((row, u, parameters, self.config['offsets'])
                 for row, u in zip(self.records, self.bases[parameters['domain']]))
        results = map(_window, tasks) if self.pool is None else self.pool.map(_window, tasks)
        # map preserves input order, hence retrieval ties and floating-point reductions.
        progress_start = time.monotonic()
        for completed, (values, meta, diagnostic, count) in enumerate(results, 1):
            for group in GROUPS:
                features[group].extend(values[group])
            metadata.extend(meta)
            diagnostics.append(diagnostic)
            degenerate += count
            if time.monotonic() - progress_start >= 30:
                print(f"Candidate {digest(parameters)[:12]}: {completed}/{len(self.records)} windows", flush=True)
                progress_start = time.monotonic()
        features = {g: np.array(v) for g,v in features.items()}
        retrieval = score(features, metadata)
        separate = {g: score(features, metadata, (g,))['accuracy'] for g in GROUPS}
        violations = {}
        for metric, maximum in self.config['guardrails'].items():
            # Runtime is diagnostic only: scheduling noise must not change fitness/cache outcomes.
            observed = max(d[metric] for d in diagnostics)
            if observed > maximum:
                violations[metric] = float((observed-maximum)/max(maximum, 1e-12))
        fitness = 1-retrieval['accuracy'] if not violations else 2+min(90., float(np.mean(list(violations.values()))))
        return {'fitness': fitness, 'accuracy': retrieval['accuracy'],
                'status': 'feasible' if not violations else 'rejected', 'violations': violations,
                'retrieval': retrieval, 'descriptor_accuracies': separate,
                'diagnostics': diagnostics, 'degenerate_glcm_count': degenerate}


def _window(task):
    row, u, parameters, offsets = task
    start = time.perf_counter()
    v = transform(u, parameters)
    elapsed = time.perf_counter() - start
    diagnostic = measure(u, v, row['boxes'], parameters, offsets)
    diagnostic.update(window_id=row['window_id'], transform_seconds=elapsed)
    features = {g: [] for g in GROUPS}
    metadata, degenerate = [], 0
    for core_index, region in enumerate(row['cores']):
        values, count = describe(v[region])
        degenerate += count
        for group in GROUPS:
            features[group].append(values[group])
        metadata.append({k: row[k] for k in
                         ('capture_id', 'group_id', 'transmitter_id', 'fold', 'window_id')})
        metadata[-1]['core_index'] = core_index
    return features, metadata, diagnostic, degenerate
