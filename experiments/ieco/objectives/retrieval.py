"""Capture-disjoint retrieval. All scaling is fitted on reference captures only."""
import numpy as np
from ..features.descriptors import GROUPS


def score(features, metadata, groups=GROUPS):
    identities = sorted({r['transmitter_id'] for r in metadata})
    predictions = []
    fold_scores = []
    zero_dimensions = {}
    for fold in sorted({r['fold'] for r in metadata}):
        ref = np.array([r['fold'] != fold for r in metadata])
        query = ~ref
        ref_caps = sorted({r['capture_id'] for r, yes in zip(metadata, ref) if yes})
        if {r['transmitter_id'] for r, yes in zip(metadata, ref) if yes} != set(identities):
            raise ValueError('Reference fold does not contain every identity')
        if {r['transmitter_id'] for r, yes in zip(metadata, query) if yes} != set(identities):
            raise ValueError('Query fold does not contain every identity')
        cap_labels = [next(r['transmitter_id'] for r in metadata if r['capture_id'] == c) for c in ref_caps]
        # Fit robust scales on reference-capture medians, giving captures equal weight.
        combined = np.zeros((int(query.sum()), len(ref_caps)))
        zero_dimensions[str(fold)] = {}
        for group in groups:
            x = features[group]
            prototypes = np.array([np.median(x[[i for i,r in enumerate(metadata)
                                                if r['capture_id'] == c]], axis=0) for c in ref_caps])
            center = np.median(prototypes, axis=0)
            iqr = np.percentile(prototypes, 75, axis=0)-np.percentile(prototypes, 25, axis=0)
            active = np.ptp(prototypes, axis=0) > 1e-12
            zero_dimensions[str(fold)][group] = int((~active).sum())
            if not active.any():
                raise ValueError(f'No reference variation in descriptor group {group}')
            scale = np.maximum(iqr[active], 1e-6)
            a = (x[query][:, active]-center[active])/scale
            b = (prototypes[:, active]-center[active])/scale
            combined += np.mean((a[:, None, :]-b[None, :, :])**2, axis=2)/len(groups)
        distances = np.stack([combined[:, [label == k for label in cap_labels]].mean(axis=1)
                              for k in identities], axis=1)
        guesses = distances.argmin(axis=1)
        rows = []
        for j, ix in enumerate(np.flatnonzero(query)):
            row = dict(metadata[ix], predicted_id=identities[guesses[j]],
                       tie=bool(np.sum(np.isclose(distances[j], distances[j].min(), rtol=1e-12, atol=1e-12))>1),
                       identity_distances=distances[j].tolist())
            rows.append(row)
        per_identity = []
        for identity in identities:
            caps = sorted({r['capture_id'] for r in rows if r['transmitter_id'] == identity})
            per_identity.append(np.mean([np.mean([r['predicted_id'] == identity for r in rows
                                                 if r['capture_id'] == c]) for c in caps]))
        fold_scores.append({'fold': fold, 'accuracy': float(np.mean(per_identity)),
                            'identity_recall': dict(zip(identities, map(float, per_identity)))})
        predictions.extend(rows)
    confusion = np.zeros((len(identities), len(identities)), dtype=int)
    capture_predictions = []
    for r in predictions:
        confusion[identities.index(r['transmitter_id']), identities.index(r['predicted_id'])] += 1
    for capture in sorted({r['capture_id'] for r in predictions}):
        rows = [r for r in predictions if r['capture_id'] == capture]
        pred = identities[np.mean([r['identity_distances'] for r in rows], axis=0).argmin()]
        capture_predictions.append({'capture_id': capture, 'transmitter_id': rows[0]['transmitter_id'],
                                    'predicted_id': pred})
    f1 = [2*confusion[k,k]/max(confusion[k,:].sum()+confusion[:,k].sum(), 1)
          for k in range(len(identities))]
    return {'accuracy': float(np.mean([f['accuracy'] for f in fold_scores])),
            'folds': fold_scores, 'identities': identities, 'confusion': confusion.tolist(),
            'pooled_macro_f1': float(np.mean(f1)), 'predictions': predictions,
            'capture_predictions': capture_predictions, 'zero_reference_dimensions': zero_dimensions,
            'tie_rate': float(np.mean([r['tie'] for r in predictions]))}
