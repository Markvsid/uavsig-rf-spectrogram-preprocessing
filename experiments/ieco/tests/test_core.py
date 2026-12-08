import tempfile
import unittest
from pathlib import Path
import numpy as np
from ..common import canonical
from ..data.dataset import load_dataset, validate_records
from ..data.make_demo import make_demo
from ..features.descriptors import describe
from ..objectives.diagnostics import measure
from ..objectives.retrieval import score
from ..optimizers.ieco import run
from ..preprocessing.transforms import representation, transform
from ..search_spaces.families import decode


class CoreTests(unittest.TestCase):
    def test_parallel_matches_serial(self):
        from ..objectives.evaluate import Evaluator
        from ..cluster.benchmark import scientific_result
        import json
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)/'demo'
            make_demo(folder)
            _, rows = load_dataset(folder/'index.json')
            config = json.loads((Path(__file__).parents[1]/'config/pilot.json').read_text())
            serial = Evaluator(rows, config, Path(temp)/'serial')
            parallel = Evaluator(rows, config, Path(temp)/'parallel', workers=2)
            try:
                for family, n in [('gamma',1),('clahe_linear',5),('clahe_db',5),
                                  ('gaussian_linear',3),('gaussian_db',3),('log',1)]:
                    params = decode(family, np.full(n,.5))
                    self.assertEqual(canonical(scientific_result(serial.compute(params))),
                                     canonical(scientific_result(parallel.compute(params))))
            finally:
                serial.close()
                parallel.close()

    def test_identity_transforms_and_domains(self):
        power = np.array([[1e-14,1e-10],[1e-6,1e-3]])
        u = representation(power,'linear')
        np.testing.assert_array_equal(transform(u,{'family':'gamma','gamma':1}),u)
        p = decode('clahe_linear',[.5,.5,.5,.5,0])
        self.assertEqual(p,{'family':'baseline','domain':'linear'})
        np.testing.assert_array_equal(transform(u,p),u)
        self.assertAlmostEqual(float(representation(power,'db')[0,0]),0)
        self.assertAlmostEqual(float(representation(power,'db')[1,1]),1)

    def test_capture_leakage_is_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)/'demo'; make_demo(folder)
            index, rows = load_dataset(folder/'index.json')
            self.assertEqual(len(rows),9)  # Locked test data never loaded.
            broken = [dict(r) for r in index['records']]
            broken[1]['source_sha256'] = broken[0]['source_sha256']
            with self.assertRaisesRegex(ValueError,'crosses'):
                validate_records(broken)
            broken = [dict(r) for r in index['records']]
            broken[0]['identity_verified'] = False
            with self.assertRaisesRegex(ValueError,'Verified'):
                validate_records(broken)

    def test_retrieval_by_hand_and_capture_balance(self):
        # Two captures/identity, separate folds; group0 has one very long capture.
        metadata, values = [], []
        for fold in (0,1):
            for label, value in (('a',0.),('b',10.)):
                n = 5 if fold==0 and label=='a' else 1
                for i in range(n):
                    metadata.append(dict(capture_id=f'{fold}{label}',group_id=str(fold),
                        transmitter_id=label,fold=fold,window_id=f'{fold}{label}{i}'))
                    values.append([value])
        features = {g:np.array(values) for g in ('spectral','texture','wavelet')}
        result = score(features,metadata)
        self.assertEqual(result['accuracy'],1.)
        self.assertEqual(result['pooled_macro_f1'],1.)
        self.assertEqual(result['tie_rate'],0.)

    def test_undefined_features_reject_constant_input(self):
        with self.assertRaisesRegex(ValueError,'Constant'):
            describe(np.ones((64,96)))

    def test_pointwise_shift_equivariance(self):
        rng = np.random.default_rng(7)
        u = rng.random((128,128)).astype(np.float32)
        p = {'family':'gamma','gamma':.6}
        d = measure(u,transform(u,p),np.array([[20,20,100,100]]),p,[(0,7),(5,0)])
        self.assertEqual(d['shift_mae'],0.)

    def test_optimizer_budget_monotonicity_and_resume(self):
        objective = lambda x: float(np.sum((x-.23)**2))
        checkpoints = []
        # Copy checkpoint values: the optimizer mutates its live state later.
        import json
        save = lambda s: checkpoints.append(json.loads(canonical(s)))
        final = run(objective,3,6,9,17,checkpoint=save)
        self.assertEqual(final['evaluations'],6*(9+2))
        self.assertTrue(np.all(np.diff([h['best'] for h in final['history']])<=0))
        mid = next(s for s in checkpoints if s['phase']==0 and s['completed_iteration']==3)
        resumed = run(objective,3,6,9,17,state=mid)
        self.assertEqual(canonical(resumed),canonical(final))
        self.assertTrue(np.all(np.array(final['overall_position'])>=0))
        self.assertTrue(np.all(np.array(final['overall_position'])<=1))


if __name__=='__main__':
    unittest.main()
