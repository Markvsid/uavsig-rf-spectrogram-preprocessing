"""Cluster-specific manifest/split checks that do not require SSH or raw data."""
import json
from pathlib import Path
import re
import unittest
from collections import Counter
from ..data.dataset import validate_records


class ClusterTests(unittest.TestCase):
    def setUp(self):
        path=Path(__file__).parents[1]/'cluster/download_manifest.json'
        self.manifest=json.loads(path.read_text())

    def test_published_identity_channel_mapping(self):
        rows=self.manifest['files']
        self.assertEqual(len(rows),96)
        self.assertEqual(sum(r['size'] for r in rows),self.manifest['raw_bytes'])
        self.assertLess(self.manifest['raw_bytes']+20_000_000_000,self.manifest['budget_bytes'])
        combinations=Counter()
        for r in rows:
            code,rep=re.fullmatch(r'drone_([0-4]{4})_(\d{2})\.mat',r['filename']).groups()
            active=[i for i,c in enumerate(code) if c!='0']
            self.assertEqual(len(active),1)
            self.assertEqual(r['transmitter_id'],f'drone_{active[0]+1}')
            self.assertEqual(r['channel'],int(code[active[0]]))
            self.assertEqual(r['replicate'],int(rep))
            combinations[(r['transmitter_id'],r['channel'])]+=1
        self.assertEqual(len(combinations),16)
        self.assertEqual(set(combinations.values()),{6})
        sample={r['filename']:r for r in rows}
        self.assertEqual(sample['drone_2000_02.mat']['transmitter_id'],'drone_1')
        self.assertEqual(sample['drone_3000_02.mat']['transmitter_id'],'drone_1')
        self.assertEqual(sample['drone_0100_02.mat']['transmitter_id'],'drone_2')

    def test_replicate_and_channel_splits(self):
        rows=[]
        for r in self.manifest['files']:
            rows.append(dict(window_id=r['filename'],capture_id=r['filename'],group_id=r['filename'],
                transmitter_id=r['transmitter_id'],identity_verified=True,source_sha256=r['md5'],
                partition='test' if r['replicate']==5 else 'development',
                fold=-1 if r['replicate']==5 else r['replicate']))
        validate_records(rows)
        self.assertEqual(sum(r['partition']=='test' for r in rows),16)
        for r,source in zip(rows,self.manifest['files']):
            if r['partition']=='development':r['fold']=source['channel']-1
        validate_records(rows)


if __name__=='__main__':unittest.main()
