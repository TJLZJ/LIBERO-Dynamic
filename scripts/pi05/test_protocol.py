import json
from pathlib import Path
import tempfile
import unittest
from collections import Counter,defaultdict
from protocol import plan
from journal import load_results

class ProtocolTest(unittest.TestCase):
    def test_full_matrix_pairing(self):
        rows=plan();self.assertEqual(len(rows),8100)
        keys={(r['pair'],r['mode'],r['execution']) for r in rows};self.assertEqual(len(keys),8100)
        pairs=defaultdict(list)
        for r in rows:pairs[r['pair']].append(r)
        for records in pairs.values():
            self.assertEqual(len(records),6)
            self.assertEqual(len({r['episode_id'] for r in records}),1)
            self.assertEqual(len({(r['speed'],r['level'],r['trajectory'],r['init_state_id']) for r in records}),1)
        for cell in range(162):
            values=rows[cell*50:(cell+1)*50]
            self.assertEqual(Counter(r['trajectory'] for r in values),{i:10 for i in range(5)})
            self.assertEqual(len({(r['mode'],r['execution'],r['speed'],r['level'],r['seed']) for r in values}),1)
    def test_pilot(self):
        rows=plan(True);self.assertEqual(Counter(r['mode'] for r in rows),{'sync':20,'async':20,'rtc':20})
    def test_interrupted_tail_only(self):
        root=Path(__file__).resolve().parents[2]/'.tmp';root.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=root) as directory:
            path=Path(directory)/'results.jsonl';path.write_bytes(b'{"step":1}\n{"ste')
            with self.assertRaises(json.JSONDecodeError):load_results(path)
            self.assertEqual(load_results(path,resume=True),[{'step':1}])
            self.assertEqual(path.read_bytes(),b'{"step":1}\n')
            self.assertEqual(len(list(Path(directory).glob('*.interrupted-tail-*'))),1)
            path.write_bytes(b'bad\n{"step":2}\n')
            with self.assertRaises(json.JSONDecodeError):load_results(path,resume=True)

if __name__=='__main__':unittest.main()
