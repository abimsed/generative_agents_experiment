import copy
import json
import tempfile
import unittest
from pathlib import Path
from evaluation.evaluate import evaluate_data, write_outputs
from integration.run import run

class EvaluationTests(unittest.TestCase):
    def get_mock(self):
        with tempfile.TemporaryDirectory() as td:
            return run(mock=True,coding_dir=Path('integration/pilot_codings_v3'),out_dir=Path(td))

    def test_eight_paired_records(self):
        r=evaluate_data(self.get_mock())
        self.assertEqual(r['overall']['paired_record_count'],8)
        self.assertEqual(r['overall']['valid_agent_records'],8)
        self.assertEqual(len(r['policy_summaries']),4)
        self.assertTrue(r['synthetic_mock'])

    def test_review_not_ground_truth(self):
        x=evaluate_data(self.get_mock())['observations'][0]
        self.assertEqual(x['interpretation_correctness'],'not_assessed')
        self.assertEqual(x['barrier_outcome'],'not_assessed')
        self.assertEqual(x['reference_status'],'provisional_requires_human_review')

    def test_mismatched_policy_fingerprint_flagged(self):
        d=self.get_mock();d['agent_records'][0]['policy_sha256']='wrong'
        x=evaluate_data(d)
        self.assertTrue(any('fingerprint mismatch' in s for s in x['overall']['issues']))

    def test_missing_reference_is_not_silently_paired(self):
        d=self.get_mock();d['policy_references'].pop('v1_detailed')
        x=evaluate_data(d)
        self.assertEqual(x['overall']['paired_record_count'],6)
        self.assertTrue(any('no policy reference' in s for s in x['overall']['issues']))

    def test_invalid_schema_not_counted(self):
        d=self.get_mock();d['agent_records'][0]['agent']['schema_valid']=False
        x=evaluate_data(d)
        self.assertEqual(x['overall']['valid_agent_records'],7)

    def test_outputs_created(self):
        d=self.get_mock()
        with tempfile.TemporaryDirectory() as td:
            src=Path(td)/'integrated.json';src.write_text(json.dumps(d))
            r,paths=write_outputs(src,Path(td)/'output')
            self.assertEqual(len(paths),3)
            self.assertTrue(all(p.is_file() for p in paths))
            self.assertIn('policy_id',paths[1].read_text())
            self.assertIn('not_assessed',paths[0].read_text())

    def test_rejects_wrong_input_format(self):
        with self.assertRaises(ValueError):evaluate_data({'records':[]})

if __name__=='__main__':unittest.main()
