import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from barrier_experiments.refined_runner import build_prompt, config_for
from integration.run import run, load_coding_from_file, fingerprint, make_comparison
from rules.validator import load_rules

class IntegrationTests(unittest.TestCase):
    def test_expected_four_authentic_conditions(self):
        cfg=config_for('authentic',False)
        self.assertEqual(len(cfg['conditions']),4)
        self.assertEqual(len({x['id'] for x in cfg['conditions']}),4)

    def test_mock_end_to_end_not_misrepresented(self):
        with tempfile.TemporaryDirectory() as td:
            o=run(mock=True,policy_ids=['v2_website'],out_dir=Path(td))
            self.assertTrue(Path(o['saved_file']).is_file())
            self.assertEqual(o['summary']['agent_responses'],2)
            self.assertEqual(o['summary']['policy_schema_valid'],0)
            self.assertTrue(o['synthetic_mock'])
            self.assertTrue(all(x['agent']['synthetic_mock'] for x in o['agent_records']))
            self.assertTrue(all(x['comparison']['review_required'] for x in o['agent_records']))

    def test_saved_policy_reference_matches_current_source(self):
        cfg=config_for('authentic',False)
        c=next(c for c in cfg['conditions'] if c['id']=='v2_website')
        source=Path(__file__).parent/'pilot_codings_v3'/'v2_website_coded.json'
        self.assertEqual(load_coding_from_file(source,c['id'],c['policy'],load_rules())['coding_model'],'qwen3.5:9b')
        with tempfile.TemporaryDirectory() as td:
            bad=Path(td)/'wrong.json'
            doc=json.loads(source.read_text())
            doc['policy_text']='Changed policy contents'
            bad.write_text(json.dumps(doc))
            with self.assertRaisesRegex(ValueError,'policy text differs'):
                load_coding_from_file(bad,c['id'],c['policy'],load_rules())

    def test_agent_does_not_receive_rule_codings(self):
        # The prompt builder takes only persona, scenario and raw condition.
        class FakeScratch:
            innate='careful';learned='first-year learner'
        class FakePersona:
            name='Abi';scratch=FakeScratch();a_mem=None
        cfg=config_for('authentic',False)
        p=build_prompt(FakePersona(),cfg['scenario'],cfg['conditions'][0])
        self.assertIn('SYLLABUS EXCERPT:',p)
        self.assertNotIn('HS-03b',p)
        self.assertNotIn('Structured Policy Reference',p)

    def test_reused_v2_memory_results_pair_all_eight(self):
        with tempfile.TemporaryDirectory() as td:
            o=run(mock=True,coding_dir=Path(__file__).parent/'pilot_codings_v2_memory',out_dir=Path(td))
            self.assertEqual(o['summary']['policies'],4)
            self.assertEqual(o['summary']['agent_responses'],8)
            self.assertEqual(o['summary']['policy_schema_valid'],4)
            self.assertEqual(len(set(x['policy_sha256'] for x in o['agent_records'])),4)

if __name__=='__main__':unittest.main()
