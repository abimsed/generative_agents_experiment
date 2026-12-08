"""Offline Memory V7 tests; no Ollama calls."""
import json
import tempfile
import unittest
from pathlib import Path
from memory_system import v7

class MemoryV7Tests(unittest.TestCase):
    def test_two_conditions_and_same_course_b(self):
        with tempfile.TemporaryDirectory() as temp:
            res,path=v7.run_one(seed=50,agents=('Abi',),mock=True,output_dir=Path(temp))
            r=res['records'][0]
            self.assertEqual(len(r['prior_history_exactly_as_supplied']),5)
            self.assertEqual(r['prior_history_exactly_as_supplied'][-1]['event_type'],'agent_generated_reflection')
            self.assertTrue(all(e['course_id']==res['course_a']['course_id'] for e in r['prior_history_exactly_as_supplied']))
            self.assertEqual(r['course_b_no_memory']['response']['memory_used'],False)
            self.assertEqual(r['course_b_with_memory']['response']['memory_used'],True)
            self.assertEqual(r['course_b_no_memory']['response']['recalled_event_ids'],[])
            self.assertTrue(r['no_extractor_used_in_agent_input'])
            self.assertEqual(r['course_b_no_memory']['model'],'MOCK')
            self.assertIn('MOCK',r['freeform_reflection']['text'])
            self.assertEqual(len(json.loads((path/'long_term_memories'/'Abi.json').read_text())),5)

    def test_memories_agent_isolated(self):
        with tempfile.TemporaryDirectory() as temp:
            res,path=v7.run_one(seed=52,agents=('Abi','Tim'),mock=True,output_dir=Path(temp))
            self.assertEqual(len(res['records']),2)
            for r in res['records']:
                self.assertEqual(set(x['agent_id'] for x in r['prior_history_exactly_as_supplied']),{r['persona']})
                self.assertEqual(len(r['memory_event_ids_supplied']),5)
                self.assertIn(r['persona']+'-a-self-reflection',r['memory_event_ids_supplied'])
            self.assertNotEqual(res['records'][0]['memory_file'],res['records'][1]['memory_file'])

    def test_trials_csv_and_summary(self):
        with tempfile.TemporaryDirectory() as temp:
            result=v7.run_trials(trials=2,seed=56,mock=True,output_dir=Path(temp))
            self.assertEqual(len(result['rows']),4)
            self.assertTrue(Path(result['csv_file']).is_file())
            self.assertTrue(Path(result['summary_file']).is_file())
            self.assertEqual(result['summary']['by_persona']['Abi']['n'],2)
            self.assertEqual(result['summary']['by_persona']['Tim']['n'],2)

    def test_freeform_prompt_no_predefined_lesson(self):
        from memory_system.run import CLARIFICATION
        samples=[{'event_id':'Abi-a-professor','agent_id':'Abi','course_id':'CS101',
                  'policy_id':'v2_website','event_type':'professor_clarification',
                  'content':CLARIFICATION,'origin':'constructed_professor_intervention',
                  'agent_takeaway':'','created_utc':'synthetic'}]
        prompt=v7.freeform_prompt('Abi',samples)
        self.assertIn('if not, do not invent one',prompt)
        self.assertIn('chronological_experience',prompt)
        self.assertNotIn('what_i_learned',prompt)
        self.assertNotIn('output_schema',prompt)

if __name__=='__main__':unittest.main()
