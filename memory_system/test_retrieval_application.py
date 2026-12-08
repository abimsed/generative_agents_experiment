"""Offline checks: no local Ollama required."""
import tempfile,unittest
from pathlib import Path
from memory_system import retrieval_application as ra
from memory_system.retrieval import validate_selection, retrieval_prompt

class RetrievalApplicationTests(unittest.TestCase):
    def test_prompt_distinguishes_experiences_from_course_facts(self):
        # Avoid requiring Ollama or persona files in this unit test; check the
        # exact prompt instructions in the source as a regression guard.
        from pathlib import Path
        source=Path(__file__).with_name('retrieval.py').read_text(encoding='utf-8')
        self.assertIn('An experience may still be relevant even though it occurred in a different course.',source)
        self.assertIn('Course-specific facts must NOT be assumed true of the current course.',source)
        self.assertIn('do not automatically select all events.',source)
        self.assertIn('Zero selected events is valid if no candidate is relevant',source)
    def test_validation_still_accepts_specific_selection(self):
        events=[{'event_id':'Abi-a-policy'},{'event_id':'Abi-a-self-reflection'}]
        self.assertEqual(validate_selection({'retrieved_event_ids':['Abi-a-self-reflection'], 'relevance_reason':'relevant experience'},events),['Abi-a-self-reflection'])
    def test_reject_nonexistent_event(self):
        with self.assertRaises(ValueError):validate_selection({'retrieved_event_ids':['invented'],'relevance_reason':'x'},[{'event_id':'known'}])
    def test_allow_zero_selected_events(self):
        self.assertEqual(validate_selection({'retrieved_event_ids':[],'relevance_reason':'none'},[{'event_id':'known'}]),[])
    def test_reject_duplicate_ids(self):
        with self.assertRaises(ValueError):validate_selection({'retrieved_event_ids':['a','a'],'relevance_reason':'x'},[{'event_id':'a'}])
    def test_no_memory_and_retrieved_memory_conditions(self):
        with tempfile.TemporaryDirectory() as temp:
            result,folder=ra.run_one(seed=42,agents=('Abi',),mock=True,output_dir=Path(temp))
            rec=result['records'][0]
            self.assertEqual(len(rec['candidate_history']),5)
            self.assertEqual(rec['retrieval']['candidate_event_count'],5)
            self.assertEqual(rec['retrieval']['selected_event_count'],2)
            self.assertEqual(len(rec['retrieval']['selected_events']),2)
            self.assertFalse(rec['course_b_no_memory']['response']['memory_used'])
            self.assertTrue(rec['application']['agent_response']['response']['memory_used'])
            self.assertTrue(rec['application']['application_observations']['applied_ids_valid'])
            self.assertTrue((folder/'retrieval_application.json').exists())
            self.assertTrue((folder/'long_term_memories'/'Abi.json').exists())
    def test_two_agents_separated(self):
        with tempfile.TemporaryDirectory() as temp:
            result,_=ra.run_one(seed=44,agents=('Abi','Tim'),mock=True,output_dir=Path(temp))
            for rec in result['records']:
                self.assertEqual({e['agent_id'] for e in rec['candidate_history']},{rec['persona']})
                self.assertTrue(all(e['event_id'].startswith(rec['persona']) for e in rec['retrieval']['selected_events']))
    def test_batch_summary_and_csv(self):
        with tempfile.TemporaryDirectory() as temp:
            res=ra.run_trials(trials=2,seed=42,agents=('Abi',),mock=True,output_dir=Path(temp))
            self.assertEqual(len(res['rows']),2)
            self.assertTrue(Path(res['csv_file']).exists())
            self.assertTrue(Path(res['summary_file']).exists())
if __name__=='__main__':unittest.main()
