"""Offline regression tests for adding a traditional-entry university newcomer to V7."""
import json
import tempfile
import unittest
from pathlib import Path
from barrier_experiments.refined_runner import BASE, beliefs
from memory_system import retrieval_application as ra
from memory_system.v7 import PERSONAS, freeform_prompt

class AlexV7Tests(unittest.TestCase):
    def test_persona_loaded_and_distinct(self):
        from persona.persona import Persona
        self.assertIn('Alex', PERSONAS)
        alex=Persona('Alex', str(BASE/'personas'/'Alex'))
        profile=beliefs(alex)
        self.assertIn('recently graduated from high school',profile)
        self.assertIn('limited firsthand familiarity',profile)
        self.assertEqual(len(alex.a_mem.seq_thought),0)
        self.assertEqual(len(alex.a_mem.seq_event),0)
        self.assertEqual(len(alex.a_mem.embeddings),0)
        self.assertNotIn('Abi is', profile)
        self.assertNotIn('Tim is', profile)
    def test_reflection_prompt_uses_alex_profile(self):
        text=freeform_prompt('Alex', [])
        self.assertIn('traditional-entry first-year',text)
        self.assertIn('Alex',text)
    def test_three_persona_mock_pipeline(self):
        with tempfile.TemporaryDirectory() as td:
            output=ra.run_trials(trials=1,seed=60,mock=True,output_dir=Path(td))
            self.assertEqual(len(output['rows']),4)
            self.assertEqual(set(output['summary']['by_persona']),{'Abi','Tim','Alex','Charlie'})
            for row in output['rows']:
                self.assertEqual(row['candidate_count'],5)
            data=json.loads(Path(output['summary_file']).read_text())
            record=json.loads(Path(data['runs'][0]['file']).read_text())['records']
            self.assertEqual(len(record),4)
            for r in record:
                self.assertEqual(len(r['candidate_history']),5)
                self.assertEqual({e['agent_id'] for e in r['candidate_history']},{r['persona']})
                self.assertEqual(r['course_b_no_memory']['response']['memory_used'],False)
                self.assertTrue(all(s['agent_id']==r['persona'] for s in r['retrieval']['selected_events']))

if __name__=='__main__': unittest.main()
