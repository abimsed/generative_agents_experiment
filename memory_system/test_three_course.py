"""Offline invariants for the A->B->C experiment; no Ollama required."""
import json
import tempfile
import unittest
from pathlib import Path
from memory_system.three_course import (COURSE_C_TEXT,COURSE_B_CLARIFICATION,
    COURSE_C_ID,SCENARIO_C,run_one)
from memory_system.v7 import PERSONAS
from memory_system.retrieval import retrieval_prompt,validate_selection
from memory_system.store import short_term

class ThreeCourseTests(unittest.TestCase):
    def test_four_personas(self):
        self.assertEqual(set(PERSONAS),{'Abi','Tim','Alex','Charlie'})

    def test_course_c_has_all_three_formats_and_access_information(self):
        for term in ('Small group','Individual','Open oﬃce hours','Zoom','Google calendar','Blackboard','waiting room','TEAM Mentors'):
            self.assertIn(term,COURSE_C_TEXT)
        self.assertIn('will be shared',COURSE_C_TEXT)
        self.assertNotIn('https://',COURSE_C_TEXT)

    def test_professor_b_does_not_invent_contact_method(self):
        self.assertIn('without making an appointment',COURSE_B_CLARIFICATION)
        self.assertIn('contact me',COURSE_B_CLARIFICATION)
        self.assertNotIn('@',COURSE_B_CLARIFICATION)

    def test_retrieval_prompt_current_course_not_hardcoded_b(self):
        active=short_term(COURSE_C_ID,COURSE_C_TEXT,{},SCENARIO_C)
        prompt=retrieval_prompt('Alex',active,[])
        self.assertIn('current_course_id',prompt)
        self.assertIn('CS103',prompt)

    def test_selection_limits_remain_five(self):
        events=[{'event_id':f'Alex-{i}'} for i in range(10)]
        with self.assertRaises(ValueError):
            validate_selection({'retrieved_event_ids':[x['event_id'] for x in events[:6]],'relevance_reason':'mock'},events)

    def test_three_conditions_and_frozen_memory_isolation(self):
        with tempfile.TemporaryDirectory() as root:
            result,folder=run_one(seed=54,agents=('Abi','Tim','Alex','Charlie'),output_dir=root,mock=True)
            self.assertTrue(result['synthetic_mock'])
            self.assertEqual(len(result['records']),4)
            self.assertEqual(result['course_c']['coding_status'],'not_coded_no_rule_classification_supplied')
            for record in result['records']:
                name=record['persona']
                stored=json.loads((folder/'long_term_memories'/f'{name}.json').read_text())
                self.assertEqual(len(stored),10)
                self.assertTrue(all(e['agent_id']==name for e in stored))
                self.assertEqual([e['course_id'] for e in stored],['CS101']*5+['CS102']*5)
                self.assertEqual(record['course_c_no_memory']['response']['response']['recalled_event_ids'],[])
                self.assertTrue(all(x.startswith(name+'-a-') for x in record['course_c_a_memory']['retrieval']['candidate_event_ids']))
                self.assertEqual(len(record['course_c_a_memory']['retrieval']['candidate_event_ids']),5)
                self.assertEqual(len(record['course_c_ab_memory']['retrieval']['candidate_event_ids']),10)
                self.assertEqual(len(set(record['course_c_ab_memory']['retrieval']['candidate_event_ids'])),10)
                self.assertIn('b-self-reflection',str(record['course_c_ab_memory']['retrieval']['candidate_event_ids']))
                for condition in ('course_c_a_memory','course_c_ab_memory'):
                    selection=record[condition]['retrieval']
                    self.assertLessEqual(selection['selected_event_count'],5)
                    self.assertTrue(set(selection['selected_event_ids']) <= set(selection['candidate_event_ids']))

if __name__=='__main__':unittest.main()
