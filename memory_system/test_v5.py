import tempfile, unittest, json
from pathlib import Path
from memory_system.audit import audit_action_consistency, audit_memory_attribution, audit_reflection_structure, audit_source_grounding_v5
from memory_system.run import run_trials,reflection_prompt

class V5Tests(unittest.TestCase):
    def test_action_consistency_mismatch(self):
        r={'action_category':'check_course_materials','intended_action':'visit office hours in Room 209 at 10am'}
        self.assertIn('action_category_mismatch',{f['code'] for f in audit_action_consistency(r)})
    def test_correct_action_not_flagged(self):
        r={'action_category':'attend_office_hours','intended_action':'visit office hours in Room 209 at 10am'}
        self.assertEqual(audit_action_consistency(r),[])
    def test_memory_explicit_vs_implicit(self):
        r={'memory_used':False,'recalled_event_ids':[],'memory_influence':'none',
           'reason':'Unlike my previous course I want to find help', 'first_person_reflection':''}
        self.assertIn('possible_implicit_memory_use',{f['code'] for f in audit_memory_attribution(r,[{'event_id':'a'}])})
    def test_reflection_lesson_can_be_empty(self):
        r={'what_i_learned':'','future_considerations':'I might ask again'}
        self.assertEqual(audit_reflection_structure(r)[0]['code'],'future_consideration_without_explicit_lesson')
    def test_website_claim_requires_source(self):
        p='Instructor: Richard Dine\nOffice: Room 209\nMWF 10am (others by appointment)'
        r={'understanding':'The syllabus references a website with the office hours schedule'}
        self.assertIn('possible_invented_website_reference',{f['code'] for f in audit_source_grounding_v5(r,p)})
        r={'understanding':'I might search for a university website to get a contact address'}
        self.assertNotIn('possible_invented_website_reference',{f['code'] for f in audit_source_grounding_v5(r,p)})
    def test_mock_v5_produces_reviews(self):
        with tempfile.TemporaryDirectory() as tmp:
            r=run_trials(trials=1,mock=True,output_dir=Path(tmp))
            self.assertIn('v6_trials_',Path(r['csv_file']).name)
            data=json.loads(Path(r['summary']['trial_runs'][0]['result_file']).read_text())
            self.assertEqual(data['experiment_id'],'two_course_memory_pilot_v6')
            self.assertEqual(data['generation_config']['num_ctx'],32768)
            self.assertEqual(data['generation_config']['num_predict'],2000)
            for rec in data['records']:
                self.assertIn('reflection_structure_review',rec)
                self.assertIn('course_b_memory_attribution_review',rec)
                self.assertIn('course_b_action_consistency_review',rec)
                self.assertEqual(len(rec['retrieved_event_ids']),5)
                self.assertTrue(rec['agent_generated_reflection']['valid'])
