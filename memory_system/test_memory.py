import json, tempfile, unittest
from pathlib import Path
from memory_system.store import MemoryStore,event,short_term,full_experience_context
from memory_system.run import validate_response, validate_reflection, generate_reflection, run, load_reference, load_condition,COURSES

class MemoryTests(unittest.TestCase):
    def test_isolation(self):
        with tempfile.TemporaryDirectory() as tmp:
            a,b=MemoryStore(tmp,'Abi'),MemoryStore(tmp,'Tim')
            e=event('Abi','CS101','professor_clarification','Course A clarification',event_id='e1',origin='constructed')
            a.add(e)
            self.assertEqual(len(a.read()),1)
            self.assertEqual(b.read(),[])
            with self.assertRaises(ValueError):b.add(e)
    def test_duplicate(self):
        with tempfile.TemporaryDirectory() as tmp:
            a=MemoryStore(tmp,'Abi');e=event('Abi','CS101','syllabus_exposure','text',event_id='e1',origin='test')
            a.add(e)
            with self.assertRaises(ValueError):a.add(e)
    def test_retrieval_excludes_course_b(self):
        with tempfile.TemporaryDirectory() as tmp:
            a=MemoryStore(tmp,'Abi')
            a.add(event('Abi','CS101','syllabus_exposure','prior',event_id='1',origin='test'))
            a.add(event('Abi','CS102','syllabus_exposure','current',event_id='2',origin='test'))
            self.assertEqual([x['event_id'] for x in a.retrieve(target_course='CS102')],['1'])
    def test_invalid_memory_ids(self):
        item={k:'' for k in ('understanding','uncertainty','perceived_eligibility','intended_action','help_seeking_intention','reason','first_person_reflection','memory_influence')}
        item.update(memory_used=True,recalled_event_ids=['not-seen'],unsupported_assumptions=[])
        self.assertTrue(validate_response(item,set()))
    def test_short_term_does_not_modify_coding(self):
        c={'HS-01':{'value':['office_hours']}}
        x=short_term('CS101','text',c,'scenario')
        self.assertEqual(x['policy_classifications'],c)
    def test_coding_matches_policy(self):
        from barrier_experiments.refined_runner import BASE
        ref=load_reference(load_condition('v2_website'),BASE/'integration'/'pilot_codings_v2_memory')
        self.assertEqual(ref['policy_id'],'v2_website')
        self.assertIn('HS-01',ref['classifications'])
    def test_mock_full_sequence(self):
        with tempfile.TemporaryDirectory() as tmp:
            r=run(mock=True,output_dir=Path(tmp))
            self.assertTrue(r['synthetic_mock'])
            self.assertEqual(len(r['records']),2)
            for rec in r['records']:
                self.assertFalse(rec['course_b_no_memory']['response']['memory_used'])
                self.assertTrue(rec['course_b_with_memory']['response']['memory_used'])
                self.assertEqual(len(rec['retrieved_event_ids']),5)
                self.assertEqual(rec['retrieved_event_ids'],[rec['persona']+'-a-policy', rec['persona']+'-a-initial', rec['persona']+'-a-professor', rec['persona']+'-a-updated', rec['persona']+'-a-self-reflection'])
                self.assertTrue(rec['agent_generated_reflection']['valid'])
                data=json.loads((Path(tmp)/r['run_id']/rec['memory_file']).read_text())
                self.assertEqual(len(data),7)
                self.assertTrue(all(x['agent_id']==rec['persona'] for x in data))
    def test_updated_policy_distinct(self):
        a=load_condition('v2_website')['policy']
        b=load_condition('v3_schedule')['policy']
        self.assertIn('John Doe',a)
        self.assertIn('Richard Dine',b)
        self.assertIn('Room 209',b)
        self.assertNotIn('johndoe@example.edu',b)
    def test_adapted_policy_classification_validates(self):
        from barrier_experiments.refined_runner import BASE
        ref=load_reference(load_condition('v3_schedule'),BASE/'integration'/'pilot_codings_v2_memory')
        self.assertEqual(ref['coding_validation_errors'],[])
        self.assertEqual(ref['classifications']['HS-03b']['value'],'unclear')
        self.assertIn('Room 209',str(ref['classifications']['HS-03a']['evidence']))
    def test_complete_prior_experience_is_not_filtered(self):
        e1=event('Abi','CS101','syllabus_exposure','John Doe email',event_id='a-syl',origin='test')
        e2=event('Abi','CS101','professor_clarification','Office hours Tuesday',event_id='a-prof',origin='test')
        e3=event('Abi','CS101','agent_generated_reflection','{"what_i_learned":"I might ask"}',event_id='a-refl',origin='test')
        ctx=full_experience_context([e1,e2,e3])
        self.assertEqual(len(ctx),3)
        self.assertEqual([x['event_id'] for x in ctx],['a-syl','a-prof','a-refl'])
        self.assertIn('John Doe',ctx[0]['content'])
        self.assertTrue(all(x['course_id']=='CS101' for x in ctx))
    def test_generated_reflection_is_separate_event(self):
        source=[event('Tim','CS101','syllabus_exposure','policy',event_id='a',origin='test')]
        r=generate_reflection('Tim',source,mock=True)
        self.assertEqual(validate_reflection(r['response'],{'a'}),[])
        self.assertNotIn('agent-generated transferable lesson',str(r['response']))
    def test_reject_unknown_reflection_ids(self):
        r=generate_reflection('Tim',[event('Tim','CS101','syllabus_exposure','policy',event_id='a',origin='test')],mock=True)['response']
        r['source_event_ids']=['not-a-real-id']
        self.assertTrue(validate_reflection(r,{'a'}))
    def test_reject_same_course(self):
        with self.assertRaises(ValueError):run(mock=True,course_a='v2_website',course_b='v2_website')

if __name__=='__main__':unittest.main()

class V4Tests(unittest.TestCase):
    def test_intention_and_action_codes_enforced(self):
        from memory_system.run import validate_response
        response=dict(action_category='wait',understanding='ok',uncertainty='none',
            perceived_eligibility='yes',intended_action='wait',help_seeking_intention='delay',
            reason='test',first_person_reflection='test',memory_used=False,
            recalled_event_ids=[],memory_influence='none',unsupported_assumptions=[])
        self.assertEqual(validate_response(response,set()),[])
        response['help_seeking_intention']='some_uncontrolled_label'
        self.assertTrue(validate_response(response,set()))
        response['help_seeking_intention']='delay'
        response['action_category']='do_anything'
        self.assertTrue(validate_response(response,set()))
    def test_audit_flags_course_a_email_in_course_b(self):
        from memory_system.audit import audit_response
        a='John Doe johndoe@example.edu Office Room 210'
        b='Instructor Richard Dine Room 209 MWF 10am (others by appointment)'
        response={'understanding':'Professor Dine email is johndoe@example.edu',
                  'perceived_eligibility':'I am not yet eligible for an appointment'}
        codes={item['code'] for item in audit_response(response,b,a)}
        self.assertIn('possible_cross_course_detail',codes)
        self.assertIn('eligibility_vs_procedure_confusion',codes)
    def test_audit_allows_explicitly_recalled_course_a_fact(self):
        from memory_system.audit import audit_response
        a='John Doe johndoe@example.edu Office Room 210'
        b='Richard Dine Room 209 MWF 10am (others by appointment)'
        response={'understanding':'In CS101 John Doe had an email johndoe@example.edu; CS102 does not provide one.'}
        self.assertFalse(any(x['code']=='possible_cross_course_detail' for x in audit_response(response,b,a)))
    def test_repeated_mock_runs_are_isolated(self):
        from memory_system.run import run_trials
        with tempfile.TemporaryDirectory() as tmp:
            r=run_trials(trials=2,mock=True,output_dir=Path(tmp))
            self.assertEqual(r['summary']['trials'],2)
            self.assertEqual(len(r['rows']),4)
            self.assertTrue(Path(r['summary_file']).exists())
            self.assertTrue(Path(r['csv_file']).exists())
            self.assertNotEqual(r['summary']['trial_runs'][0]['run_id'],r['summary']['trial_runs'][1]['run_id'])
            self.assertEqual(r['summary']['counts_by_persona']['Abi']['n'],2)
