"""Checks that Charlie's paper-structured synthetic profile is genuinely used by the existing agent prompts."""
import json
import unittest
from barrier_experiments.refined_runner import BASE, beliefs
from memory_system.v7 import PERSONAS, freeform_prompt
from memory_system.run import build_prompt
from memory_system.store import short_term

class CharlieProfileTests(unittest.TestCase):
    def test_profile_schema_and_synthetic_provenance(self):
        p=BASE/'personas'/'Charlie'/'bootstrap_memory'
        data=json.loads((p/'paper_profile.json').read_text())
        self.assertEqual(set(data['non_cognitive_skills']),{
            'Motivation','Academic Self-Efficacy','Grit','Self-Regulated Learning','Technology Acceptance'})
        self.assertEqual(set(data['personal_traits']),{
            'Neuroticism','Conscientiousness','Agreeableness','Openness','Extraversion'})
        self.assertTrue(all(type(n)==int and 0<=n<=100 for group in ('non_cognitive_skills','personal_traits') for n in data[group].values()))
        self.assertIn('SYNTHETIC',data['measurement_status'])
        self.assertIn('Charlie',PERSONAS)
        scratch=json.loads((p/'scratch.json').read_text())
        self.assertEqual(scratch['act_event'][0],'Charlie')
        self.assertNotIn('Abi',json.dumps(scratch))
        self.assertNotIn('Alex',json.dumps(scratch))
        from persona.persona import Persona
        charlie=Persona('Charlie',str(BASE/'personas'/'Charlie'))
        self.assertEqual(len(charlie.a_mem.seq_thought),0)
        self.assertEqual(len(charlie.a_mem.seq_event),0)
        for key,value in data['non_cognitive_skills'].items():
            self.assertIn(f'{key} {value}/100', beliefs(charlie))
        for key,value in data['personal_traits'].items():
            self.assertIn(f'{key} {value}/100', beliefs(charlie))
    def test_profile_reaches_both_behavior_and_reflection_prompts(self):
        from persona.persona import Persona
        charlie=Persona('Charlie',str(BASE/'personas'/'Charlie'))
        active=short_term('CS103','Three office hours types via Zoom',{},'Before first day of class')
        prompt=build_prompt(charlie,active,[])
        reflection=freeform_prompt('Charlie',[])
        for field in ('Self-Regulated Learning 59/100','Neuroticism 43/100'):
            self.assertIn(field,prompt)
            self.assertIn(field,reflection)

if __name__=='__main__': unittest.main()
