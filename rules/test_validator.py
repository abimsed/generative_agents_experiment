import json
import unittest
from pathlib import Path
from .validator import (load_rules,validate_analysis,evidence_found,
                        semantic_review_flags,compare_to_reference)
from .rule_engine import build_messages

ROOT=Path(__file__).resolve().parents[1]
class Tests(unittest.TestCase):
    def setUp(self):
        self.conf=load_rules()
        self.source='Office hours Wednesday. Come for assignment help!'
        self.codes={r['rules_id']:{'value':['not stated'] if r['rules_id'] in ('HS-01','HS-05') else 'not stated','evidence':[]} for r in self.conf['rules']}
        self.codes['HS-03b']['value']='not applicable'
        self.codes['HS-07']['value']='absent'
    def test_rules_unchanged(self):
        self.assertEqual(len(self.conf['rules']),8)
        self.assertTrue(all('type' not in r for r in self.conf['rules']))
    def test_valid(self):
        self.codes['HS-01']={'value':['office_hours'],'evidence':['Office hours']}
        self.assertEqual(validate_analysis({'classifications':self.codes},self.conf,self.source),[])
    def test_wrong_code(self):
        self.codes['HS-02']['value']='invalid'
        self.assertTrue(validate_analysis({'classifications':self.codes},self.conf,self.source))
    def test_unsupported_quote(self):
        self.codes['HS-01']={'value':['office_hours'],'evidence':['Office hours on Friday']}
        self.assertTrue(validate_analysis({'classifications':self.codes},self.conf,self.source))
    def test_contradictory_array(self):
        self.codes['HS-01']['value']=['office_hours','not stated']
        self.assertTrue(validate_analysis({'classifications':self.codes},self.conf,self.source))
    def test_curly_quote_equivalence(self):
        self.assertTrue(evidence_found("everyone's office hours",'everyone’s office hours'))
    def test_normalized_no_hallucination(self):
        self.assertFalse(evidence_found('office hours Friday', 'office hours Tuesday'))
    def test_flags_email_hallucination(self):
        flags=semantic_review_flags({'classifications':{'HS-01':{'value':['office_hours','email']}}},'Office hours MWF 10am')
        self.assertTrue(any('email' in f for f in flags))
    def test_flags_appointment_without_procedure(self):
        flags=semantic_review_flags({'classifications':{'HS-03b':{'value':'procedure_stated'}}},'Others by appointment')
        self.assertTrue(flags)
    def test_comparison(self):
        differences=compare_to_reference({'classifications':{'HS-01':{'value':['email','office_hours']}}}, {'HS-01':{'value':['office_hours','email']}})
        self.assertEqual(differences,[])
    def test_prompt(self):
        messages=build_messages(self.source,self.conf)
        self.assertIn('HS-03a', messages[1]['content'])
        self.assertIn(self.source,messages[1]['content'])
        self.assertIn('merely saying',messages[0]['content'])
    def test_reject_ellipsis_in_evidence(self):
        source='You are welcome to ask questions at office hours.'
        self.codes['HS-07']={'value':'present','evidence':['You are welcome...']}
        self.assertTrue(any('ellipsis' in e for e in validate_analysis({'classifications':self.codes},self.conf,source)))
    def test_flag_appointment_not_academic_prerequisite(self):
        answer={'classifications':{'HS-06':{'value':'explicitly_unnecessary','evidence':['No appointment needed']}}}
        self.assertTrue(any('HS-06' in f for f in semantic_review_flags(answer,'No appointment needed')))
    def test_flag_not_stated_despite_location(self):
        answer={'classifications':{'HS-03a':{'value':'not stated','evidence':[]}}}
        self.assertTrue(any('HS-03a' in f for f in semantic_review_flags(answer,'Office: CS Building, Room 210')))
    def test_repair_prompt(self):
        from .rule_engine import build_repair_messages
        messages=build_repair_messages('No appointment needed',self.conf,{'classifications':{}},['HS-06 mismatch'])
        self.assertIn('HS-06 mismatch',messages[-1]['content'])
        self.assertIn('No appointment needed',messages[1]['content'])
    def test_existing_v2_errors_detected(self):
        root=Path('/mnt/data')
        name='v4_support_coded(1).json'
        if not (root/name).exists():
            self.skipTest('Previous user upload not present')
        data=json.loads((root/name).read_text(encoding='utf-8'))
        self.assertTrue(validate_analysis(data['analysis'],self.conf,data['policy_text']))
        self.assertTrue(any('HS-06' in x for x in semantic_review_flags(data['analysis'],data['policy_text'])))
    def test_reference_evidence(self):
        refs=json.loads((ROOT/'rules'/'reference_review_draft.json').read_text(encoding='utf-8'))
        conditions=json.loads((ROOT/'barrier_experiments'/'authentic_conditions.json').read_text(encoding='utf-8'))
        for c in conditions['conditions']:
            codes=refs['policies'][c['id']]['classifications']
            self.assertEqual(validate_analysis({'classifications':codes},self.conf,c['policy']),[],c['id'])

if __name__=='__main__': unittest.main()
