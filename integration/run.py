"""End-to-end pilot: independent policy coding + existing Qwen-powered Abi/Tim.

The agents see the original policy, persona beliefs, and scenario; never coding labels.
Outputs are aligned by policy_id, trial, and persona. Comparisons are DESCRIPTIVE,
not automatically evaluated correctness or observed human behavior.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import os
from pathlib import Path
from datetime import datetime, timezone
import uuid

from barrier_experiments.refined_runner import BASE, config_for, build_prompt, parse, validate, mock_answer
from rules.rule_engine import analyze as analyze_policy
from rules.validator import load_rules, validate_analysis, semantic_review_flags, compare_to_reference

POLICY_IDS = ('v1_detailed', 'v2_website', 'v3_schedule', 'v4_support')


def fingerprint(s: str) -> str:
    return hashlib.sha256(s.encode('utf-8')).hexdigest()


def load_coding_from_file(path: Path, policy_id: str, text: str, rules: dict) -> dict:
    """Refuse to pair a reference derived from a different policy or rule set."""
    doc = json.loads(path.read_text(encoding='utf-8'))
    if doc.get('policy_id') != policy_id:
        raise ValueError(f'{path}: policy_id mismatch (expected {policy_id})')
    if doc.get('policy_text') != text:
        raise ValueError(f'{path}: policy text differs from current authentic condition')
    if doc.get('rule_set_name') != rules['rule_set_name'] or doc.get('schema_version') != rules['schema_version']:
        raise ValueError(f'{path}: rule set name/version mismatch')
    analysis = doc.get('analysis')
    errs = validate_analysis(analysis, rules, text)
    flags = semantic_review_flags(analysis, text)
    # Re-evaluate rather than blindly trusting the historical validation status.
    return {'analysis':analysis,'schema_and_evidence_valid':not errs,
            'validation_errors':errs,'semantic_review_flags':flags,
            'repair_attempts':doc.get('repair_attempts'),
            'human_review_required':True,
            'coding_source':str(path),
            'coding_model':doc.get('model', 'unknown')}


def code_policy(condition: dict, rules: dict, mock=False, coding_dir: Path|None=None, seed=42, model='qwen3.5:9b', max_repairs=1) -> dict:
    text = condition['policy']
    if coding_dir is not None:
        return load_coding_from_file(coding_dir/(condition['id']+'_coded.json'),condition['id'],text,rules)
    if mock:
        # Explicitly not a coded policy, so mock results cannot be mistaken for model findings.
        return {'analysis':None,'schema_and_evidence_valid':False,
                'validation_errors':['MOCK: policy classification not performed'],
                'semantic_review_flags':[],'repair_attempts':0,'human_review_required':True,
                'coding_source':'MOCK','coding_model':'MOCK'}
    result=analyze_policy(text,rules,model=model,seed=seed,max_repairs=max_repairs,
                          ollama_url=os.environ.get('OLLAMA_BASE_URL','http://localhost:11434'))
    return {**result,'coding_source':'live Qwen classification','coding_model':model}


def agent_response(name: str, condition: dict, scenario: str, seed: int, mock=False):
    if mock:
        output=mock_answer(condition)
        return {'response':output,'schema_valid':validate(output)[0],
                'validation_errors':validate(output)[1],'agent_model':'MOCK',
                'persona_loaded':False,'synthetic_mock':True}
    # Import lazily: no live persona/Ollama dependencies during offline testing.
    from persona.persona import Persona
    from persona.prompt_template.gpt_structure import GPT_request, OLLAMA_GEN_MODEL
    person=Persona(name,str(BASE/'personas'/name))
    output=parse(GPT_request(build_prompt(person,scenario,condition),{'seed':seed}))
    valid,errors=validate(output)
    return {'response':output,'schema_valid':valid,'validation_errors':errors,
            'agent_model':OLLAMA_GEN_MODEL,'persona_loaded':True,'synthetic_mock':False}


def make_comparison(coding: dict, agent: dict) -> dict:
    """Report, never auto-grade, discrepancies. References still need human approval."""
    answer=agent.get('response',{})
    labels=(coding.get('analysis') or {}).get('classifications',{})
    return {
        'policy_reference_status': 'provisional_not_human_approved',
        'policy_reference_schema_valid':coding['schema_and_evidence_valid'],
        'policy_reference_review_flags':coding['semantic_review_flags'],
        'agent_response_schema_valid':agent['schema_valid'],
        'agent_reported_support_resources':answer.get('support_resources'),
        'policy_coded_support_resources':labels.get('HS-01',{}).get('value'),
        'agent_reported_access_information':answer.get('access_information'),
        'policy_coded_access_location':labels.get('HS-02',{}).get('value'),
        'agent_reported_eligibility':answer.get('perceived_eligibility'),
        'policy_coded_encouragement':labels.get('HS-07',{}).get('value'),
        'agent_willingness':answer.get('help_willingness'),
        'agent_next_action':answer.get('immediate_action'),
        'agent_help_seeking_intention':answer.get('help_seeking_intention'),
        'interpretation_accuracy': 'not_automatically_determined',
        'review_required': True,
    }


def run(trials=1,seed=42,mock=False,coding_dir: Path|None=None,policy_ids=None,
        out_dir: Path|None=None,max_repairs=1) -> dict:
    if not 1<=trials<=20: raise ValueError('trials must be between 1 and 20')
    cfg=config_for('authentic',False)
    ids=set(policy_ids or POLICY_IDS)
    unknown=ids-{c['id'] for c in cfg['conditions']}
    if unknown:raise ValueError(f'Unknown policies: {sorted(unknown)}')
    selected=[c for c in cfg['conditions'] if c['id'] in ids]
    rules=load_rules()
    records=[]
    policy_references={}
    for cond in selected:
        pid=cond['id']
        print(f'Policy {pid}: rules coding...',flush=True)
        try:
            coding=code_policy(cond,rules,mock=mock,coding_dir=coding_dir,seed=seed,max_repairs=max_repairs)
        except Exception as exc:
            coding={'analysis':None,'schema_and_evidence_valid':False,
                    'validation_errors':[f'Rule analysis error: {exc}'],
                    'semantic_review_flags':[],'human_review_required':True,
                    'coding_source':'error','coding_model':'unknown'}
        policy_references[pid]={'policy_id':pid,'policy_text':cond['policy'],
                 'policy_sha256':fingerprint(cond['policy']),**coding}
        for trial in range(1,trials+1):
            for name in ('Abi','Tim'):
                print(f'  Persona {name} · trial {trial}...',flush=True)
                trial_seed=seed+trial-1
                try: response=agent_response(name,cond,cfg['scenario'],trial_seed,mock=mock)
                except Exception as exc:
                    response={'response':{'error':str(exc)},'schema_valid':False,
                      'validation_errors':[f'Agent execution error: {exc}'],
                      'agent_model':'error','persona_loaded':False,'synthetic_mock':mock}
                records.append({'policy_id':pid,'policy_sha256':fingerprint(cond['policy']),
                  'persona':name,'trial':trial,'seed':trial_seed,'agent':response,
                  'comparison':make_comparison(coding,response)})
    rid=uuid.uuid4().hex[:12]
    result={'run_id':rid,'generated_utc':datetime.now(timezone.utc).isoformat(),
      'experiment_id':'integrated_help_seeking_pilot_v1',
      'source_experiment_id':cfg['experiment_id'],
      'ruleset':{'rule_set_name':rules['rule_set_name'],'schema_version':rules['schema_version'],
                 'rules_sha256':fingerprint((BASE/'rules'/'rules.json').read_text(encoding='utf-8'))},
      'scenario':cfg['scenario'],'synthetic_mock':mock,'trials':trials,
      'policy_references':policy_references,'agent_records':records,
      'summary':{'policies':len(selected),'agent_responses':len(records),
         'agent_schema_valid':sum(r['agent']['schema_valid'] for r in records),
         'policy_schema_valid':sum(p['schema_and_evidence_valid'] for p in policy_references.values())},
      'research_notes':['Personas read raw policy text only; no rule labels or policy coding are provided to them.',
          'Each trial starts from a fresh Persona using the original existing runner.',
          'Classifications are provisional, even when structurally valid.',
          'Comparison fields are descriptive and do not assign agent correctness automatically.',
          'Mock responses are synthetic smoke-test fixtures and never research results.']}
    dest=out_dir or BASE/'integration'/'results'
    dest.mkdir(parents=True,exist_ok=True)
    path=dest/(rid+'_integrated.json')
    path.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    result['saved_file']=str(path)
    return result


def main():
    p=argparse.ArgumentParser(description='End-to-end Qwen rules + Abi/Tim pilot')
    p.add_argument('--trials',type=int,default=1)
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--condition',choices=POLICY_IDS,help='Run only one policy')
    p.add_argument('--mock',action='store_true',help='Synthetic offline smoke test, not research data')
    p.add_argument('--coding-dir',type=Path,help='Reuse previously generated rule outputs; verify exact policy and rule set')
    p.add_argument('--output-dir',type=Path)
    p.add_argument('--max-repairs',type=int,default=1)
    a=p.parse_args()
    result=run(a.trials,a.seed,a.mock,a.coding_dir,[a.condition] if a.condition else None,a.output_dir,a.max_repairs)
    print(json.dumps({'run_id':result['run_id'],'summary':result['summary'],'saved_file':result['saved_file']},indent=2))

if __name__=='__main__': main()
