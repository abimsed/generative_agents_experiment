# Controlled, standalone office-hours policy experiment. No persona files are modified.
from __future__ import annotations
import json, os, re, csv, uuid
from pathlib import Path
from datetime import datetime, timezone
from statistics import mean

BASE = Path(__file__).resolve().parents[1]
CONFIG_PATH = Path(__file__).with_name('conditions.json')
RESULTS_DIR = BASE / 'barrier_experiments' / 'results'
NAMES = ('Abi','Tim')


def _parse(raw):
    if isinstance(raw,dict): return raw
    text = str(raw).strip()
    text = re.sub(r'^```(?:json)?\s*|\s*```$', '', text, flags=re.I)
    try: return json.loads(text)
    except (ValueError,TypeError):
        i,j=text.find('{'),text.rfind('}')
        if i>=0 and j>i:
            try: return json.loads(text[i:j+1])
            except ValueError: pass
    return {'parse_error':'Invalid JSON from model','raw_response':str(raw)}


def _beliefs(persona):
    thoughts = getattr(getattr(persona,'a_mem',None),'seq_thought',[]) or []
    descriptions = [str(t.description) for t in thoughts if getattr(t,'description',None)]
    if descriptions: return '\n'.join('- '+s for s in descriptions)
    scratch=persona.scratch
    return f'- {scratch.innate}\n- {scratch.learned}'


def _prompt(persona,scenario,policy):
    return f'''You are a simulated first-year CS student called {persona.name}. Respond from the beliefs and habits below, not as a research assistant.

STUDENT BACKGROUND (fixed across conditions):
{_beliefs(persona)}

SITUATION (fixed across conditions):
{scenario}

SYLLABUS SECTION (the only policy you know):
[Office Hours and Autograder]
{policy}

Describe how this student interprets the policy and what they decide to do next. Be natural; it is acceptable to have no confusion or hesitation. Do not assume the passage is problematic, and do not invent course policies not stated above. Do not mention experiments or alternative policies.

Return ONLY a JSON object with these exact keys:
"interpretation": how you understand the office-hours access rule,
"uncertainty": what is unclear to you, or "None",
"would_seek_help_now": true or false,
"next_action": your realistic immediate action,
"reason": a brief first-person justification,
"autograder_understanding": what submission opportunities you believe you have,
"confidence": one of "High", "Moderate", "Low", "Discouraged".
'''


def _simulate_mock(name,condition):
    # Smoke-test ONLY; intentionally not presented as research evidence.
    present=condition['id']=='barrier_present'
    return {'interpretation':('Office hours appear to require prior substantial effort.' if present else 'I can visit office hours even when stuck.'),
        'uncertainty':'What counts as substantial attempts?' if present else 'None',
        'would_seek_help_now': not present,
        'next_action':'Try debugging alone first.' if present else 'Attend office hours.',
        'reason':'I am interpreting the specific policy wording.',
        'autograder_understanding':'Three submissions per day.' if present else 'Extra submissions after office hours.',
        'confidence':'Moderate'}


def run_experiment(trials=1, mock=False, save=True):
    if not isinstance(trials,int) or not 1<=trials<=20: raise ValueError('trials must be 1–20')
    config=json.loads(CONFIG_PATH.read_text())
    if not mock:
        root=str(BASE)
        import sys
        if root not in sys.path:sys.path.insert(0,root)
        from persona.persona import Persona
        from persona.prompt_template.gpt_structure import GPT_request
    records=[]
    for trial in range(1,trials+1):
        for name in NAMES:
            for condition in config['conditions']:
                # Fresh Persona per call: no cross-condition conversational state.
                if mock:
                    response=_simulate_mock(name,condition)
                else:
                    folder=BASE/'personas'/name
                    persona=Persona(name,str(folder))
                    response=_parse(GPT_request(_prompt(persona,config['scenario'],condition['policy'])))
                is_valid=all(k in response for k in ('interpretation','uncertainty','would_seek_help_now','next_action','reason','autograder_understanding','confidence')) and type(response.get('would_seek_help_now')) is bool
                records.append({'trial':trial,'persona':name,'condition':condition['id'],'condition_label':condition['label'],
                  'response':response,'valid':is_valid})
    summary={}
    for c in config['conditions']:
        subset=[r for r in records if r['condition']==c['id']]
        valid=[r for r in subset if r['valid']]
        summary[c['id']]={'n':len(subset),'valid_n':len(valid),
          'help_seeking_rate':round(mean(int(r['response']['would_seek_help_now']) for r in valid),3) if valid else None}
    result={'run_id':uuid.uuid4().hex[:12], 'timestamp_utc':datetime.now(timezone.utc).isoformat(),
        'model':'mock' if mock else __import__('persona.prompt_template.gpt_structure', fromlist=['OLLAMA_GEN_MODEL']).OLLAMA_GEN_MODEL,
        'synthetic_mock':mock, 'experiment_id':config['experiment_id'], 'category':config['category'],
        'sub_category':config['sub_category'], 'source_note':config['source_note'], 'scenario':config['scenario'],
        'conditions':config['conditions'], 'trials':trials, 'records':records,'summary':summary,
        'methodological_notes':['The same persona, scenario and prompt template are used in both conditions.',
          'Policy text is varied; this manipulation also changes access and autograder permissions, so it does not isolate ambiguity alone.',
          'Fresh persona instances prevent short-term cross-condition carryover; model responses remain stochastic.',
          'Self-reported intention is not observed real-world help-seeking, retention, or exclusion.',
          'Human evaluation of policy interpretation is necessary before treating these as validated measurements.']}
    if save:
        RESULTS_DIR.mkdir(parents=True,exist_ok=True)
        path=RESULTS_DIR/f'{result["run_id"]}.json'
        path.write_text(json.dumps(result,indent=2,ensure_ascii=False))
        result['saved_file']=str(path.relative_to(BASE))
    return result

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument('--mock',action='store_true',help='Synthetic pipeline smoke test, not research data')
    p.add_argument('--trials',type=int,default=1)
    args=p.parse_args()
    result=run_experiment(trials=args.trials,mock=args.mock)
    print(json.dumps({'run_id':result['run_id'],'summary':result['summary'],'saved_file':result.get('saved_file')},indent=2))
