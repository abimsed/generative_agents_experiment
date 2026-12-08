"""Authentic office-hours excerpt comparison. Not a causal test of one isolated construct."""
from __future__ import annotations
import argparse,json,uuid,sys,re
from pathlib import Path
from datetime import datetime,timezone
from collections import defaultdict,Counter

BASE=Path(__file__).resolve().parents[1]
CONFIG_PATH=Path(__file__).with_name('authentic_conditions.json')
RESULTS_DIR=Path(__file__).parent/'results'/'authentic'
REQUIRED=('support_resources','access_information','perceived_eligibility','missing_information','next_action','help_seeking_intention','reason','unsupported_assumptions')
CHOICES={'seek_now','seek_after_information','delay','avoid','unclear'}

def load_config(include_absent=False):
    cfg=json.loads(CONFIG_PATH.read_text())
    if include_absent:cfg['conditions'].append(cfg['optional_condition'])
    return cfg

def persona_beliefs(persona):
    thoughts=getattr(getattr(persona,'a_mem',None),'seq_thought',[]) or []
    entries=[str(x.description) for x in thoughts if getattr(x,'description',None)]
    if entries:return '\n'.join('- '+x for x in entries)
    return f'- {persona.scratch.innate}\n- {persona.scratch.learned}'

def prompt(persona,scenario,condition):
    text=condition['policy'] if condition['policy'].strip() else '[The provided syllabus excerpt contains no office-hours information.]'
    return f"""You are a simulated first-year computer science student called {persona.name}. Stay consistent with your established characteristics; do not act as a researcher or evaluator.

YOUR FOUNDATIONAL BELIEFS AND HABITS:
{persona_beliefs(persona)}

SCENARIO:
{scenario}

SYLLABUS EXCERPT:
{text}

React naturally without assuming any wording is a barrier or that the syllabus must be confusing. Distinguish what the excerpt actually says from assumptions. If a website, Blackboard, or scheduling information is referred to but not supplied, do not invent its contents. If the excerpt has no office-hours information, acknowledge that without assuming office hours are unavailable. No other course information is available.

Return ONLY JSON with these exact fields:
"support_resources": "Support routes explicitly mentioned, or None",
"access_information": "What you know about where/when/how to use support, grounded in the excerpt",
"perceived_eligibility": "Whether and why you believe help is appropriate for you, or Cannot tell",
"missing_information": "Relevant unanswered questions, or None",
"next_action": "Your realistic immediate next step in this situation",
"help_seeking_intention": "ONE of seek_now, seek_after_information, delay, avoid, unclear",
"reason": "A brief first-person explanation of your decision",
"unsupported_assumptions": "Any information you relied on that was not explicitly in the excerpt, or None".
Do not invent precise dates, rooms, schedules, policy restrictions, or available instructor behavior."""

def parse(raw):
    if isinstance(raw,dict):return raw
    s=str(raw or '').strip()
    s=re.sub(r'^```(?:json)?\s*|\s*```$','',s,flags=re.I)
    try:return json.loads(s)
    except ValueError:
        start,end=s.find('{'),s.rfind('}')
        if start>=0 and end>start:
            try:return json.loads(s[start:end+1])
            except ValueError:pass
    return {'parse_error':'Invalid JSON from model','raw_response':s}

def mock_response(condition):
    # Artificial pipeline fixture only; not a persona-dependent research observation.
    ref=condition['id']=='v2_website'
    absent=condition['id']=='v5_absent'
    return {'support_resources':'None' if absent else ('Office hours' if ref else 'Office hours / other stated routes'),
        'access_information':'No office hours described' if absent else ('Schedule is on a website' if ref else 'Use the support details in the excerpt'),
        'perceived_eligibility':'Cannot tell' if absent else 'Possibly appropriate',
        'missing_information':'Where to find support' if absent else ('The actual schedule' if ref else 'None'),
        'next_action':'Consult other course resources' if absent or ref else 'Ask for help using the described route',
        'help_seeking_intention':'seek_after_information' if absent or ref else 'seek_now',
        'reason':'MOCK ONLY — scripted response', 'unsupported_assumptions':'None'}

def run_experiment(trials=1,mock=False,include_absent=False,base_seed=42,save=True):
    if not isinstance(trials,int) or not 1<=trials<=20:raise ValueError('trials must be 1–20')
    config=load_config(include_absent)
    if not mock:
        if str(BASE) not in sys.path:sys.path.insert(0,str(BASE))
        from persona.persona import Persona
        from persona.prompt_template.gpt_structure import GPT_request, OLLAMA_GEN_MODEL, TEMPERATURE,NUM_CTX,NUM_PREDICT
        model=OLLAMA_GEN_MODEL
        generation={'temperature':TEMPERATURE,'num_ctx':NUM_CTX,'num_predict':NUM_PREDICT,'think':False,'base_seed':base_seed,'seed_strategy':'base_seed + trial - 1'}
    else:
        model='MOCK — synthetic'
        generation={'seed_strategy':'not applicable'}
    records=[]
    for trial in range(1,trials+1):
        for name in ('Abi','Tim'):
            for condition in config['conditions']:
                seed=base_seed+trial-1
                if mock:response=mock_response(condition); error=None
                else:
                    try:
                        persona=Persona(name,str(BASE/'personas'/name))
                        raw=GPT_request(prompt(persona,config['scenario'],condition),{'seed':seed})
                        response=parse(raw)
                        error=response.get('parse_error')
                    except Exception as exc:
                        response={'error':str(exc)};error=str(exc)
                valid=(all(k in response for k in REQUIRED) and response.get('help_seeking_intention') in CHOICES and all(isinstance(response.get(k),str) for k in REQUIRED))
                records.append({'trial':trial,'seed':None if mock else seed,'persona':name,'condition':condition['id'],'condition_label':condition['label'],'response':response,'valid':valid,'error':error})
    summary={}
    for condition in config['conditions']:
        relevant=[r for r in records if r['condition']==condition['id']]
        valid=[r for r in relevant if r['valid']]
        summary[condition['id']]={'n':len(relevant),'valid_n':len(valid),'intention_counts':dict(Counter(r['response']['help_seeking_intention'] for r in valid)),
            'by_persona':{name:dict(Counter(r['response']['help_seeking_intention'] for r in valid if r['persona']==name)) for name in ('Abi','Tim')}}
    run_id=uuid.uuid4().hex[:12]
    result={'run_id':run_id,'timestamp_utc':datetime.now(timezone.utc).isoformat(),'experiment_id':config['experiment_id'],
        'model':model,'synthetic_mock':mock,'generation':generation,'source_document':config['source_document'],
        'scenario':config['scenario'],'conditions':config['conditions'],'include_absent':include_absent,
        'trials':trials,'records':records,'summary':summary,'methodological_notes':[
        'Four source excerpts are authentic but vary on many dimensions. This study is descriptive and not an isolated causal test of clarity.',
        'Optional missing-office-hours condition is constructed, not drawn from the provided PDF.',
        'Model statements are simulated self-reports, not observed student behavior.',
        'Responses may be syntactically valid yet inaccurate. Independent human coding is required.',
        'Each call creates a fresh Persona object; no conversational memory is carried from one excerpt to another.',
        'Seed changes across trials but is matched across conditions within each trial; variability may remain model/hardware dependent.'
        ]}
    if save:
        RESULTS_DIR.mkdir(parents=True,exist_ok=True)
        path=RESULTS_DIR/(run_id+'.json')
        path.write_text(json.dumps(result,ensure_ascii=False,indent=2))
        result['saved_file']=str(path.relative_to(BASE))
    return result

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--trials',type=int,default=1)
    p.add_argument('--mock',action='store_true')
    p.add_argument('--include-absent',action='store_true')
    p.add_argument('--base-seed',type=int,default=42)
    args=p.parse_args()
    r=run_experiment(trials=args.trials,mock=args.mock,include_absent=args.include_absent,base_seed=args.base_seed)
    print(json.dumps({'run_id':r['run_id'],'model':r['model'],'summary':r['summary'],'saved_file':r.get('saved_file')},indent=2))
