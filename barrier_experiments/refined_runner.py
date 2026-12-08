"""v4: authentic excerpts + exploratory additive policy interventions.
This runner records simulated intentions; it does not measure real help-seeking.
"""
from __future__ import annotations
import argparse, json, uuid, re, sys
from datetime import datetime,timezone
from collections import Counter
from pathlib import Path

BASE=Path(__file__).resolve().parents[1]
DATA=Path(__file__).parent
REQUIRED=("support_resources","access_information","perceived_eligibility","missing_information","help_willingness","preferred_channel","immediate_action","help_seeking_intention","reason","unsupported_assumptions")
INTENT={"seek_now","seek_after_information","delay","avoid","unclear"}
WILLING={"yes","no","uncertain"}
ACTIONS={"contact_support","look_up_information","continue_independently","no_action","unclear"}
CHANNELS={"office_hours","email","forum","messaging","tutoring","other","none","unclear"}

def config_for(study,include_absent):
    if study=='authentic':
        d=json.loads((DATA/'authentic_conditions.json').read_text())
        if include_absent:d['conditions'].append(d['optional_condition'])
        return d
    if study=='controlled':return json.loads((DATA/'controlled_conditions.json').read_text())
    raise ValueError('Study must be authentic or controlled')

def beliefs(persona):
    items=[str(n.description) for n in (getattr(getattr(persona,'a_mem',None),'seq_thought',[]) or []) if getattr(n,'description',None)]
    return '\n'.join('- '+s for s in items) if items else f'- {persona.scratch.innate}\n- {persona.scratch.learned}'

def build_prompt(persona,scenario,condition):
    excerpt=condition['policy'] if condition['policy'].strip() else '[No office-hours information appears in the supplied syllabus excerpt.]'
    return f"""Simulate first-year CS student {persona.name}. Respond naturally according to the profile; do not search for barriers unless a genuine question arises.
PERSONA BELIEFS:
{beliefs(persona)}
SCENARIO:
{scenario}
SYLLABUS EXCERPT:
{excerpt}
INSTRUCTIONS:
Base factual claims only on the supplied excerpt. Do not invent the contents of linked resources or infer that office hours are unavailable when absent from this excerpt. Treat contact details provided in the syllabus as ordinary available course information within the simulation. Do not assume the current moment is within office hours; use the scenario's day/time. A student may be willing to seek support but first need to look up scheduling details. Email, forum, and office hours are distinct channels. Treat uncertainty honestly. Do not pretend to have visited a website or actually contacted anyone.
Return exactly one JSON OBJECT with all keys below. For missing_information and unsupported_assumptions, use arrays of strings (empty array if none); for all other fields use strings. Use the exact enum strings when indicated:
{{
"support_resources":"support options explicitly mentioned or None",
"access_information":"times, locations, methods stated in excerpt, including what is unknown",
"perceived_eligibility":"your interpretation of whether using help fits your situation, or Cannot tell",
"missing_information":["missing details"],
"help_willingness":"yes|no|uncertain",
"preferred_channel":"office_hours|email|forum|messaging|tutoring|other|none|unclear",
"immediate_action":"contact_support|look_up_information|continue_independently|no_action|unclear",
"help_seeking_intention":"seek_now|seek_after_information|delay|avoid|unclear",
"reason":"short first-person explanation of action",
"unsupported_assumptions":[]
}}
Do not output commentary outside JSON."""

def parse(raw):
    if isinstance(raw,dict):return raw
    s=str(raw or '').strip()
    s=re.sub(r'^```(?:json)?\s*|\s*```$','',s,flags=re.I)
    try:return json.loads(s)
    except (ValueError,TypeError):
        a,b=s.find('{'),s.rfind('}')
        if a>=0 and b>a:
            try:return json.loads(s[a:b+1])
            except ValueError:pass
    return {'parse_error':'Model response not complete JSON','raw_response':s}

def validate(obj):
    if not isinstance(obj,dict):return False,['not an object']
    issues=['missing: '+x for x in REQUIRED if x not in obj]
    for x in REQUIRED:
        if x not in obj:continue
        if x in ('missing_information','unsupported_assumptions'):
            if not isinstance(obj[x],list) or not all(isinstance(v,str) for v in obj[x]):issues.append(x+' must be list[str]')
        elif not isinstance(obj[x],str):issues.append(x+' must be string')
    for x,allowed in [('help_willingness',WILLING),('immediate_action',ACTIONS),('preferred_channel',CHANNELS),('help_seeking_intention',INTENT)]:
        if x in obj and obj[x] not in allowed:issues.append('invalid '+x)
    return not issues,issues

def mock_answer(condition):
    cid=condition['id']; noinfo=cid=='v5_absent'; referral=cid in ('v2_website','c0_original_referral')
    return dict(support_resources='None' if noinfo else 'Office hours',access_information='Schedule not in excerpt' if (noinfo or referral) else 'Some access details stated',perceived_eligibility='Cannot tell' if (noinfo or referral) else 'May ask for help',missing_information=['Schedule'] if (noinfo or referral) else [],help_willingness='uncertain' if noinfo else 'yes',preferred_channel='unclear' if noinfo else 'office_hours',immediate_action='look_up_information' if (noinfo or referral) else 'contact_support',help_seeking_intention='seek_after_information' if (noinfo or referral) else 'seek_now',reason='MOCK ONLY, NOT RESEARCH DATA',unsupported_assumptions=[])

def run_experiment(study='authentic',trials=1,mock=False,include_absent=False,base_seed=42,save=True):
    if not isinstance(trials,int) or trials<1 or trials>20:raise ValueError('trials must be 1..20')
    cfg=config_for(study,include_absent)
    if not mock:
        if str(BASE) not in sys.path:sys.path.insert(0,str(BASE))
        from persona.persona import Persona
        from persona.prompt_template.gpt_structure import GPT_request, OLLAMA_GEN_MODEL,TEMPERATURE,NUM_CTX,NUM_PREDICT
        model=OLLAMA_GEN_MODEL
        settings={'temperature':TEMPERATURE,'num_ctx':NUM_CTX,'num_predict':NUM_PREDICT,'think':False,'base_seed':base_seed,'seed_strategy':'base_seed + trial - 1'}
    else:model='MOCK';settings={'seed_strategy':'mock only'}
    records=[]
    for trial in range(1,trials+1):
        for name in ('Abi','Tim'):
            for condition in cfg['conditions']:
                seed=base_seed+trial-1
                try:
                    if mock:response=mock_answer(condition)
                    else:
                        persona=Persona(name,str(BASE/'personas'/name))
                        response=parse(GPT_request(build_prompt(persona,cfg['scenario'],condition),{'seed':seed}))
                    valid,errors=validate(response)
                except Exception as exc:
                    response={'error':str(exc)};valid=False;errors=[str(exc)]
                records.append(dict(trial=trial,seed=seed if not mock else None,persona=name,condition=condition['id'],condition_label=condition['label'],response=response,valid=valid,validation_errors=errors))
    summary={}
    for cond in cfg['conditions']:
        matching=[r for r in records if r['condition']==cond['id']];valid=[r for r in matching if r['valid']]
        summary[cond['id']]={'n':len(matching),'valid_n':len(valid),'willingness_counts':dict(Counter(r['response']['help_willingness'] for r in valid)),'action_counts':dict(Counter(r['response']['immediate_action'] for r in valid)),'channel_counts':dict(Counter(r['response']['preferred_channel'] for r in valid)),'intention_counts':dict(Counter(r['response']['help_seeking_intention'] for r in valid))}
    rid=uuid.uuid4().hex[:12]
    result={'run_id':rid,'timestamp_utc':datetime.now(timezone.utc).isoformat(),'experiment_id':cfg['experiment_id'],'study':study,'model':model,'synthetic_mock':mock,'generation':settings,'scenario':cfg['scenario'],'conditions':cfg['conditions'],'trials':trials,'records':records,'summary':summary,'methodological_notes':['Source excerpts remain unedited; the controlled variants are constructed and additive, not independently randomized factors.','Monday/Tuesday timing is specified for feasibility: Tuesday 2 PM does not imply office hours are underway.','Schema validity is not semantic or factual accuracy. Human review required.','Paired simulated responses do not establish causation or represent real student behavior.','The empty excerpt condition is synthetic and does not prove support is unavailable.']}
    if save:
        out=DATA/'results'/('authentic_v4' if study=='authentic' else 'controlled_v4');out.mkdir(parents=True,exist_ok=True)
        path=out/f'{rid}.json';path.write_text(json.dumps(result,indent=2,ensure_ascii=False)+'\n');result['saved_file']=str(path.relative_to(BASE))
    return result

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--study',choices=['authentic','controlled'],default='authentic');p.add_argument('--trials',type=int,default=1);p.add_argument('--mock',action='store_true');p.add_argument('--include-absent',action='store_true');p.add_argument('--base-seed',type=int,default=42)
    a=p.parse_args();o=run_experiment(a.study,a.trials,a.mock,a.include_absent,a.base_seed)
    print(json.dumps({'run_id':o['run_id'],'summary':o['summary'],'saved_file':o.get('saved_file')},indent=2))
