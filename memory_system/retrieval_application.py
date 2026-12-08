"""V7 retrieval -> application observation experiment. Original v7.py is unchanged.

Run: python -m memory_system.retrieval_application --trials 3 --seed 42
Smoke: python -m memory_system.retrieval_application --mock --trials 1
"""
from __future__ import annotations
import argparse,csv,json,os,uuid
from pathlib import Path
from collections import Counter
from datetime import datetime,timezone
from barrier_experiments.refined_runner import BASE
from memory_system.run import (AFTER_SCENARIO,BEFORE_SCENARIO,CLARIFICATION,COURSES,DEFAULT_A,DEFAULT_B,NEXT_SCENARIO,generate,load_condition,load_reference)
from memory_system.store import MemoryStore,event,short_term,full_experience_context
from memory_system.v7 import freeform_generate,course_a_events,save,PERSONAS,compare
from memory_system.retrieval import retrieve
from memory_system.application import apply

VERSION='v7_observable_retrieval_application'


def run_one(seed=42, *, agents=PERSONAS, course_a=DEFAULT_A,course_b=DEFAULT_B,
            output_dir=None,mock=False,clarification=CLARIFICATION,api_url='http://localhost:11434'):
    if course_a==course_b:raise ValueError('course A and B must differ')
    if not clarification.strip():raise ValueError('clarification is blank')
    if any(name not in PERSONAS for name in agents):raise ValueError('unsupported agent')
    a,b=load_condition(course_a),load_condition(course_b)
    ref_dir=BASE/'integration'/'pilot_codings_v2_memory'
    pa,pb=load_reference(a,ref_dir),load_reference(b,ref_dir)
    root=Path(output_dir or BASE/'memory_system'/'results_retrieval_application')
    run_id=uuid.uuid4().hex[:12];directory=root/run_id
    records=[]
    for name in agents:
        store=MemoryStore(directory/'long_term_memories',name)
        first=short_term(COURSES[course_a],a['policy'],pa['classifications'],BEFORE_SCENARIO)
        initial=generate(name,first,[],seed=seed,mock=mock)
        pre=course_a_events(name,a['policy'],course_a,clarification,initial['response'],{})
        after=short_term(COURSES[course_a],a['policy'],pa['classifications'],AFTER_SCENARIO,recent_events=pre[:3])
        updated=generate(name,after,[],professor_text=clarification,seed=seed,mock=mock)
        events=course_a_events(name,a['policy'],course_a,clarification,initial['response'],updated['response'])
        for e in events:store.add(e)
        reflection=freeform_generate(name,store.read(),seed,mock=mock,api_url=api_url)
        r_event=event(name,COURSES[course_a],'agent_generated_reflection',reflection['text'],
                      event_id=name+'-a-self-reflection',origin='agent_authored_freeform_reflection' if not mock else 'MOCK',policy_id=course_a)
        r_event['source_event_ids']=[e['event_id'] for e in events];store.add(r_event)
        candidates=full_experience_context(store.retrieve(target_course=COURSES[course_b],limit=12))
        assert len(candidates)==5
        active_b=short_term(COURSES[course_b],b['policy'],pb['classifications'],NEXT_SCENARIO)
        baseline=generate(name,active_b,[],seed=seed,mock=mock)
        retrieval=retrieve(name,active_b,candidates,seed=seed,mock=mock)
        application=apply(name,active_b,retrieval['selected_events'],course_a_policy=a['policy'],
                          course_b_policy=b['policy'],seed=seed,mock=mock)
        assisted=application['agent_response']
        record={'persona':name,'seed':seed,'course_a_initial':initial,'course_a_updated':updated,
                'course_a_agent_reflection':reflection,'candidate_history':candidates,
                'retrieval':retrieval,'application':application,'course_b_no_memory':baseline,
                'comparison':compare(baseline,assisted,retrieval['selected_events']),
                'memory_file':str(store.path.relative_to(directory)),
                'human_review':{'retrieval_relevance':'','application_correctness':'','grounding':'','notes':''}}
        records.append(record)
    from persona.prompt_template.gpt_structure import OLLAMA_GEN_MODEL,TEMPERATURE,NUM_CTX,NUM_PREDICT
    data={'experiment_id':VERSION,'run_id':run_id,'seed':seed,'synthetic_mock':mock,
          'generated_utc':datetime.now(timezone.utc).isoformat(),
          'model_config':{'model':OLLAMA_GEN_MODEL,'temperature':TEMPERATURE,'num_ctx':NUM_CTX,'num_predict':NUM_PREDICT},
          'course_a':{'id':COURSES[course_a],'policy':a['policy'],'coding_status':pa['reference_status']},
          'professor_clarification':clarification,
          'course_b':{'id':COURSES[course_b],'policy':b['policy'],'coding_status':pb['reference_status']},
          'conditions':['course_b_no_memory','course_b_with_selected_retrieved_events'],
          'records':records,
          'limitations':['Selecting a past event is not proof that it affected Course B decisions.',
                         'Reported event application is self-report and can be inconsistent.',
                         'Prompt content differs between conditions, even at the same seed.',
                         'Synthetic agent intentions are not student behavior.',
                         'Course A experience and agent-authored prose may contain factual mistakes.',
                         'Retrieval uses persona-conditioned Qwen; persona effect is not isolated.',
                         'No extractor-generated lesson is supplied.']}
    save(directory/'retrieval_application.json',data)
    return data,directory


def run_trials(trials=3,seed=42,*,output_dir=None,mock=False,agents=PERSONAS,**kwargs):
    if not 1<=trials<=100:raise ValueError('trials must be between 1 and 100')
    rows=[];runs=[]
    for i in range(trials):
        result,folder=run_one(seed+i,output_dir=output_dir,mock=mock,agents=agents,**kwargs)
        runs.append({'seed':seed+i,'run_id':result['run_id'],'file':str(folder/'retrieval_application.json')})
        for record in result['records']:
            ret=record['retrieval'];obs=record['application']['application_observations'];comp=record['comparison'];flags=record['application']['review_flags']
            rows.append({'persona':record['persona'],'seed':seed+i,'run_id':result['run_id'],
                        'candidate_count':ret['candidate_event_count'],'selected_count':ret['selected_event_count'],
                        'selected_ids':' | '.join(ret['selected_event_ids']),
                        'retrieval_reason':ret['retrieval']['relevance_reason'],
                        'no_memory_action':comp['no_memory_action_category'],
                        'retrieval_assisted_action':comp['with_memory_action_category'],
                        'action_changed':not comp['same_action_category'],
                        'no_memory_intention':comp['no_memory_intention'],
                        'retrieval_assisted_intention':comp['with_memory_intention'],
                        'intention_changed':not comp['same_intention'],
                        'self_reported_memory_used':obs['self_reported_memory_used'],
                        'self_reported_applied_ids':' | '.join(obs['self_reported_applied_ids']),
                        'self_reported_influence':obs['memory_influence_self_report'],
                        'application_ids_valid':obs['applied_ids_valid'],
                        'course_b_fact_flag_count':len(flags['course_b_facts']),
                        'attribution_flag_count':len(flags['memory_attribution']),
                        'human_retrieval_relevance':'','human_application_correctness':'',
                        'human_grounding_review':'','human_notes':''})
    summary={'experiment_id':VERSION,'trials':trials,'records':len(rows),'synthetic_mock':mock,
             'runs':runs,'selected_event_count_total':sum(r['selected_count'] for r in rows),
             'no_memory_vs_assisted_action_changes':sum(r['action_changed'] for r in rows),
             'no_memory_vs_assisted_intention_changes':sum(r['intention_changed'] for r in rows),
             'self_reported_memory_use_count':sum(bool(r['self_reported_memory_used']) for r in rows),
             'by_persona':{name:{'n':len([r for r in rows if r['persona']==name]),
                                 'selection_counts':[r['selected_count'] for r in rows if r['persona']==name],
                                 'action_changes':sum(r['action_changed'] for r in rows if r['persona']==name)}
                           for name in sorted(set(r['persona'] for r in rows))},
             'interpretation_warning':'Selection, self-reported application, and behavioral differences measure different things; none by itself establishes causal memory use.'}
    output=Path(output_dir or BASE/'memory_system'/'results_retrieval_application')
    output.mkdir(parents=True,exist_ok=True)
    batch=uuid.uuid4().hex[:12];csvpath=output/f'retrieval_application_review_{batch}.csv';jsonpath=output/f'retrieval_application_summary_{batch}.json'
    with csvpath.open('w',encoding='utf-8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    save(jsonpath,summary)
    return {'csv_file':str(csvpath),'summary_file':str(jsonpath),'summary':summary,'rows':rows}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--trials',type=int,default=3);parser.add_argument('--seed',type=int,default=42)
    parser.add_argument('--output-dir',type=Path);parser.add_argument('--mock',action='store_true')
    parser.add_argument('--check-only',action='store_true')
    parser.add_argument('--agents',nargs='+',choices=PERSONAS,default=list(PERSONAS),help='Personas to run (default: Abi Tim Alex Charlie)')
    parser.add_argument('--ollama-url',default=os.getenv('OLLAMA_BASE_URL','http://localhost:11434'))
    args=parser.parse_args()
    a,b=load_condition(DEFAULT_A),load_condition(DEFAULT_B)
    reference=BASE/'integration'/'pilot_codings_v2_memory'
    load_reference(a,reference);load_reference(b,reference)
    if args.check_only:
        from persona.prompt_template.gpt_structure import OLLAMA_GEN_MODEL,NUM_CTX
        print(json.dumps({'ready':True,'model':OLLAMA_GEN_MODEL,'num_ctx':NUM_CTX,
              'course_a':a['id'],'course_b':b['id'],'agents':args.agents,'seeds':list(range(args.seed,args.seed+args.trials))},indent=2));return
    result=run_trials(trials=args.trials,seed=args.seed,output_dir=args.output_dir,mock=args.mock,api_url=args.ollama_url,agents=tuple(args.agents))
    print(json.dumps({'summary_file':result['summary_file'],'csv_file':result['csv_file'],
                      'records':len(result['rows']),'synthetic_mock':args.mock},indent=2))
if __name__=='__main__':main()
