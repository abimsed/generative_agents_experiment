"""V7 A->B->C extension. Run with: python -m memory_system.three_course --trials 3 --seed 54

Course C is the user-supplied excerpt, not a coded/authenticity-verified source. No
lesson extractor, memory algorithm change, or mandatory memory application.
"""
from __future__ import annotations
import argparse
import csv
import json
import os
import uuid
from pathlib import Path
from datetime import datetime, timezone

from barrier_experiments.refined_runner import BASE
from memory_system.run import (AFTER_SCENARIO, BEFORE_SCENARIO, CLARIFICATION, COURSES,
    DEFAULT_A, DEFAULT_B, NEXT_SCENARIO, generate, load_condition, load_reference)
from memory_system.store import MemoryStore, event, short_term, full_experience_context
from memory_system.v7 import PERSONAS, course_a_events, freeform_generate, save, compare
from memory_system.retrieval import retrieve
from memory_system.application import apply

VERSION = 'v7_three_course_accumulated_experience'
COURSE_B_CLARIFICATION = (
    'For CS102, my regular office hours are Monday, Wednesday, and Friday at 10:00 AM '
    'in CS Building, Room 209. You may attend during these scheduled hours without '
    'making an appointment. If you cannot attend during those times, please contact '
    'me to arrange another meeting. Office hours are available for questions about '
    'assignments, course concepts, or anything you are having difficulty understanding. '
    'You do not need to finish an assignment or have a specific problem prepared '
    'before attending. These arrangements apply to CS102; other courses may have '
    'different procedures.'
)
# Preserve the supplied wording, including the future-tense calendar promise.
COURSE_C_TEXT = '''Teaching Assistants (T.A.s), TEAM Mentors and the instructor will be available for oﬃce hours through Zoom to help you with your assignments and answer questions about the course material.

Note that this term we will be oﬀering three diﬀerent types of oﬃce hours:

• Small group oﬃce hours oﬀered by the TA/TEAM mentor assigned to your group. These will be weekly oﬃce hours scheduled within your groups based on yours and the TA/TEAM Mentor personal availability.

• Individual (first come first serve, through the use of a waiting room) oﬃce hours. The schedule of these oﬃce hours will be set at the beginning of the semester and shared with all of you. You should feel free to attend as many as these oﬃce hours as you want, and which ever one best fit with your schedule.

• Open oﬃce hours: weekly oﬃce hours led by 1 TA which will focus on reviewing questions from the quizzes or FAQ regarding assignments.

A link to a Google calendar with everyone’s oﬃce hours will be shared with you on Blackboard'''
COURSE_C_ID='CS103'
COURSE_C_POLICY_ID='user_supplied_zoom_formats'
SCENARIO_C=('It is before the first day of CS103, a different course with a different '
    'instructor/support team. You have not opened Blackboard or the promised calendar '
    'and have not attended any Zoom sessions for CS103. Read the CURRENT excerpt. '
    'Explain what is explicitly stated, which logistics are still pending, which '
    'type(s) of support might suit you and your next intended help-seeking step. '
    'Do not treat previous courses’ appointment or attendance policies as CS103 facts.')
SCENARIO_B_UPDATED=('It is the first day of CS102. The CS102 professor has now '
    'offered the clarification shown below. Update your CS102 understanding, '
    'perceived eligibility and intended action. Earlier CS101 rules do not apply.')


def _events_b(name, policy, initial, updated):
    """B initial is the memory-assisted B response, preserving one B trajectory."""
    b=COURSES[DEFAULT_B]; pid=DEFAULT_B
    return [
        event(name,b,'syllabus_exposure',policy,event_id=f'{name}-b-policy',origin='authentic_syllabus_excerpt',policy_id=pid),
        event(name,b,'agent_reflection',json.dumps(initial,ensure_ascii=False),event_id=f'{name}-b-initial',origin='qwen_agent_response',takeaway=initial.get('first_person_reflection',''),policy_id=pid),
        event(name,b,'professor_clarification',COURSE_B_CLARIFICATION,event_id=f'{name}-b-professor',origin='constructed_professor_intervention',policy_id=pid),
        event(name,b,'agent_reflection',json.dumps(updated,ensure_ascii=False),event_id=f'{name}-b-updated',origin='qwen_agent_response',takeaway=updated.get('first_person_reflection',''),policy_id=pid),
    ]


def _reflection(name, store, seed, course, mock, api_url):
    # Course B reflection uses only B events; prior Course A history remains in store.
    prior=[x for x in store.read() if x['course_id']==course]
    reflection=freeform_generate(name,prior,seed,mock=mock,api_url=api_url)
    suffix='a' if course==COURSES[DEFAULT_A] else 'b'
    e=event(name,course,'agent_generated_reflection',reflection['text'],
            event_id=f'{name}-{suffix}-self-reflection',
            origin='agent_authored_freeform_reflection' if not mock else 'MOCK',
            policy_id=DEFAULT_A if suffix=='a' else DEFAULT_B)
    e['source_event_ids']=[x['event_id'] for x in prior]
    store.add(e)
    return reflection


def _review_row(record, run_id):
    row={'seed':record['seed'],'persona':record['persona'],'run_id':run_id}
    for condition,key in [('none','course_c_no_memory'),('a','course_c_a_memory'),('ab','course_c_ab_memory')]:
        item=record[key]; r=item['response']['response']
        row.update({f'{condition}_selected_count':item['retrieval']['selected_event_count'] if item['retrieval'] else 0,
                    f'{condition}_selected_ids':' | '.join(item['retrieval']['selected_event_ids']) if item['retrieval'] else '',
                    f'{condition}_action':r['action_category'],f'{condition}_intention':r['help_seeking_intention'],
                    f'{condition}_memory_used':r['memory_used'],
                    f'{condition}_recalled_ids':' | '.join(r['recalled_event_ids'])})
    for cond in ('a','ab'):
        r=record['comparisons'][cond]
        row[f'{cond}_action_changed']=not r['same_action_category']
        row[f'{cond}_intention_changed']=not r['same_intention']
    row.update({'human_grounding':'','human_retrieval_relevance':'','human_memory_application':'',
                'human_appropriate_nonuse':'','human_notes':''})
    return row


def run_one(seed=54, *, agents=PERSONAS,output_dir=None,mock=False,api_url='http://localhost:11434'):
    if not agents or any(n not in PERSONAS for n in agents):raise ValueError('unknown/empty agent selection')
    a,b=load_condition(DEFAULT_A),load_condition(DEFAULT_B)
    refs=BASE/'integration'/'pilot_codings_v2_memory'
    pa,pb=load_reference(a,refs),load_reference(b,refs)
    root=Path(output_dir or BASE/'memory_system'/'results_three_course')
    run_id=uuid.uuid4().hex[:12]
    directory=root/run_id
    records=[]
    for name in agents:
        store=MemoryStore(directory/'long_term_memories',name)
        # Course A: existing V7 sequence, no prior memory.
        active_a=short_term(COURSES[DEFAULT_A],a['policy'],pa['classifications'],BEFORE_SCENARIO)
        a_initial=generate(name,active_a,[],seed=seed,mock=mock)
        pre=course_a_events(name,a['policy'],DEFAULT_A,CLARIFICATION,a_initial['response'],{})
        active_a_updated=short_term(COURSES[DEFAULT_A],a['policy'],pa['classifications'],AFTER_SCENARIO,recent_events=pre[:3])
        a_updated=generate(name,active_a_updated,[],professor_text=CLARIFICATION,seed=seed,mock=mock)
        for e in course_a_events(name,a['policy'],DEFAULT_A,CLARIFICATION,a_initial['response'],a_updated['response']):store.add(e)
        a_reflection=_reflection(name,store,seed,COURSES[DEFAULT_A],mock,api_url)
        history_a=full_experience_context(store.read())
        assert len(history_a)==5

        # Course B: generate A-assisted initial B interpretation, then B professor clarification.
        active_b=short_term(COURSES[DEFAULT_B],b['policy'],pb['classifications'],NEXT_SCENARIO)
        b_baseline=generate(name,active_b,[],seed=seed,mock=mock)
        b_retrieval=retrieve(name,active_b,history_a,seed=seed,mock=mock)
        b_application=apply(name,active_b,b_retrieval['selected_events'],course_a_policy=a['policy'],
                            course_b_policy=b['policy'],seed=seed,mock=mock)
        b_initial=b_application['agent_response']
        pre_b=_events_b(name,b['policy'],b_initial['response'],b_initial['response'])
        active_b_updated=short_term(COURSES[DEFAULT_B],b['policy'],pb['classifications'],SCENARIO_B_UPDATED,
                                    recent_events=pre_b[:3])
        b_updated=generate(name,active_b_updated,b_retrieval['selected_events'],
                           professor_text=COURSE_B_CLARIFICATION,seed=seed,mock=mock)
        for e in _events_b(name,b['policy'],b_initial['response'],b_updated['response']):store.add(e)
        b_reflection=_reflection(name,store,seed,COURSES[DEFAULT_B],mock,api_url)
        history_ab=full_experience_context(store.read())
        assert len(history_ab)==10 and len(history_a)==5
        assert all(e['agent_id']==name for e in history_ab)

        # Course C: independent paired conditions; same frozen histories, current policy and seed.
        active_c=short_term(COURSE_C_ID,COURSE_C_TEXT,{},SCENARIO_C)
        c_none=generate(name,active_c,[],seed=seed,mock=mock)
        conditions={}; comparisons={}
        for key, candidates in [('a',history_a),('ab',history_ab)]:
            selection=retrieve(name,active_c,candidates,seed=seed,mock=mock)
            applied=apply(name,active_c,selection['selected_events'],course_a_policy=a['policy']+'\n'+b['policy'],
                          course_b_policy=COURSE_C_TEXT,seed=seed,mock=mock)
            conditions[key]={'retrieval':selection,'application':applied,'response':applied['agent_response']}
            comparisons[key]=compare(c_none,applied['agent_response'],selection['selected_events'])
        record={'persona':name,'seed':seed,
            'course_a':{'initial':a_initial,'updated':a_updated,'reflection':a_reflection},
            'course_b':{'no_memory':b_baseline,'retrieval':b_retrieval,'initial_with_a_memory':b_initial,
                        'application':b_application,'updated_after_professor':b_updated,'reflection':b_reflection},
            'course_c_no_memory':{'retrieval':None,'response':c_none},
            'course_c_a_memory':conditions['a'],'course_c_ab_memory':conditions['ab'],
            'comparisons':comparisons,'candidate_event_ids_a':[x['event_id'] for x in history_a],
            'candidate_event_ids_ab':[x['event_id'] for x in history_ab],
            'memory_file':str(store.path.relative_to(directory)),
            'human_review':{'grounding':'','retrieval_relevance':'','appropriate_application_or_nonuse':'','notes':''}}
        records.append(record)
    from persona.prompt_template.gpt_structure import OLLAMA_GEN_MODEL,TEMPERATURE,NUM_CTX,NUM_PREDICT
    data={'experiment_id':VERSION,'run_id':run_id,'seed':seed,'synthetic_mock':mock,
          'generated_utc':datetime.now(timezone.utc).isoformat(),
          'model_config':{'model':OLLAMA_GEN_MODEL,'temperature':TEMPERATURE,'num_ctx':NUM_CTX,'num_predict':NUM_PREDICT},
          'course_a':{'id':COURSES[DEFAULT_A],'policy':a['policy'],'coding_status':pa['reference_status'],
                      'professor_clarification':CLARIFICATION,'clarification_provenance':'constructed'},
          'course_b':{'id':COURSES[DEFAULT_B],'policy':b['policy'],'coding_status':pb['reference_status'],
                      'professor_clarification':COURSE_B_CLARIFICATION,'clarification_provenance':'constructed'},
          'course_c':{'id':COURSE_C_ID,'policy':COURSE_C_TEXT,'policy_provenance':'user_supplied_excerpt',
                      'coding_status':'not_coded_no_rule_classification_supplied'},
          'course_c_conditions':['none','course_a_only','course_a_plus_course_b'],
          'history_branching':'Course B history is generated once per agent/seed and held fixed across Course C conditions.',
          'records':records,
          'limitations':['The fixed history isolates Course C memory condition within a run, not across reruns.',
                         'No observed student actions: actions are generated intentions.',
                         'Memory application is optional; identical actions or no memory are not automatically failure.',
                         'B initial state follows A-assisted interpretation, so the A-only condition excludes B events but cannot remove potential effects of A on the generated B history.',
                         'The Course C excerpt contains no actual calendar URL, meeting link or dates. Do not invent them.',
                         'Source classification for Course C is absent; policy_classifications is intentionally empty.',
                         'Selection limit remains five events in both memory conditions (10 candidates in A+B).']}
    save(directory/'three_course.json',data)
    return data,directory


def run_trials(trials=3,seed=54,*,output_dir=None,agents=PERSONAS,mock=False,api_url='http://localhost:11434'):
    if not 1<=trials<=100:raise ValueError('trials must be 1..100')
    output=Path(output_dir or BASE/'memory_system'/'results_three_course')
    rows=[];runs=[]
    for i in range(trials):
        data,folder=run_one(seed+i,agents=agents,output_dir=output,mock=mock,api_url=api_url)
        runs.append({'seed':seed+i,'run_id':data['run_id'],'file':str(folder/'three_course.json')})
        rows.extend(_review_row(r,data['run_id']) for r in data['records'])
    summary={'experiment_id':VERSION,'trials':trials,'records':len(rows),'synthetic_mock':mock,'runs':runs,
        'conditions':['none','a','ab'],
        'course_c_actions_changed_vs_none':{k:sum(r[f'{k}_action_changed'] for r in rows) for k in ('a','ab')},
        'course_c_intentions_changed_vs_none':{k:sum(r[f'{k}_intention_changed'] for r in rows) for k in ('a','ab')},
        'course_c_retrieval_counts':{k:sum(int(r[f'{k}_selected_count']) for r in rows) for k in ('a','ab')},
        'by_persona':{n:{'cases':sum(r['persona']==n for r in rows),
                         'a_selection_counts':[r['a_selected_count'] for r in rows if r['persona']==n],
                         'ab_selection_counts':[r['ab_selected_count'] for r in rows if r['persona']==n]}
                      for n in sorted(set(r['persona'] for r in rows))},
        'interpretation_warning':'Retrieval, explicit reference, justified application and appropriate non-use are distinct. Do not score increased retrieval or changed action as intrinsic success.'}
    output.mkdir(parents=True,exist_ok=True)
    token=uuid.uuid4().hex[:12]
    summ=output/f'three_course_summary_{token}.json'; review=output/f'three_course_review_{token}.csv'
    save(summ,summary)
    with review.open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    return {'summary_file':str(summ),'review_file':str(review),'summary':summary}


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--trials',type=int,default=3)
    ap.add_argument('--seed',type=int,default=54)
    ap.add_argument('--agents',nargs='+',choices=PERSONAS,default=list(PERSONAS))
    ap.add_argument('--output-dir',type=Path)
    ap.add_argument('--mock',action='store_true')
    ap.add_argument('--check-only',action='store_true')
    ap.add_argument('--ollama-url',default=os.getenv('OLLAMA_BASE_URL','http://localhost:11434'))
    args=ap.parse_args()
    a,b=load_condition(DEFAULT_A),load_condition(DEFAULT_B)
    refdir=BASE/'integration'/'pilot_codings_v2_memory'
    load_reference(a,refdir);load_reference(b,refdir)
    if args.check_only:
        from persona.prompt_template.gpt_structure import OLLAMA_GEN_MODEL,NUM_CTX
        print(json.dumps({'ready':True,'agents':args.agents,'seeds':list(range(args.seed,args.seed+args.trials)),
            'model':OLLAMA_GEN_MODEL,'num_ctx':NUM_CTX,'course_c_id':COURSE_C_ID,
            'course_c_excerpt':COURSE_C_TEXT,'conditions':['none','a','ab']},indent=2,ensure_ascii=False))
        return
    result=run_trials(args.trials,args.seed,output_dir=args.output_dir,agents=tuple(args.agents),mock=args.mock,api_url=args.ollama_url)
    print(json.dumps(result,indent=2,ensure_ascii=False))

if __name__=='__main__':main()
