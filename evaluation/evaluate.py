"""Evaluate an integrated pilot without fabricating accuracy or barrier metrics.

One policy can have many persona/trial records. Coded policy reference is provisional.
The output captures comparison context, schema issues, raw response fields,
and questions for future researcher annotation. No LLM calls.
"""
from __future__ import annotations
import argparse
from collections import Counter, defaultdict
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

FIELDS = ('support_resources','access_information','perceived_eligibility','missing_information',
          'help_willingness','preferred_channel','immediate_action','help_seeking_intention',
          'reason','unsupported_assumptions')
REVIEW_PROMPTS = {
 'HS-01':'Which help-seeking resources does the agent recognize or overlook?',
 'HS-02':'Does the agent identify where access information is provided?',
 'HS-03a':'Does the agent identify stated time, location, and access details without inventing them?',
 'HS-03b':'Does the agent correctly understand whether and how appointments are arranged?',
 'HS-04':'Does the agent understand the stated purpose of support?',
 'HS-05':'Does the agent understand which kinds of assistance are appropriate?',
 'HS-06':'Does the agent interpret any prerequisites for asking help correctly?',
 'HS-07':'Does the agent recognize any explicit invitation to seek help?',
}


def fingerprint(text):
    return hashlib.sha256(text.encode('utf-8')).hexdigest()


def evaluate_data(data):
    if not isinstance(data,dict): raise ValueError('Expected one integrated JSON object')
    refs=data.get('policy_references')
    records=data.get('agent_records')
    if not isinstance(refs,dict) or not isinstance(records,list):
        raise ValueError('Expected policy_references object and agent_records array; use an integrated pilot JSON')
    issues=[]
    if data.get('synthetic_mock'):issues.append('SYNTHETIC MOCK DATA: do not present as empirical agent observations')
    seen=set(); details=[]; groups=defaultdict(list)
    for n,r in enumerate(records):
        if not isinstance(r,dict):
            issues.append(f'record {n}: not an object');continue
        pid=r.get('policy_id'); persona=r.get('persona'); trial=r.get('trial')
        key=(pid,persona,trial)
        if key in seen: issues.append(f'duplicate agent observation {key}')
        seen.add(key)
        ref=refs.get(pid)
        if not isinstance(ref,dict):
            issues.append(f'record {n}: no policy reference for {pid!r}')
            continue
        source=ref.get('policy_text','')
        if not isinstance(source,str):source=''
        ph=fingerprint(source)
        if r.get('policy_sha256')!=ph:issues.append(f'record {n}: agent/reference source text fingerprint mismatch')
        if ref.get('policy_sha256')!=ph:issues.append(f'record {n}: reference source fingerprint mismatch')
        agent=r.get('agent') or {}
        response=agent.get('response') or {}
        if not isinstance(response,dict):response={}
        if not agent.get('schema_valid'):issues.append(f'record {n}: agent schema invalid')
        if not ref.get('schema_and_evidence_valid'):issues.append(f'record {n}: provisional coding failed schema/evidence checks')
        if agent.get('synthetic_mock') and not data.get('synthetic_mock'):
            issues.append(f'record {n}: agent is mock despite run marked nonmock')
        fields={k:response.get(k) for k in FIELDS}
        classifications=((ref.get('analysis') or {}).get('classifications') or {})
        rule_context={rid:{'policy_value':((classifications.get(rid) or {}).get('value')),
                           'source_evidence':((classifications.get(rid) or {}).get('evidence')),
                           'researcher_question':question,
                           'agent_rule_assessment':'not_assessed'}
                      for rid,question in REVIEW_PROMPTS.items()}
        flags=[]
        if ref.get('semantic_review_flags'):flags.append('Policy reference has semantic review warnings')
        if response.get('unsupported_assumptions'):flags.append('Agent self-reported unsupported assumptions')
        if not agent.get('schema_valid'):flags.append('Agent response failed schema validation')
        if not ref.get('schema_and_evidence_valid'):flags.append('Policy reference failed schema/evidence validation')
        # A conservative lexical prompt for human examination, not a factual judgment.
        support=response.get('support_resources')
        if isinstance(support,str) and support.strip().lower() in {'none','no support','not mentioned','not stated'} and 'office hours' in source.lower():
            flags.append('Review possible missed office-hours mention; lexical screening only')
        detail={'policy_id':pid,'persona':persona,'trial':trial,'seed':r.get('seed'),
                'policy_sha256':ph,'source_policy_text':source,
                'reference_status':'provisional_requires_human_review',
                'coding_source':ref.get('coding_source'),
                'coding_validation_errors':ref.get('validation_errors',[]),
                'coding_semantic_review_flags':ref.get('semantic_review_flags',[]),
                'agent_model':agent.get('agent_model'),
                'agent_schema_valid':bool(agent.get('schema_valid')),
                'agent_validation_errors':agent.get('validation_errors',[]),
                'agent_response':fields,'policy_rule_context':rule_context,
                'review_flags':flags,'interpretation_correctness':'not_assessed',
                'behavioral_appropriateness':'not_assessed','barrier_outcome':'not_assessed'}
        details.append(detail);groups[pid].append(detail)
    summaries=[]
    for pid in refs:
        members=groups.get(pid,[])
        valid=[x for x in members if x['agent_schema_valid']]
        by_persona={}
        for persona in sorted({x['persona'] for x in members if x['persona'] is not None}):
            subset=[x for x in valid if x['persona']==persona]
            by_persona[persona]={'observations':len(subset),
              'help_willingness_counts':dict(Counter(x['agent_response']['help_willingness'] for x in subset if isinstance(x['agent_response']['help_willingness'],str))),
              'intention_counts':dict(Counter(x['agent_response']['help_seeking_intention'] for x in subset if isinstance(x['agent_response']['help_seeking_intention'],str))),
              'action_counts':dict(Counter(x['agent_response']['immediate_action'] for x in subset if isinstance(x['agent_response']['immediate_action'],str))),
              'channel_counts':dict(Counter(x['agent_response']['preferred_channel'] for x in subset if isinstance(x['agent_response']['preferred_channel'],str)))}
        summaries.append({'policy_id':pid,'agent_record_count':len(members),'agent_valid_count':len(valid),
                          'persona_summaries':by_persona})
    return {'evaluation_version':'1.0','generated_utc':datetime.now(timezone.utc).isoformat(),
      'source_run_id':data.get('run_id'),'source_experiment_id':data.get('experiment_id'),
      'synthetic_mock':bool(data.get('synthetic_mock')),
      'evaluation_kind':'descriptive_comparison_only_no_correctness_scoring',
      'overall':{'policy_count':len(refs),'agent_record_count':len(records),
                 'paired_record_count':len(details),'valid_agent_records':sum(x['agent_schema_valid'] for x in details),
                 'issues':issues},'policy_summaries':summaries,'observations':details,
      'limitations':['Rule classifications are LLM-generated and provisional until human-reviewed.',
                     'No automatic determination of interpretation correctness, barrier presence, or student behavior validity.',
                     'Persona outputs are simulated intentions, not observations of real students.',
                     'Descriptive counts represent this sample only; trials are not independent human participants.',
                     'No new language model calls are made by the evaluator.']}


def write_outputs(source:Path,out_dir:Path):
    data=json.loads(source.read_text(encoding='utf-8'))
    result=evaluate_data(data)
    out_dir.mkdir(parents=True,exist_ok=True)
    stem=source.stem
    json_path=out_dir/(stem+'_evaluation.json')
    csv_path=out_dir/(stem+'_observations.csv')
    md_path=out_dir/(stem+'_review.md')
    json_path.write_text(json.dumps(result,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
    fieldnames=['policy_id','persona','trial','agent_schema_valid','reference_status','help_willingness',
                'preferred_channel','immediate_action','help_seeking_intention','perceived_eligibility',
                'support_resources','access_information','missing_information','review_flags']
    with csv_path.open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=fieldnames);writer.writeheader()
        for x in result['observations']:
            r=x['agent_response']
            writer.writerow({'policy_id':x['policy_id'],'persona':x['persona'],'trial':x['trial'],
              'agent_schema_valid':x['agent_schema_valid'],'reference_status':x['reference_status'],
              **{k:json.dumps(r[k],ensure_ascii=False) if isinstance(r[k],list) else r[k] for k in fieldnames if k in r},
              'review_flags':'; '.join(x['review_flags'])})
    lines=['# Integrated Pilot — Evaluation Review','',
           '**Status:** Descriptive output only. No correctness or barrier scores.','',
           f"Run: `{result['source_run_id']}` | Synthetic mock: `{result['synthetic_mock']}`",'',
           f"Paired records: {result['overall']['paired_record_count']} / {result['overall']['agent_record_count']}",
           f"Valid agent schemas: {result['overall']['valid_agent_records']}",'']
    if result['overall']['issues']:
        lines.extend(['## Data and pairing issues','']+['- '+issue for issue in result['overall']['issues']]+[''])
    for s in result['policy_summaries']:
        lines.extend([f"## Policy: {s['policy_id']}",'',f"Agent responses: {s['agent_record_count']} (valid: {s['agent_valid_count']})",''])
        for persona,v in s['persona_summaries'].items():
            lines.extend([f"**{persona}** — intention: `{v['intention_counts']}`; willingness: `{v['help_willingness_counts']}`; action: `{v['action_counts']}`",''])
        for x in result['observations']:
            if x['policy_id']!=s['policy_id']: continue
            a=x['agent_response'];lines.extend([f"### {x['persona']} · Trial {x['trial']}",'',
            f"- Recognized resources: {a['support_resources']}",f"- Access understanding: {a['access_information']}",
            f"- Eligibility: {a['perceived_eligibility']}",f"- Next action: {a['immediate_action']}",
            f"- Help-seeking intention: {a['help_seeking_intention']}",f"- Explanation: {a['reason']}",
            f"- Review flags: {', '.join(x['review_flags']) if x['review_flags'] else 'none from automated checks'}",''])
        lines.extend(['**Questions for team review:**','']+['- '+q for q in REVIEW_PROMPTS.values()]+[''])
    lines.extend(['## Interpretation cautions','']+['- '+x for x in result['limitations']]+[''])
    md_path.write_text('\n'.join(lines),encoding='utf-8')
    return result, [json_path,csv_path,md_path]


def main():
    p=argparse.ArgumentParser(description='Descriptively evaluate saved integrated JSON (no Qwen calls)')
    p.add_argument('--input',type=Path,required=True,help='integrated run JSON')
    p.add_argument('--output-dir',type=Path,default=Path('evaluation/results'))
    a=p.parse_args()
    result,files=write_outputs(a.input,a.output_dir)
    print(json.dumps({'overall':result['overall'],'outputs':[str(p) for p in files]},indent=2))

if __name__=='__main__':main()
