"""Offline comparison of supplied model outputs to a provisional researcher review draft.

Does NOT call Ollama. Differences are research review items, not established mistakes.
"""
import argparse
import json
from pathlib import Path
from .validator import load_rules, validate_analysis, compare_to_reference, semantic_review_flags

ROOT=Path(__file__).resolve().parents[1]

def main():
    p=argparse.ArgumentParser()
    p.add_argument('files',nargs='+',type=Path,help='Existing *_coded.json results')
    p.add_argument('--output',type=Path,default=ROOT/'rules'/'reference_comparison.json')
    args=p.parse_args()
    refs=json.loads((ROOT/'rules'/'reference_review_draft.json').read_text(encoding='utf-8'))
    rule_config=load_rules()
    data={'reference_status':refs['status'],'note':'Difference is not proof of classification error; human review required', 'policies':[]}
    for path in args.files:
        doc=json.loads(path.read_text(encoding='utf-8'))
        policy_id=doc['policy_id']
        if policy_id not in refs['policies']:
            print('Skipped, no reference:',policy_id);continue
        answer=doc['analysis']
        errors=validate_analysis(answer,rule_config,doc['policy_text'])
        disagreements=compare_to_reference(answer,refs['policies'][policy_id]['classifications'])
        item={'policy_id':policy_id,'source_file':path.name,'schema_and_evidence_valid':not errors,
              'validation_errors':errors,'semantic_review_flags':semantic_review_flags(answer,doc['policy_text']),
              'reference_differences':disagreements,'difference_count':len(disagreements)}
        data['policies'].append(item)
        print(f'{policy_id}: {len(disagreements)} draft-reference differences, {len(errors)} format/evidence errors')
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print('Saved',args.output)

if __name__=='__main__': main()
