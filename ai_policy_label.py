"""Independent AI-policy syllabus coding with Ollama. No persona or HS rule changes."""
from __future__ import annotations
import argparse
import csv
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parent
RULES_CSV = ROOT / 'ai_policy_rules.csv'


def rules_from_csv(path: Path):
    rules = []
    for row in csv.reader(path.open(encoding='utf-8-sig', newline='')):
        if len(row) < 3 or not row[0].strip().startswith('AI - '):
            continue
        rule_id = row[0].strip().replace(' ', '')
        # Preserve the rule's original vocabulary; separate comma lists and terminal 'or'.
        criteria = row[2].strip()
        parts = [part.strip() for part in criteria.replace(', or ', ', ').split(',') if part.strip()]
        if len(parts) == 1 and ' or ' in parts[0]:
            parts = [part.strip() for part in parts[0].split(' or ') if part.strip()]
        # "Activity-specific rules stated or not stated" and "Requirement stated or not stated".
        if parts and parts[-1].lower().endswith(' or not stated'):
            head = parts[-1][:-len(' or not stated')].strip()
            parts = parts[:-1] + [head, 'not stated']
        rules.append({'id': rule_id, 'question': row[1].strip(), 'allowed_values': parts})
    if len(rules) != 8:
        raise ValueError(f'Expected 8 AI rules from {path}, found {len(rules)}. Check CSV format.')
    return rules


def prompt_for(text: str, rules: list[dict]):
    schema = {r['id']: {'values': ['not stated'], 'evidence': []} for r in rules}
    system = (
        'You are an independent university syllabus AI-policy coder, NOT a student persona. '
        'Classify ONLY the supplied excerpt using precisely the listed rule IDs and the allowed values. '
        'Return only valid JSON with top-level "classifications"; for EVERY rule, give "values" as an array of strings '
        'and "evidence" as an array of exact continuous quotations copied verbatim from the excerpt. '
        'Preserve the permitted label spelling and case as provided; do not invent categories. '
        'Multiple labels can be chosen when independently supported by the text. '
        'Select "not stated" ONLY if no substantive category is supported, and NEVER together with another category. '
        'For AI-02, represent permission exactly as written; avoid treating conditional use as unconditional permission, '
        'and flag potential ambiguity in your reasoning notes outside the labels only if a notes field is used. '
        'For AI-01, "external reference" means the syllabus explicitly points to an external AI policy; '
        '"Present" means an AI-policy statement is itself included in the excerpt. Both may apply. '
        'For AI-03, activity-specific rules must be explicitly stated. '
        'For AI-04a, do not infer disclosure merely from documentation or citation unless explicitly required. '
        'For AI-04b, select each explicitly required documentation form separately. '
        'For AI-05a, verifying AI output means explicitly checking accuracy/correctness; '
        'for AI-05b, responsibility/accountability must be explicitly stated. '
        'For AI-06, do not invent penalties; separately code explicit consequences and references to institutional policy. '
        'Every substantive selected label must have supporting evidence: quote a continuous, literally identical snippet '
        'of the excerpt (no ellipses, paraphrases, or fabricated quotes). '
        'For "not stated", evidence must be []. Do not interpret lack of text as institutional absence. '
        'Missing text may be a limitation of the excerpt. Return JSON only.'
    )
    user = ('CODING RULES FROM RESEARCH TEAM:\n' + json.dumps(rules, ensure_ascii=False, indent=2)
            + '\nRESPONSE SHAPE (illustrative; do not copy the answers):\n'
            + json.dumps({'classifications': schema}, ensure_ascii=False, indent=2)
            + '\nSYLLABUS EXCERPT:\n' + text)
    return [{'role':'system','content':system}, {'role':'user','content':user}]


def validate(answer, rules, text):
    errors=[]
    c = answer.get('classifications') if isinstance(answer,dict) else None
    if not isinstance(c,dict):
        return ['Missing classifications object']
    for rule in rules:
        rid=rule['id']; obj=c.get(rid)
        if not isinstance(obj,dict):
            errors.append(f'{rid}: missing result'); continue
        values=obj.get('values'); evidence=obj.get('evidence')
        if not isinstance(values,list) or not values or not all(isinstance(x,str) for x in values):
            errors.append(f'{rid}: values must be a nonempty string array'); continue
        invalid=[v for v in values if v not in rule['allowed_values']]
        if invalid: errors.append(f'{rid}: invalid values {invalid}')
        if len(values)!=len(set(values)): errors.append(f'{rid}: duplicate labels')
        if 'not stated' in values and len(values)>1: errors.append(f'{rid}: not stated combined with other values')
        if not isinstance(evidence,list) or not all(isinstance(q,str) for q in evidence):
            errors.append(f'{rid}: evidence must be string array'); continue
        for q in evidence:
            if not q or q not in text:
                errors.append(f'{rid}: quotation not found verbatim in source: {q[:65]!r}')
        if any(v!='not stated' for v in values) and not evidence:
            errors.append(f'{rid}: substantive classification without quotation')
        if values==['not stated'] and evidence:
            errors.append(f'{rid}: not stated should have no quotation')
    extra=set(c)-{r['id'] for r in rules}
    if extra: errors.append(f'Unknown rule IDs: {sorted(extra)}')
    return errors


def ollama(messages, model, url, seed, ctx, predict, timeout):
    payload={'model':model,'stream':False,'think':False,'format':'json',
             'messages':messages,'options':{'temperature':0.2,'num_ctx':ctx,'num_predict':predict,'seed':seed}}
    req=Request(url.rstrip('/')+'/api/chat', data=json.dumps(payload).encode(),headers={'Content-Type':'application/json'})
    with urlopen(req,timeout=timeout) as response:
        data=json.load(response)
    return json.loads(data['message']['content'])


def classify(text, rules, args):
    messages=prompt_for(text,rules)
    response=ollama(messages,args.model,args.ollama_url,args.seed,args.num_ctx,args.num_predict,args.timeout)
    errors=validate(response,rules,text)
    repairs=0
    if errors and args.max_repairs:
        for _ in range(args.max_repairs):
            repair_messages=messages+[{'role':'assistant','content':json.dumps(response,ensure_ascii=False)},
                {'role':'user','content':'Fix these schema/evidence problems using ONLY the same excerpt and categories:\n'
                    +'\n'.join(errors)+'\nReturn the COMPLETE corrected JSON.'}]
            response=ollama(repair_messages,args.model,args.ollama_url,args.seed,args.num_ctx,args.num_predict,args.timeout)
            repairs+=1
            errors=validate(response,rules,text)
            if not errors: break
    return {'analysis':response,'validation_errors':errors,'schema_and_quote_valid':not errors,'repair_attempts':repairs}


def main():
    parser=argparse.ArgumentParser(description='Apply CSV-based classroom AI-policy coding rules with local Ollama')
    p=parser.add_mutually_exclusive_group(required=True)
    p.add_argument('--input-dir',type=Path,help='Directory of UTF-8 .txt syllabus excerpts')
    p.add_argument('--text-file',type=Path,help='One UTF-8 syllabus excerpt')
    parser.add_argument('--rules-csv',type=Path,default=RULES_CSV)
    parser.add_argument('--output-dir',type=Path,default=ROOT/'ai_policy_results')
    parser.add_argument('--model',default='qwen3.5:9b')
    parser.add_argument('--ollama-url',default=os.getenv('OLLAMA_BASE_URL','http://localhost:11434'))
    parser.add_argument('--seed',type=int,default=42)
    parser.add_argument('--num-ctx',type=int,default=8192)
    parser.add_argument('--num-predict',type=int,default=1500)
    parser.add_argument('--timeout',type=int,default=240)
    parser.add_argument('--max-repairs',type=int,default=1)
    parser.add_argument('--print-prompt',action='store_true',help='Show coding instructions without calling Ollama')
    args=parser.parse_args()
    rules=rules_from_csv(args.rules_csv)
    files=sorted(args.input_dir.glob('*.txt')) if args.input_dir else [args.text_file]
    if not files: parser.error('No .txt files found. Save extracted syllabus excerpts as UTF-8 text files.')
    if args.print_prompt:
        print(json.dumps(prompt_for(files[0].read_text(encoding='utf-8'),rules),ensure_ascii=False,indent=2));return
    args.output_dir.mkdir(exist_ok=True,parents=True)
    wide=[]; long=[]; binary=[]
    for path in files:
        sid=path.stem; text=path.read_text(encoding='utf-8')
        print(f'Coding {sid}...',flush=True)
        result=classify(text,rules,args)
        doc={'syllabus_id':sid,'rules_source':str(args.rules_csv),'model':args.model,
             'generated_utc':datetime.now(timezone.utc).isoformat(),'source_text':text,**result}
        (args.output_dir/f'{sid}_ai_policy_coded.json').write_text(json.dumps(doc,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
        wr={'Syllabus ID':sid}; classes=result['analysis'].get('classifications',{})
        for rule in rules:
            rid=rule['id']; rec=classes.get(rid,{})
            values=rec.get('values',[]) if isinstance(rec,dict) else []
            ev=rec.get('evidence',[]) if isinstance(rec,dict) else []
            wr[rid]='; '.join(values)
            long.append({'Syllabus ID':sid,'Rule ID':rid,'Labels':'; '.join(values),'Evidence': ' || '.join(ev),
                         'Valid schema/quotes':result['schema_and_quote_valid'], 'Review notes':''})
            for val in rule['allowed_values']:
                binary.append({'Syllabus ID':sid,'Rule ID':rid,'Permitted label':val,'LLM selected': 'Y' if val in values else 'N'})
        wide.append(wr)
        print(f'  Saved JSON; valid schema/quotes: {result["schema_and_quote_valid"]}; errors: {result["validation_errors"]}',flush=True)
    outputs=[('ai_policy_llm_wide.csv',wide,['Syllabus ID']+[r['id'] for r in rules]),
             ('ai_policy_llm_long.csv',long,['Syllabus ID','Rule ID','Labels','Evidence','Valid schema/quotes','Review notes']),
             ('ai_policy_llm_binary.csv',binary,['Syllabus ID','Rule ID','Permitted label','LLM selected'])]
    for name,rows,fields in outputs:
        with (args.output_dir/name).open('w',encoding='utf-8-sig',newline='') as fh:
            writer=csv.DictWriter(fh,fieldnames=fields);writer.writeheader();writer.writerows(rows)
        print('Wrote:',args.output_dir/name)
    print('Human review remains necessary: quote existence does not guarantee classification accuracy.')

if __name__=='__main__': main()
