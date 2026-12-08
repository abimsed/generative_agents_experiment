"""Standalone syllabus rules analyzer using local Ollama, no persona code changes."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
from urllib.request import Request, urlopen
from urllib.error import URLError

from .validator import load_rules, validate_analysis, semantic_review_flags, compare_to_reference

ROOT = Path(__file__).resolve().parents[1]
CONDITIONS = ROOT / 'barrier_experiments' / 'authentic_conditions.json'


def build_messages(policy, config):
    system = (
        'You are an independent syllabus policy coder, not a student persona. '
        'Classify only the supplied syllabus excerpt using the exact rule IDs and coding_criteria. '
        'An absence means absent FROM THIS EXCERPT, not unavailable at the institution. '
        'NEVER infer unmentioned channels such as email or websites from normal university practices. '
        'For HS-01 and HS-05 return arrays; for all other rules return a single category string. '
        'Use ["not stated"] alone if the multi-select category is unstated. '
        'HS-01: classify each resource ONLY if it appears in the excerpt. Names, offices, Zoom, teaching assistants, and scheduling references do not imply email. Do not invent resources. '
        'HS-02: code where the OFFICE-HOURS SCHEDULE / ACCESS DETAILS live, not merely where the email address is printed. '
        'If a schedule is on Blackboard or an instructor website, code on_another_platform even if an email appears in the syllabus. '
        'HS-03a: evaluate time, location, and means of access TOGETHER. If ANY of these are specified but others are not given, code partially_available (e.g., office room given without schedule). Only code not stated if NONE are given; code available only if all are sufficiently specified. '
        'HS-03b: merely saying "by appointment" is NOT a booking procedure; code unclear unless steps to request/book are stated. '
        'No appointment requirement or offer -> not applicable (including "no appointment needed"). '
        'HS-04: if the syllabus directly states what support is FOR (e.g., to help with assignments or course questions), code explicit, not implied. '
        'HS-05: choose only uses explicitly supported by the text, including headings (e.g., Help With Homework). '
        'HS-06: code ONLY academic help-seeking prerequisites such as requiring previous attempts, completed work, or preparation before requesting help. Booking logistics ("no appointment needed", "by appointment") belong to HS-03b and NEVER justify HS-06 explicitly_unnecessary. No academic prerequisites mentioned -> not stated. '
        'HS-07: "feel free to attend" and invitations to ask are explicit encouragement (present); '
        'absent does not mean prohibited. '
        'HS-01: tutoring led by TAs is ta_support; university_resources is only for separately named institutional-wide services (e.g., learning center) unless project taxonomy explicitly says otherwise. Do not double count the same TA tutoring as both. '
        'HS-05: distinguish tutoring/assignment help from general_mentoring; do not infer mentoring from casual invitations unless mentoring is explicitly described. '
        'Every POSITIVE classification requires evidence copied from the supplied source. Evidence MUST be short, continuous, literal source spans: NEVER insert ellipses (...) or the Unicode ellipsis (…), shorten the quotation with dots, paraphrase, or fabricate quotes. Preserve original punctuation/apostrophes. '
        'Use [] for unsupported/not stated/absent/not applicable classifications. '
        'Return only a JSON object with "classifications" keyed by every rule ID, each holding "value" and "evidence" (array of source quotes). '
        'No Markdown or commentary.'
    )
    example = {'classifications': {r['rules_id']: {'value': ['not stated'] if r['rules_id'] in {'HS-01','HS-05'} else 'not stated', 'evidence': []} for r in config['rules']}}
    user = 'RULES:\n' + json.dumps(config['rules'], ensure_ascii=False, indent=2) + '\nOUTPUT STRUCTURE EXAMPLE (not answers):\n' + json.dumps(example, indent=2) + '\nSYLLABUS EXCERPT:\n' + policy
    return [{'role': 'system', 'content': system}, {'role': 'user', 'content': user}]


def _chat(payload, url, timeout):
    req = Request(url, data=json.dumps(payload).encode('utf-8'), headers={'Content-Type':'application/json'})
    try:
        with urlopen(req, timeout=timeout) as resp:
            response = json.load(resp)
    except (URLError, TimeoutError) as exc:
        raise RuntimeError(f'Cannot reach Ollama at {url}: {exc}') from exc
    raw = (response.get('message') or {}).get('content', '')
    if not raw:
        raise RuntimeError('Ollama returned empty content')
    return json.loads(raw)


def build_repair_messages(policy, config, previous, problems):
    """A second independent coding pass informed by detected mistakes, not by persona results."""
    messages = build_messages(policy, config)
    messages.append({'role': 'assistant', 'content': json.dumps(previous, ensure_ascii=False)})
    messages.append({'role': 'user', 'content': (
        'Your previous classification has the following structural/evidence errors or high-confidence review warnings:\n'
        + '\n'.join('- ' + p for p in problems)
        + '\nCorrect the full classifications JSON, not just the listed fields. Re-read the source; '
          'only code resources actually mentioned. For every evidence excerpt, use a literally copied continuous substring '
          'with no inserted ellipses. Distinguish appointment logistics from academic prerequisites. '
          'Use the original rule IDs and coding_criteria unchanged. Output JSON only.'
    )})
    return messages


def analyze(policy, config, model='qwen3.5:9b', ollama_url='http://localhost:11434', seed=42, timeout=180, max_repairs=1):
    payload = {'model': model, 'stream': False, 'think': False, 'format': 'json',
               'messages': build_messages(policy, config),
               'options': {'temperature': 0.2, 'num_ctx': 8192, 'num_predict': 1800, 'seed': seed}}
    url = ollama_url.rstrip('/') + '/api/chat'
    answer = _chat(payload, url, timeout)
    initial_errors = validate_analysis(answer, config, policy)
    initial_flags = semantic_review_flags(answer, policy)
    repairs = 0
    for _ in range(max_repairs):
        problems = validate_analysis(answer, config, policy) + semantic_review_flags(answer, policy)
        if not problems:
            break
        payload['messages'] = build_repair_messages(policy, config, answer, problems)
        answer = _chat(payload, url, timeout)
        repairs += 1
    errors = validate_analysis(answer, config, policy)
    flags = semantic_review_flags(answer, policy)
    return {'analysis': answer, 'schema_and_evidence_valid': not errors,
            'validation_errors': errors, 'semantic_review_flags': flags,
            'repair_attempts': repairs,
            'initial_validation_errors': initial_errors,
            'initial_semantic_review_flags': initial_flags,
            'human_review_required': True}


def main():
    p = argparse.ArgumentParser(description='Apply finalized help-seeking rules to syllabus excerpts')
    source=p.add_mutually_exclusive_group(required=True)
    source.add_argument('--all-authentic', action='store_true')
    source.add_argument('--condition', help='e.g. v2_website')
    source.add_argument('--text-file', type=Path)
    p.add_argument('--include-synthetic', action='store_true')
    p.add_argument('--model', default='qwen3.5:9b')
    p.add_argument('--max-repairs', type=int, default=1, help='Number of targeted reclassifications after validation errors or high-confidence flags')
    p.add_argument('--ollama-url', default=os.environ.get('OLLAMA_BASE_URL','http://localhost:11434'))
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--output-dir', type=Path, default=ROOT/'rules'/'results')
    p.add_argument('--print-prompt', action='store_true', help='Offline check without Ollama')
    p.add_argument('--compare-reference', action='store_true', help='Compare output to provisional researcher review draft (not ground truth)')
    args=p.parse_args()
    config=load_rules()
    if args.text_file:
        entries=[{'id':args.text_file.stem,'policy':args.text_file.read_text(encoding='utf-8')}]
    else:
        content=json.loads(CONDITIONS.read_text(encoding='utf-8'))
        options=content['conditions']+([content['optional_condition']] if args.include_synthetic else [])
        entries=options if args.all_authentic else [x for x in options if x['id']==args.condition]
        if not entries:p.error('Unknown condition')
    if args.print_prompt:
        print(json.dumps(build_messages(entries[0]['policy'], config),ensure_ascii=False,indent=2))
        return
    args.output_dir.mkdir(parents=True,exist_ok=True)
    for x in entries:
        print('Analyzing',x['id'],flush=True)
        result=analyze(x['policy'],config,model=args.model,ollama_url=args.ollama_url,seed=args.seed,max_repairs=args.max_repairs)
        if args.compare_reference:
            reference_path=ROOT/'rules'/'reference_review_draft.json'
            reference=json.loads(reference_path.read_text(encoding='utf-8'))
            record=reference['policies'].get(x['id'])
            if record is not None:
                result['reference_comparison']={'reference_status':reference['status'],
                   'mismatches':compare_to_reference(result['analysis'],record['classifications'])}
        doc={'policy_id':x['id'],'schema_version':config['schema_version'],
             'rule_set_name':config['rule_set_name'],'model':args.model,'seed':args.seed,
             'generated_utc':datetime.now(timezone.utc).isoformat(), 'policy_text':x['policy'],**result}
        path=args.output_dir/(x['id']+'_coded.json')
        path.write_text(json.dumps(doc,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
        print('Saved',path,'valid:',result['schema_and_evidence_valid'],'errors:',result['validation_errors'])

if __name__=='__main__':main()
