"""Audit existing V4/V5 experiment outputs with V6 source-fact review.

Usage: python -m memory_system.review_prior_runs path/to/memory_experiment.json [...]
Does not change original files or make statistical correctness claims.
"""
from __future__ import annotations
import argparse, json
from pathlib import Path
from memory_system.audit import audit_current_course_facts

def review(paths):
    for path in paths:
        data=json.loads(Path(path).read_text(encoding='utf-8'))
        curr=data['course_b']['reference']['policy_text']
        prev=data['course_a']['reference']['policy_text']
        print(f"\n{path} | run_id={data.get('run_id')}")
        for rec in data['records']:
            for condition, key in [('baseline','course_b_no_memory'), ('with_memory','course_b_with_memory')]:
                flags=audit_current_course_facts(rec[key]['response'],curr,prev)
                print(f"  {rec['persona']} {condition}: {len(flags)} review flag(s)")
                for f in flags:
                    print(f"    {f['code']} [{f['field']}]: {f['evidence'][:160]}")

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('results',nargs='+',type=Path)
    args=p.parse_args()
    review(args.results)
