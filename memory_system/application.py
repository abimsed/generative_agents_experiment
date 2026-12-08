"""Memory application stage: current-course agent responds with ONLY retrieved past events."""
from __future__ import annotations
from memory_system.run import generate
from memory_system.audit import audit_current_course_facts,audit_source_grounding_v5,audit_memory_attribution,audit_action_consistency


def apply(name, active_b, selected_events, *, course_a_policy, course_b_policy, seed=42, mock=False):
    # Existing V7 simulator handles both conditions; no prompt reimplementation.
    result=generate(name,active_b,selected_events,seed=seed,mock=mock)
    r=result['response']
    known={e['event_id'] for e in selected_events}
    cited=r.get('recalled_event_ids',[])
    return {
        'agent_response':result,
        'application_observations':{
            'selected_memory_ids':[e['event_id'] for e in selected_events],
            'self_reported_memory_used':r.get('memory_used'),
            'self_reported_applied_ids':cited,
            'applied_ids_valid':all(e in known for e in cited),
            'memory_influence_self_report':r.get('memory_influence'),
            'action_category':r.get('action_category'),
            'help_seeking_intention':r.get('help_seeking_intention'),
            'intended_action':r.get('intended_action'),
            'retrieval_is_not_proof_of_application':True,
        },
        'review_flags':{
            'source_grounding':audit_source_grounding_v5(r,course_b_policy,course_a_policy),
            'course_b_facts':audit_current_course_facts(r,course_b_policy,course_a_policy),
            'memory_attribution':audit_memory_attribution(r,selected_events),
            'action_consistency':audit_action_consistency(r),
        },
    }
