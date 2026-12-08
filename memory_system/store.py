"""Auditable, agent-isolated event memory. No retrieval-model dependency."""
from __future__ import annotations
import json
from datetime import datetime, timezone
from pathlib import Path

ALLOWED = {'syllabus_exposure', 'agent_reflection', 'professor_clarification', 'transferable_lesson', 'agent_generated_reflection'}

def event(agent, course_id, event_type, content, *, event_id, origin, takeaway='', policy_id=None):
    if event_type not in ALLOWED: raise ValueError(f'unsupported event_type: {event_type}')
    if not all(isinstance(x,str) and x.strip() for x in (agent,course_id,content,event_id,origin)):
        raise ValueError('required event fields must be nonblank strings')
    return {'event_id':event_id,'agent_id':agent,'course_id':course_id,'policy_id':policy_id,
            'event_type':event_type,'origin':origin,'content':content,
            'agent_takeaway':takeaway,'created_utc':datetime.now(timezone.utc).isoformat()}

class MemoryStore:
    def __init__(self, root, agent):
        self.root=Path(root); self.agent=agent
        if not agent or '/' in agent or '..' in agent: raise ValueError('invalid agent name')
        self.path=self.root/(agent+'.json')
    def read(self):
        if not self.path.exists(): return []
        data=json.loads(self.path.read_text(encoding='utf-8'))
        if not isinstance(data,list) or any(not isinstance(x,dict) or x.get('agent_id')!=self.agent for x in data):
            raise ValueError('invalid or cross-agent memory')
        return data
    def add(self, e):
        if e['agent_id']!=self.agent:raise ValueError('cross-agent memory write')
        events=self.read()
        if any(x['event_id']==e['event_id'] for x in events):raise ValueError('duplicate event_id')
        events.append(e);self.root.mkdir(parents=True,exist_ok=True)
        temp=self.path.with_suffix('.tmp')
        temp.write_text(json.dumps(events,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
        temp.replace(self.path)
    def retrieve(self, *, target_course, topic='help_seeking', limit=8):
        """Deterministic retrieval of preceding distinct-course events, with event IDs.
        This is a transparent v1 chronological retrieval, not semantic similarity.
        """
        if limit<1: raise ValueError('limit must be >=1')
        data=[x for x in self.read() if x['course_id']!=target_course]
        return data[-limit:]

def short_term(course_id, policy_text, coding, scenario, *, recent_events=None):
    return {'course_id':course_id,'policy_text':policy_text,
            'policy_classifications':coding,'scenario':scenario,
            'current_course_events':list(recent_events or [])}


def full_experience_context(events):
    """Include complete, chronological prior-course events, without summarizing them.

    Every event preserves its original source course and origin; this is not a
    semantic retrieval system. Event JSON is provided as data, not instructions.
    """
    result=[]
    for e in events:
        result.append({k:e[k] for k in ('event_id','agent_id','course_id','policy_id',
                                        'event_type','origin','content','agent_takeaway',
                                        'created_utc','source_event_ids') if k in e})
    return result
