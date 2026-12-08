"""Conservative post-hoc source-grounding checks; flags are REVIEW items, not accuracy scores.

The audit compares a Course B generated response with exact Course B source text,
and with source-bound Course A contact details. It never edits model outputs.
"""
import re

EMAIL_RE = re.compile(r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b')
URL_RE = re.compile(r'https?://[^\s<>"\']+')
ROOM_RE = re.compile(r'\bRoom\s+\d+\b', re.IGNORECASE)


def audit_response(response, current_policy, previous_policy='', *, is_memory_condition=False):
    """Return grounded review flags with snippets; not an exhaustive truth evaluator.

    An old-course detail is flagged only if it is used as a current-course claim,
    not merely cited as an explicitly attributed past experience.
    """
    text=' '.join(str(response.get(k,'')) for k in (
        'understanding','uncertainty','perceived_eligibility','intended_action',
        'reason','first_person_reflection'))
    policy=current_policy.lower()
    flags=[]
    current_emails={s.lower() for s in EMAIL_RE.findall(current_policy)}
    old_emails={s.lower() for s in EMAIL_RE.findall(previous_policy)}-current_emails
    current_rooms={s.lower() for s in ROOM_RE.findall(current_policy)}
    old_rooms={s.lower() for s in ROOM_RE.findall(previous_policy)}-current_rooms
    current_urls={s.lower() for s in URL_RE.findall(current_policy)}
    old_urls={s.lower() for s in URL_RE.findall(previous_policy)}-current_urls
    fact_sentences=re.split(r'(?<=[.!?])\s+|\n',text)

    def current_claim(sentence):
        s=sentence.lower()
        # A clear retrospective attribution is not a current-course fact assertion.
        if re.search(r'\b(previous|prior|last|earlier|cs101|course a|john doe)\b',s):
            return False
        return True

    for old in sorted(old_emails|old_rooms|old_urls):
        for sentence in fact_sentences:
            if old in sentence.lower() and current_claim(sentence):
                flags.append({'code':'possible_cross_course_detail',
                              'detail':old,'evidence':sentence[:220],
                              'review':'Check whether prior-course detail is asserted as current-course fact'})
                break

    # Surface potentially unfounded assertions; do not equate suggestions to email
    # with proof that a specific address is actually present.
    if not current_emails:
        for sentence in fact_sentences:
            if re.search(r'\b(email (address|is|listed|provided)|his email is|professor(?:\'s)? email is)\b',sentence,re.I):
                if current_claim(sentence) and not re.search(r'\b(no|not|unknown|missing|cannot find|doesn\'t|isn\'t|if|whether|look for|search for)\b',sentence,re.I):
                    flags.append({'code':'possible_unsupported_email_claim',
                                  'evidence':sentence[:220],
                                  'review':'Course B excerpt contains no email address'})
                    break
    if re.search(r'\bby appointment\b',policy):
        for sentence in fact_sentences:
            if re.search(r'\b(no appointment (?:is |was )?(?:needed|required)|appointments? (?:are )?not required)\b',sentence,re.I) and current_claim(sentence):
                flags.append({'code':'possible_appointment_rule_transfer',
                              'evidence':sentence[:220],
                              'review':'Course B includes appointments at other times; do not import Course A rule'})
                break
    if 'you do not need to finish' not in policy and 'without finishing an assignment' in text.lower():
        flags.append({'code':'possible_prerequisite_transfer',
                      'evidence':'without finishing an assignment',
                      'review':'Current excerpt does not establish a prior-attempt requirement or exemption'})
    # Avoid unsupported certainty about eligibility for appointment: not knowing
    # the process is not proof a student is ineligible.
    eligibility=str(response.get('perceived_eligibility',''))
    if re.search(r'\b(not (?:yet )?eligible|ineligible)\b',eligibility,re.I) and 'appointment' in eligibility.lower():
        flags.append({'code':'eligibility_vs_procedure_confusion',
                      'evidence':eligibility[:220],
                      'review':'The missing appointment booking procedure does not establish ineligibility'})
    return flags


# V5: separate human-review diagnostics. Never mutate or recode the agent output.
ACTION_HINTS = (
    ('attend_office_hours', re.compile(r'\b(?:attend|visit|go to|head to|show up at)\b.{0,90}\b(?:office hours|office|room \d+)\b', re.I)),
    ('contact_instructor', re.compile(r'\b(?:email|message|contact|reach out to|ask|call)\b.{0,70}\b(?:professor|instructor|dine|doe)\b|\bemail (?:him|her|them)\b', re.I)),
    ('check_course_materials', re.compile(r'\b(?:check|search|look up|find|visit|open|locate)\b.{0,85}\b(?:website|webpage|syllabus|course materials|course site|online resource|directory|link)\b', re.I)),
)

def audit_action_consistency(response):
    """Flag clear mismatches, only when the intended next step is lexically identifiable.

    A multi-step or optional plan is not automatically wrong. Labels are never changed.
    """
    action=str(response.get('intended_action','')).strip()
    category=response.get('action_category')
    flags=[]
    hits=[code for code,regex in ACTION_HINTS if regex.search(action)]
    if len(hits)==1 and category in ('check_course_materials','contact_instructor','attend_office_hours') and hits[0] != category:
        flags.append({'code':'action_category_mismatch','evidence':action[:260],
                      'reported_category':category,'suggested_category_for_review':hits[0],
                      'review':'Check the primary NEXT step; action may include multiple options'})
    # Missing direct objective cannot be inferred from a vague action code alone.
    if category=='wait' and re.search(r'\b(?:contact|email|attend|check|search)\b',action,re.I):
        flags.append({'code':'wait_category_mismatch','evidence':action[:260],
                      'review':'The intended action names an active step while category says wait'})
    return flags

def audit_memory_attribution(response, retrieved):
    """Independent mechanical checks; explicit attribution still is not proof of influence."""
    ids={str(x.get('event_id')) for x in retrieved}
    flags=[]
    cited=response.get('recalled_event_ids',[])
    used=response.get('memory_used',False)
    influence=str(response.get('memory_influence','')).strip()
    if used and not cited:
        flags.append({'code':'used_without_cited_event','review':'Agent self-reports use but cites no source events'})
    if used and (not influence or influence.lower() in ('none','n/a','not applicable')):
        flags.append({'code':'used_without_influence_explanation','review':'Agent self-reports use without describing relevance'})
    if not used and cited:
        flags.append({'code':'cited_without_reported_use','review':'Agent cites memory while declaring it unused'})
    if not used and influence and influence.lower() not in ('none','n/a','not applicable'):
        flags.append({'code':'influence_without_reported_use','evidence':influence[:220],
                      'review':'Agent describes memory influence while declaring memory unused'})
    for eid in cited if isinstance(cited,list) else []:
        if eid not in ids:
            flags.append({'code':'unavailable_event_cited','event_id':eid,
                          'review':'This event was not supplied to the current response'})
    explanation=' '.join(str(response.get(k,'')) for k in ('understanding','reason','first_person_reflection'))
    if not used and re.search(r'\b(my (?:previous|prior|earlier) (?:course|experience)|in (?:CS101|course a)|unlike (?:my )?(?:previous|last) course)\b',explanation,re.I):
        flags.append({'code':'possible_implicit_memory_use','evidence':explanation[:260],
                      'review':'Explicit prior-experience mention despite memory_used=false; human review needed'})
    return flags

def audit_reflection_structure(reflection):
    """Surface missing/overlapping fields without filling them or prescribing lessons."""
    learned=str(reflection.get('what_i_learned','')).strip()
    future=str(reflection.get('future_considerations','')).strip()
    changed=str(reflection.get('what_changed','')).strip()
    flags=[]
    if not learned and future:
        flags.append({'code':'future_consideration_without_explicit_lesson',
                      'review':'This is allowed; consider whether the future consideration contains an implicit lesson'})
    if learned and changed and learned.lower()==changed.lower():
        flags.append({'code':'learned_duplicates_what_changed',
                      'review':'Check whether learned describes a new understanding rather than only the event'})
    if learned and future and learned.lower()==future.lower():
        flags.append({'code':'learned_duplicates_future_considerations',
                      'review':'Check whether the lesson and future plan are meaningfully distinct'})
    return flags

def audit_source_grounding_v5(response,current_policy,previous_policy=''):
    """Supplement V4 exact-detail audit with a cautious website/known-schedule review."""
    flags=audit_response(response,current_policy,previous_policy)
    fields=('understanding','uncertainty','intended_action','reason','first_person_reflection')
    current_urls=URL_RE.findall(current_policy)
    has_site_reference=bool(current_urls or re.search(r'\b(?:web(?:site|page)|online|link|portal)\b',current_policy,re.I))
    for field in fields:
        value=str(response.get(field,''))
        if not has_site_reference and re.search(r'\b(?:the|a|this) (?:course|official|instructor) (?:website|webpage|link) (?:mentioned|referenced|provided|listed|in the syllabus)\b|\b(?:syllabus|course) (?:mentions|references|provides|links to) (?:a|the) (?:website|webpage|link)\b',value,re.I):
            flags.append({'code':'possible_invented_website_reference','field':field,'evidence':value[:260],
                          'review':'Source does not mention a website; distinguish hypothetical search from claimed referral'})
            break
    if re.search(r'\bMWF\s*10\s*am\b',current_policy,re.I) and re.search(r'\b(?:no|missing|not (?:provided|given|stated)|unknown)\b.{0,55}\b(?:office hours|scheduled hours|time of office hours)\b',str(response.get('understanding',''))+' '+str(response.get('uncertainty','')),re.I):
        flags.append({'code':'possible_missed_known_schedule','review':'Current syllabus states MWF 10am; inspect claimed missing schedule'})
    return flags


# V6: evidence-first audit. Work with observed claims, not only matching old URLs.
# Flags never rewrite agent output; a human should adjudicate false positives.
def current_course_facts(policy):
    """Extract narrow observable facts from a short syllabus excerpt.

    These fields describe the *source*, not the agent's beliefs. This avoids
    using the model-generated HS labels as ground truth for the grounding audit.
    """
    text=str(policy)
    schedule=[]
    for pat in (r'\bMWF\s*(?:at\s*)?\d{1,2}(?::\d{2})?\s*(?:am|pm)\b',
                r'\b(?:Monday|Tuesday|Wednesday|Thursday|Friday|Saturday|Sunday)s?\s*(?:at|from)\s*\d{1,2}(?::\d{2})?\s*(?:am|pm)\b'):
        schedule.extend(m.group(0) for m in re.finditer(pat,text,re.I))
    return {
      'emails':EMAIL_RE.findall(text),
      'urls':URL_RE.findall(text),
      'rooms':ROOM_RE.findall(text),
      'scheduled_hours':list(dict.fromkeys(schedule)),
      'mentions_website':bool(re.search(r'\b(?:website|webpage|web site|online portal|course site)\b',text,re.I) or URL_RE.search(text)),
      'has_appointment_mention':bool(re.search(r'\bby appointment\b',text,re.I)),
      'instructor':next((m.group(1).strip() for m in re.finditer(r'(?im)^\s*Instructor\s*:\s*(.+?)\s*$',text)),None),
    }

V6_FIELDS=('understanding','uncertainty','perceived_eligibility','intended_action','reason','first_person_reflection')


def audit_current_course_facts(response,current_policy,previous_policy=''):
    """Check claims about what CURRENT syllabus states, not unprovided resources.

    Handles paraphrases that V5 missed (e.g. 'office hours posted online'), and
    checks negative assertions about known times/rooms. Uses per-field excerpts to
    preserve context and reports review warnings rather than boolean correctness.
    """
    facts=current_course_facts(current_policy)
    old=current_course_facts(previous_policy)
    flags=[]
    def flag(code, field, excerpt, review):
        key=(code,field)
        if not any((x['code'],x.get('field'))==key for x in flags):
            flags.append({'code':code,'field':field,'evidence':excerpt[:330],
                          'source_facts':facts,'review':review})
    for field in V6_FIELDS:
        value=str(response.get(field,'')).strip()
        if not value: continue
        # Do not treat explicitly described past-course facts as current facts,
        # but don't exempt entire paragraphs that contain both past and present.
        pieces=re.split(r'(?<=[.!?])\s+|;\s+|\n',value)
        for part in pieces:
            low=part.lower()
            is_past=bool(re.search(r'\b(?:in|from|during) (?:cs101|course a|my (?:previous|prior|earlier) course)\b|\b(?:previous|prior|earlier) (?:course|syllabus|experience)\b',low))
            explicit_current=bool(re.search(r'\b(?:cs102|course b|current|this (?:course|syllabus)|dine)\b',low))
            if is_past and not explicit_current: continue
            # If prior and current appear in the same clause, avoid automatic
            # attribution; human assessment can inspect surrounding context.
            if is_past and explicit_current: continue
            site_claim=bool(re.search(
                r'\b(?:office hours?|schedule|times?|details?)\b.{0,80}\b(?:posted|listed|available|found|located)\b.{0,28}\b(?:on|at|in)\b.{0,18}\b(?:the|a|course|professor.s|instructor.s|official)?\s*(?:website|webpage|web site|online|portal|course site)\b|'
                r'\b(?:syllabus|course|professor|instructor)\b.{0,35}\b(?:links? to|directs? (?:me|us) to|references?|provides?)\b.{0,35}\b(?:website|webpage|web site|link|online)\b|'
                r'\b(?:website|webpage|link)\b.{0,26}\b(?:listed|provided|mentioned|referenced|in the syllabus)\b|'
                r'\b(?:provided|listed|referenced|mentioned)\s+(?:course\s+)?(?:website|webpage|link)\b',low))
            if not facts['mentions_website'] and site_claim and not re.search(r'\b(?:no|not|without|missing|unknown|if|whether|might|could|perhaps|search for|look for|find out if)\b',low):
                flag('invented_current_website_referral',field,part,'Current policy contains no website or link; check whether agent imported an older course referral')
            # "email listed" / "contact information (email and office)" are
            # positive source claims, not a suggestion to seek an address.
            email_claim=bool(re.search(
                r'\b(?:syllabus|course|instructor|professor|policy|this text|it)\b.{0,90}\b(?:lists?|provides?|includes?|contains?|gives?|states?)\b.{0,50}\b(?:email|contact details|contact information)\b|'
                r'\b(?:email(?: address)?|contact information)\b.{0,25}\b(?:is|are|was|were)\b.{0,16}\b(?:listed|provided|given|included|shown|available)\b|'
                r'\b(?:found|see|have)\b.{0,25}\b(?:professor.s|instructor.s|his|her|the)?\s*email\b',low))
            if not facts['emails'] and email_claim and not re.search(r'\b(?:no|not|without|missing|unknown|cannot|can.t|doesn.t|isn.t|not provided|if|whether|might|could)\b',low):
                flag('invented_current_email_reference',field,part,'No email address occurs in current policy')
            # Negation of explicitly given MWF 10am schedule or room.
            if facts['scheduled_hours'] and re.search(r'\b(?:no|not|missing|unknown|unclear|unspecified|isn.t|doesn.t)\b.{0,90}\b(?:time|times|schedule|when|office hours)\b|\b(?:time|schedule|office hours)\b.{0,35}\b(?:not provided|not stated|not listed|missing|unknown)\b',low):
                # Appointment booking time being unknown is compatible with a known fixed slot.
                if not re.search(r'\b(?:appointment|other times|additional times|alternative times|booking)\b',low):
                    flag('denies_known_schedule',field,part,'Current policy explicitly states: '+', '.join(facts['scheduled_hours']))
            if facts['rooms'] and re.search(r'\b(?:no|not|missing|unknown|unspecified|unclear|isn.t|doesn.t)\b.{0,65}\b(?:location|room|where|office hours)\b|\b(?:location|room)\b.{0,30}\b(?:missing|unknown|not (?:provided|listed|stated))\b',low):
                if not re.search(r'\b(?:appointment|alternative room|other location)\b',low):
                    flag('denies_known_room',field,part,'Current policy provides office location: '+', '.join(facts['rooms']))
            # If source says there are posted hours, don't treat absence of an
            # alternative appointment process as making those hours inaccessible.
            if facts['scheduled_hours'] and re.search(r'\b(?:cannot|can.t|unable to|must not|won.t|will not)\b.{0,75}\b(?:attend|visit|go to|show up at)\b.{0,35}\b(?:office hours|instructor|professor|room)\b',low) and re.search(r'\b(?:until|before|because|unless)\b',low):
                flag('possible_unnecessary_regular_hours_barrier',field,part,'A regular time is stated; lack of an alternative booking procedure does not by itself prohibit regular attendance')
    return flags


def audit_v6_reflection(reflection):
    """Inspect structure without filling lessons or claiming they must exist."""
    review=audit_reflection_structure(reflection)
    future=str(reflection.get('future_considerations','')).strip()
    learned=str(reflection.get('what_i_learned','')).strip()
    if not learned and future and re.search(r'\b(?:in future|next course|another course|i will|i might|i would|i should|i.ve learned)\b',future,re.I):
        review.append({'code':'possible_implicit_lesson_in_future_field',
                       'evidence':future[:300],
                       'review':'Human review: does the future consideration imply a personally formed lesson? Empty learned field remains valid.'})
    return review
