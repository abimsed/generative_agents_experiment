"""Validate classifier output and trace evidence, without claiming semantic correctness."""
import json
import re
import unicodedata
from pathlib import Path

MULTI = {'HS-01', 'HS-05'}
QUOTE_MAP = str.maketrans({'\u2018': "'", '\u2019': "'", '\u201c': '"', '\u201d': '"', '\u00a0': ' ', '\u2013': '-', '\u2014': '-'})


def load_rules(path=None):
    data = json.loads(Path(path or Path(__file__).with_name('rules.json')).read_text(encoding='utf-8'))
    rules = data['rules']
    ids = [r['rules_id'] for r in rules]
    if len(ids) != len(set(ids)):
        raise ValueError('Duplicate rule IDs')
    for r in rules:
        if not r.get('rule') or not r.get('coding_criteria'):
            raise ValueError(f'Incomplete rule {r}')
    return data


def normalized_text(text):
    """Normalize punctuation/whitespace only, not meaning or word content."""
    text = unicodedata.normalize('NFKC', text).translate(QUOTE_MAP)
    return re.sub(r'\s+', ' ', text).strip()


def evidence_found(quote, source):
    return normalized_text(quote) in normalized_text(source)


def validate_analysis(answer, ruleset, source):
    """Returns structural/source-quotation errors. Empty means NOT semantic validity."""
    errors = []
    if not isinstance(answer, dict) or not isinstance(answer.get('classifications'), dict):
        return ['Expected classifications object']
    codes = answer['classifications']
    rules = {r['rules_id']: r for r in ruleset['rules']}
    for key in codes.keys() - rules.keys():
        errors.append(f'Unknown rule: {key}')
    for rid, rule in rules.items():
        if rid not in codes:
            errors.append(f'Missing rule: {rid}')
            continue
        record = codes[rid]
        if not isinstance(record, dict):
            errors.append(f'{rid}: expected object')
            continue
        value = record.get('value')
        allowed = rule['coding_criteria']
        if rid in MULTI:
            if not isinstance(value, list) or not value:
                errors.append(f'{rid}: expected nonempty array')
            elif any(not isinstance(v, str) or v not in allowed for v in value):
                errors.append(f'{rid}: unknown category')
            elif len(value) != len(set(value)) or ('not stated' in value and len(value) > 1):
                errors.append(f'{rid}: contradictory or repeated category')
        elif not isinstance(value, str) or value not in allowed:
            errors.append(f'{rid}: invalid category {value!r}')
        evidence = record.get('evidence')
        if not isinstance(evidence, list) or any(not isinstance(e, str) or not e.strip() for e in evidence):
            errors.append(f'{rid}: evidence must be list of nonempty excerpts')
            continue
        for quote in evidence:
            if '...' in quote or '…' in quote:
                errors.append(f'{rid}: evidence contains ellipsis; use a continuous source excerpt')
            if not evidence_found(quote, source):
                errors.append(f'{rid}: evidence not traceable to source: {quote[:60]!r}')
        if not evidence and value not in ('not stated', 'absent', 'not applicable', ['not stated']):
            errors.append(f'{rid}: positive classification needs evidence')
    return errors


def semantic_review_flags(answer, source):
    """High-precision heuristic WARNINGS only; human coding remains necessary."""
    flags = []
    classifications = answer.get('classifications', {}) if isinstance(answer, dict) else {}
    r1 = classifications.get('HS-01', {})
    values = r1.get('value', []) if isinstance(r1, dict) else []
    # Only flag suspicious unsupported email claims; do not infer support from generic instructor contact.
    if isinstance(values, list) and 'email' in values and not re.search(r'\bemail\b|[\w.+-]+@[\w.-]+', source, re.I):
        flags.append('HS-01: email coded although the excerpt never mentions email or an address; review')
    r3b=classifications.get('HS-03b', {})
    if isinstance(r3b, dict) and r3b.get('value')=='procedure_stated':
        if re.search(r'\bby appointment\b',source,re.I) and not re.search(r'\b(?:schedule|book|request|make|arrange)\s+(?:an?\s+)?appointment\b|\bemail\b.*\bappointment\b|\bappointment\b.*\b(?:email|via|through|form|link|portal)\b',source,re.I):
            flags.append('HS-03b: appointments offered but no booking steps detected; review procedure_stated')
    r6=classifications.get('HS-06', {})
    if isinstance(r6, dict) and r6.get('value')=='explicitly_unnecessary':
        quotes=' '.join(r6.get('evidence', []) if isinstance(r6.get('evidence'),list) else [])
        if re.search(r'\bno appointment (?:is )?needed\b|\bwithout (?:an )?appointment\b', quotes, re.I) and not re.search(r'\b(?:prior|previous|attempt|prepar|try|tried|work)\b', quotes, re.I):
            flags.append('HS-06: no-appointment wording is booking logistics, not academic preparation prerequisite; review')
    r3a=classifications.get('HS-03a', {})
    if isinstance(r3a, dict) and r3a.get('value')=='not stated':
        if re.search(r'\broom\s*\d+|\b(?:monday|tuesday|wednesday|thursday|friday|MWF)\b|\b(?:office|building)\s*:', source, re.I):
            flags.append('HS-03a: location/time is present despite not stated classification; review')
    return flags


def compare_to_reference(answer, reference_codes):
    """Compare labels with review draft; differences are NOT automatically errors."""
    got = answer.get('classifications', {}) if isinstance(answer,dict) else {}
    mismatches=[]
    for rid, reference in reference_codes.items():
        observed=got.get(rid, {}).get('value') if isinstance(got.get(rid),dict) else None
        expected=reference['value']
        equal=set(observed)==set(expected) if isinstance(observed,list) and isinstance(expected,list) else observed==expected
        if not equal: mismatches.append({'rule_id':rid,'model_value':observed,'review_draft_value':expected})
    return mismatches
