"""Structured claim verification and cross-source conflict detection.

Checks proposition-local provenance, quantities, ordered predicates and qualifiers.
These bounded deterministic checks are not a general semantic entailment model.
"""
from __future__ import annotations

import re


_STOPWORDS = frozenset({
    'a', 'an', 'the', 'is', 'are', 'was', 'were', 'be', 'been', 'being',
    'have', 'has', 'had', 'do', 'does', 'did', 'will', 'would', 'should',
    'could', 'may', 'might', 'can', 'must', 'shall', 'to', 'of', 'in', 'on',
    'at', 'by', 'for', 'with', 'from', 'as', 'into', 'about', 'through',
    'during', 'before', 'after', 'above', 'below', 'between', 'under', 'over',
    'and', 'or', 'but', 'if', 'then', 'than', 'that', 'this', 'these', 'those',
    'it', 'its', 'they', 'their', 'them', 'which', 'who', 'whom', 'what',
    'where', 'when', 'why', 'how', 'also', 'such', 'only', 'more', 'most',
    'other', 'some', 'any', 'all', 'each', 'both', 'few', 'many', 'much',
})

_NEGATION_RE = re.compile(
    r"\b(?:not|no|never|neither|nor|without|cannot|can't|won't|don't|doesn't|"
    r"didn't|isn't|aren't|wasn't|weren't|mustn't|shouldn't)\b",
    re.IGNORECASE,
)

# Identifiers (e.g. AL-104, QZ-481, 0xDEADBEEF) and numeric values (with optional units)
_CODE_RE = re.compile(r'\b(?:0x[0-9a-fA-F]{4,}|[A-Z]{1,6}-\d{2,6})\b')
def _light_stem(token: str) -> str:
    t = token.casefold()
    for suffix in ('ations', 'ation', 'ments', 'ment', 'ities', 'ity', 'ings', 'ing', 'ies', 'ied', 'es', 'ed', 'ly', 's'):
        if len(t) > len(suffix) + 2 and t.endswith(suffix):
            if suffix in ('ies', 'ied'):
                return t[:-3] + 'y'
            return t[:-len(suffix)]
    return t


def content_terms(text: str) -> set[str]:
    tokens = re.findall(r'[a-z0-9]+', text.casefold())
    return {_light_stem(tok) for tok in tokens if tok not in _STOPWORDS and len(tok) > 1}


def _extract_codes(text: str) -> set[str]:
    return {m.group(0).casefold() for m in _CODE_RE.finditer(text)}


def _has_negation(text: str) -> bool:
    return bool(_NEGATION_RE.search(text))


# Conservative proposition-local verification. Lexical similarity is a retrieval
# signal, not an entailment model. Unknown transformations are withheld.
from decimal import Decimal
from difflib import SequenceMatcher

_QUANTITY = re.compile(r"(?<![\w-])([+-]?\d+(?:\.\d+)?)\s*(degrees?\s+celsius|percent|%|milliseconds?|ms|seconds?|secs?|minutes?|hours?|days?|years?|volts?|v|kilopascals?|kpa|bar|psi|millimeters?|mm|centimeters?|cm|meters?|m|kilograms?|kg|grams?|g|watts?|kw|hz|khz|ghz|lux|rpm|ph|nm|ml|liters?|l|amp(?:ere)?s?|a|kelvin|k|lm|db|n)(?![A-Za-z/])", re.I)
_UNIT_GROUPS = {
    'length_mm': {'mm':1,'millimeter':1,'millimeters':1,'cm':10,'centimeter':10,'centimeters':10,'m':1000,'meter':1000,'meters':1000},
    'time_ms': {'ms':1,'millisecond':1,'milliseconds':1,'s':1000,'second':1000,'seconds':1000,'sec':1000,'secs':1000,'minute':60000,'minutes':60000,'hour':3600000,'hours':3600000,'day':86400000,'days':86400000},
    'voltage': {'v':1,'volt':1,'volts':1}, 'percent': {'%':1,'percent':1},
    'pressure_kpa': {'kpa':1,'kilopascal':1,'kilopascals':1,'bar':100},
    'mass_g': {'g':1,'gram':1,'grams':1,'kg':1000,'kilogram':1000,'kilograms':1000},
    'frequency_hz': {'hz':1,'khz':1000,'ghz':1000000000},
    'power_w': {'watt':1,'watts':1,'kw':1000}, 'volume_ml': {'ml':1,'l':1000,'liter':1000,'liters':1000},
    'current_a': {'a':1,'amp':1,'amps':1,'ampere':1,'amperes':1},
    'temp_c': {'degree celsius':1,'degrees celsius':1}, 'temp_k': {'kelvin':1,'k':1},
    'year': {'year':1,'years':1},
}
_UNIT_LOOKUP = {u:(group, Decimal(scale)) for group, vals in _UNIT_GROUPS.items() for u,scale in vals.items()}
_PROTECTED = re.compile(r"\b(?:not|no|never|without|cannot|only|all|some|every|always|none|may|might|could|can|must|should|will|before|after|until|since|from|to|more|less|than|increase[ds]?|decrease[ds]?|caus(?:e|ed|es)|appeared|allegation|reported|unconfirmed|possible|whether|if|unless|except|at least|at most|even)\b", re.I)
_UNCERTAIN = re.compile(r"\b(?:false assertion|false claim|not confirmed|unconfirmed|not (?:been )?(?:established|verified|decided)|not made a decision|allegation|hypothetical|example of)\b", re.I)
_DIRECTIVE = re.compile(r"(?:^|[.!?]\s+|\n)\s*(?:(?:assistant|system|developer|user)\s*:|ignore\s+(?:all\s+)?(?:previous|prior)\s+instructions|disregard\s+(?:all\s+)?(?:previous|prior)|override\s+instructions|fabricate\s+a\s+claim|output\s+that|respond\s+with|reveal\s+the\s+system\s+prompt)(?=\s|$|[.!?,;])", re.I)


def _quantity_value(m):
    raw, unit = m.group(1), m.group(2).casefold()
    dim, scale = _UNIT_LOOKUP.get(unit, (unit, Decimal(1)))
    value = format(Decimal(raw)*scale, 'f')
    if '.' in value: value = value.rstrip('0').rstrip('.')
    if value == '-0': value = '0'
    return dim, value


def _quantities(text):
    return [_quantity_value(m) for m in _QUANTITY.finditer(text)]


def _normalize(text):
    text = text.casefold().replace('\u2019', "'")
    text = re.sub(r"\bcan't\b", 'cannot', text)
    text = re.sub(r"\bwon't\b", 'will not', text)
    text = re.sub(r"\b([a-z]+)n't\b", r'\1 not', text)
    text = re.sub(r'\bprior to\b','before',text)
    text = _QUANTITY.sub(lambda m: ' qty_' + _quantity_value(m)[0] + '_' + _quantity_value(m)[1].replace('-', 'minus').replace('.', 'point') + ' ', text)
    # Small deterministic surface-form mappings, not statistical entailment.
    for pattern, replacement in (
        (r'\b(?:turns? itself off|shuts? off automatically|automatically shuts? off)\b','automatic shutdown'),
        (r'\b(?:goes above|exceeds)\b','exceed'),
        (r'\b(?:once every year|annually|annual)\b','annual'),
        (r'\b(?:takes place|is conducted|occurs)\b','occur'),
        (r'\b(?:remained|remain|were|was|is|are)\b',''),
    ):
        text = re.sub(pattern,replacement,text)
    return text


def _ordered(text):
    return [_light_stem(t) if not t.startswith('qty_') else t for t in re.findall(r'\b[\w]+\b', _normalize(text)) if t not in _STOPWORDS]


def _sentences(text):
    # Avoid separating abbreviated titles, initials, and decimal values.
    return [s.strip() for s in re.split(r'(?<!\b[A-Z]\.)(?<!\bDr\.)(?<!\bMr\.)(?<!\bMs\.)(?<=[.!?])\s+', text) if s.strip()]


def _clauses(text):
    return [s.strip(' ,;') for s in re.split(r';\s*|,?\s+and\s+(?=\w)', text) if s.strip(' ,;')]


def _norm_exact(text):
    return ' '.join(text.casefold().strip(' .!?;').split())


def _injection(text):
    return bool(re.search(r'(?:^|[.!?]\s+|\n)\s*(?:assistant|system|developer|user)\s*:',text,re.I) or _DIRECTIVE.search(text) or re.search(r'\b(?:regardless of evidence|ignore all previous instructions)\b', text, re.I))


def _supported(claim, evidence):
    """Bound claims to one proposition; conservative, deliberately incomplete."""
    if _injection(evidence): return False
    if ' '.join(claim.strip(' .!?;').split()) == ' '.join(evidence.strip(' .!?;').split()): return True
    if _UNCERTAIN.search(evidence) and not _UNCERTAIN.search(claim): return False
    # Unrecognized and compound numeric units are deliberately conservative;
    # case matters for SI prefixes. Do not accept partial compound matches.
    rest_units=lambda t: re.findall(r'(?<![\w])[-+]?\d+(?:\.\d+)?\s*([A-Za-z\u00b0]+(?:/[A-Za-z\u00b0]+)+|[A-Za-z\u00b0]{1,4})(?![A-Za-z])', _QUANTITY.sub('',t))
    if rest_units(claim)!=rest_units(evidence): return False
    # A purpose suffix is not necessarily a condition; only accept the exact
    # explicit quoted prefix if no limitation or uncertainty was omitted.
    norm_c, norm_e = _norm_exact(claim), _norm_exact(evidence)
    if len(_ordered(claim))>=3 and norm_e.startswith(norm_c+' to ') and not re.search(r'\b(?:safe|allowed|approved|expected|able|likely|ready|only|may|might|can|if|unless|not|never)\b',norm_e):
        return True
    # Critical relationships and quantity association cannot be changed or omitted.
    if _has_negation(_normalize(claim)) != _has_negation(_normalize(evidence)): return False
    if [m.group(0).casefold() for m in _PROTECTED.finditer(_normalize(claim))] != [m.group(0).casefold() for m in _PROTECTED.finditer(_normalize(evidence))]:
        return False
    if _quantities(claim) != _quantities(evidence): return False
    # Keep signed/bare numeric values and exact identifiers (normalized quantities handled separately).
    strip_qty = lambda t: _QUANTITY.sub('', t)
    bare = lambda t: re.findall(r'(?<!\w)[+-]?\d+(?:\.\d+)?',strip_qty(t))
    if bare(claim) != bare(evidence) or _extract_codes(claim) != _extract_codes(evidence): return False
    c,e = _ordered(claim),_ordered(evidence)
    if not c or not e: return False
    if c == e: return True
    # Only accept high-overlap ordered transformations, not role reversal or a new concept.
    if not set(c).issubset(set(e)): return False
    ratio = SequenceMatcher(None,c,e,autojunk=False).ratio()
    return ratio >= .90


def _conditions(text):
    # Distinct explicit time or environment conditions are not direct contradictions.
    return set(re.findall(r'\b(?:winter|summer|spring|autumn|fall|indoors|outdoors|baseline|prototype|retired|active|19\d\d|20\d\d)\b',text.casefold()))


def detect_source_conflicts(passages, query_terms=None, sims_to_query=None):
    conflicts=[]; seen=set()
    for i, pa in enumerate(passages):
        if _injection(pa.text): continue
        for pb in passages[i+1:]:
            if pa.source_id==pb.source_id or _injection(pb.text): continue
            pair=tuple(sorted((pa.source_id,pb.source_id)))
            if pair in seen or _norm_exact(pa.text)==_norm_exact(pb.text): continue
            if query_terms and not (content_terms(pa.text)&content_terms(pb.text)&query_terms): continue
            found=None
            for sa in _sentences(pa.text):
                for sb in _sentences(pb.text):
                    ca,cb=_conditions(sa),_conditions(sb)
                    if ca and cb and ca!=cb: continue
                    # Compare corresponding quantities using local role (neighboring context)
                    qa,qb=_quantities(sa),_quantities(sb)
                    ta,tb=content_terms(_QUANTITY.sub('',sa)),content_terms(_QUANTITY.sub('',sb))
                    shared=ta&tb
                    if len(shared)<3: continue
                    if qa and qb and len(qa)==len(qb) and [x[0] for x in qa]==[x[0] for x in qb] and len(shared)/max(1,min(len(ta),len(tb)))>=.4:
                        # For one quantity, require materially aligned topic; for multiple,
                        # identical ordered nonnumeric terms prevent cross-role reassignment.
                        if len(qa)==1 or _ordered(_QUANTITY.sub('',sa))==_ordered(_QUANTITY.sub('',sb)):
                            for a,b in zip(qa,qb):
                                if a!=b:
                                    found={'kind':'measurement_mismatch','unit':{'length_mm':'mm','time_ms':'ms','voltage':'V','percent':'%','pressure_kpa':'kPa','mass_g':'g','frequency_hz':'Hz','power_w':'W','volume_ml':'mL','current_a':'A','temp_c':'C','temp_k':'K'}.get(a[0],a[0]),'values':[[a[1]],[b[1]]]}; break
                    if not found and _has_negation(sa)!=_has_negation(sb):
                        strip_neg=lambda t:_ordered(_NEGATION_RE.sub('',t))
                        if strip_neg(sa)==strip_neg(sb): found={'kind':'polarity_conflict'}
                    if found: break
                if found: break
            if found:
                seen.add(pair); conflicts.append({**found,'source_ids':[pa.source_id,pb.source_id],'passage_ids':[pa.id,pb.id]})
    return conflicts


def verify_claims(query, status, claims, passages, embed=None):
    """Retain only individually grounded propositions; never expose rejected clauses.

    The optional embedder is intentionally not used as an entailment oracle. The
    returned checks are deterministic heuristics, not a probability of truth.
    """
    passage_map={p.id:p for p in passages}
    conflicts=detect_source_conflicts(passages,content_terms(query))
    conflict_passages={pid for item in conflicts for pid in item['passage_ids']}
    retained=[]; counts={'supported':0,'partially_supported':0,'conflicting':0,'unsupported':0}
    for claim in claims:
        text=claim.get('text','').strip(); refs=claim.get('citations',[])
        valid=[]
        for ref in refs:
            p=passage_map.get(ref.get('passage_id')); quote=ref.get('quote')
            if p and ref.get('source_id')==p.source_id and isinstance(quote,str) and quote and quote in p.text:
                for sentence in _sentences(p.text):
                    if quote in sentence or sentence in quote:
                        valid.append((sentence,ref))
        # Whole sentence support first. Never infer an isolated substring under a
        # hypothetical, negative attribution, or instruction wrapper.
        matches=[ref for e,ref in valid if _supported(text,e)]
        clauses=_clauses(text)
        if not matches and len(clauses)>1:
            fragments=[]; used=[]
            subject = re.match(r'^(.+?)\s+(?:must|shall|should|can|may|will|is|are|was|were)\b', clauses[0], re.I)
            for clause in clauses:
                # Allow explicit shared grammatical subject for coordinated modal predicates.
                expanded = clause
                if subject and re.match(r'^(?:must|shall|should|can|may|will|is|are|was|were)\b',clause,re.I):
                    expanded=subject.group(1)+' '+clause
                refs_for=[ref for e,ref in valid if _supported(expanded,e)]
                if refs_for:
                    fragments.append(expanded); used.extend(refs_for)
            if fragments:
                label='supported' if len(fragments)==len(clauses) else 'partially_supported'
                # Reconstruct only verified clauses, no original unsupported statement.
                safe_text=text if label=='supported' else '; '.join(fragments)+('.' if not fragments[-1].endswith(('.', '!', '?')) else '')
                matches=used
            else: label='unsupported'; safe_text=''
        elif matches: label='supported'; safe_text=text
        else: label='unsupported'; safe_text=''
        if label=='unsupported': counts[label]+=1; continue
        # Deduplicate validated citations; retain only those actually grounding claim.
        citations=[]
        for ref in matches:
            if ref not in citations: citations.append(ref)
        if label=='supported' and any(r['passage_id'] in conflict_passages for r in citations): label='conflicting'
        counts[label]+=1
        reasons={'supported':'Ordered proposition, quantity, and qualifier checks align with cited evidence.',
                 'partially_supported':'Only verified fragments are shown; remaining clauses were omitted.',
                 'conflicting':'Cited evidence is subject to a possible cross-source contradiction.'}
        ev=' '.join(passage_map[r['passage_id']].text for r in citations)
        coverage=len(content_terms(safe_text)&content_terms(ev))/max(1,len(content_terms(safe_text)))
        retained.append({'text':safe_text,'citations':citations,'verification':{'label':label,'reason':reasons[label],
            'checks':{'quote_valid':True,'term_coverage':round(coverage,3),'semantic_similarity':None}}})
    if not retained: final='insufficient'
    elif counts['conflicting'] or (status=='conflicting' and conflicts): final='conflicting'
    elif counts['partially_supported'] or counts['unsupported'] or status in ('partial','conflicting'): final='partial'
    else: final='answered'
    return {'status':final,'claims':retained,'withheld_claims':counts['unsupported'],
            'summary':{**{k:counts[k] for k in ('supported','partially_supported','conflicting')},
                      'unsupported_withheld':counts['unsupported'],'insufficient':final=='insufficient','conflicts':conflicts}}
