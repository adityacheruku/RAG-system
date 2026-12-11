"""Bounded, query-local passage retrieval over validated fetched web content.

The transport, not this module, is responsible for DNS/HTTP security. No calls
to search, fetch, model-loading, or generation providers happen here. The
optional embedder/token counter are supplied by the caller.
"""
from dataclasses import dataclass, field
from datetime import datetime, timezone
import hashlib
import ipaddress
import math
import re
import unicodedata
from urllib.parse import urlsplit, urlunsplit

import numpy as np
from bs4 import BeautifulSoup


MAX_QUERY_CHARS = 2000
MAX_QUERIES = 3
MAX_SOURCE_BYTES = 1_000_000
MAX_SOURCE_CHARS = 20_000
MAX_SOURCES = 10
MAX_DEEP_SOURCES = 16
MAX_PASSAGES_PER_SOURCE = 128
MAX_PASSAGES = 384
MAX_DENSE_CANDIDATES = 24
CHUNK_TARGET = 180
CHUNK_LIMIT = 224  # room for model special tokens under MiniLM's 256 limit
CHUNK_VERSION = 'paragraph-sentence-v1'
RANK_LIMIT = 30
RRF_K = 60
BM25_K1 = 1.5
BM25_B = 0.75
DEFAULT_CONTEXT_TOKENS = 1600
MAX_CONTEXT_PASSAGES = 8
MAX_CONTEXT_PER_SOURCE = 2
CONTEXT_OVERHEAD = 24  # serialized field names, delimiters, and other framing


@dataclass(frozen=True)
class Source:
    id: str
    url: str
    title: str
    text: str
    domain: str
    requested_url: str = ''
    content_hash: str = ''
    fetched_at: str = ''
    # Each block records the text offsets and nearest preceding heading.
    sections: tuple = field(default_factory=tuple, repr=False)


@dataclass(frozen=True)
class Passage:
    id: str
    source_id: str
    text: str
    heading: str = ''
    start: int = 0
    end: int = 0
    ordinal: int = 0


def _clean_text(text):
    return ' '.join(unicodedata.normalize('NFC', text).split())


def _digest(text):
    return hashlib.sha256(text.encode('utf-8')).hexdigest()


def canonical_url(url):
    """Conservative comparison key; no tracking-parameter or path assumptions.

    This is metadata validation only, never permission to connect to a URL.
    Query parameters are preserved, and fragments are omitted. Invalid or
    non-public literal addresses are rejected. Host names still require the
    transport's independent public-address checks before every connection.
    """
    if (not isinstance(url, str) or not url or len(url) > 4096
            or '\\' in url or any(c.isspace() or ord(c) < 32 or ord(c) == 127 for c in url)):
        return None
    try:
        parts = urlsplit(url)
        scheme = parts.scheme.lower()
        if (scheme not in ('http', 'https') or not parts.hostname
                or parts.username is not None or parts.password is not None
                or '%' in parts.hostname):
            return None
        host = parts.hostname.rstrip('.').lower()
        port = parts.port
        if not host or port == 0:
            return None
        try:
            literal = ipaddress.ip_address(host)
        except ValueError:
            literal = None
        if literal is not None:
            if not (literal.is_global and not literal.is_multicast and not literal.is_reserved
                    and not literal.is_unspecified and not literal.is_link_local
                    and not literal.is_loopback and not getattr(literal, 'ipv4_mapped', None)):
                return None
            host = literal.compressed
        else:
            host = host.encode('idna').decode('ascii')
            if (host == 'localhost' or host.endswith('.localhost') or len(host) > 253
                    or any(not re.fullmatch(r'[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?', item)
                           for item in host.split('.'))):
                return None
        authority = f'[{host}]' if ':' in host else host
        if port is not None and port != (443 if scheme == 'https' else 80):
            authority += f':{port}'
        return urlunsplit((scheme, authority, parts.path or '/', parts.query, ''))
    except (UnicodeError, ValueError):
        return None


def plan_queries(query: str, mode: str) -> list[str]:
    """Keep the original first, with conservative rule-based optional expansion.

    No generated facts, guessed entities, or changed dates/negations. Only
    explicit simple comparisons and independent question clauses decompose;
    ambiguous, qualified, or otherwise complex text stays as one query.
    """
    if not isinstance(query, str) or not query.strip() or len(query) > MAX_QUERY_CHARS:
        raise ValueError('Invalid query')
    single_modes = {'single', 'quick', 'raw', 'basic'}
    adaptive_modes = {'auto', 'standard', 'deep', 'multi', 'comparison', 'decompose', 'research'}
    if not isinstance(mode, str) or mode not in single_modes | adaptive_modes:
        raise ValueError('Invalid query mode')
    original = query.strip()
    if mode in single_modes:
        return [original]
    normalized = _clean_text(original)
    variants = [original]
    # Don't lose a date, negation, quoted phrase, scope, or comparison criteria.
    qualifier = r'\b(?:not|no|never|without|except|only|before|after|during|since|until|between|for|from|with|in|on|as of|by|at|under|over|latest|current|today|yesterday|tomorrow|now|which|how|when|where|why|what|who|whose|that|because)\b'
    comparison = re.fullmatch(
        r'(?:compare|(?:what (?:is|are) )?(?:the )?differences? between)\s+(.+?)\s+(?:and|versus|vs\.?)\s+(.+?)[?]?',
        normalized, re.IGNORECASE,
    )
    if comparison:
        subjects = list(comparison.groups())
        if all(1 <= len(subject.split()) <= 6 and re.fullmatch(r'[\w .+-]+', subject)
               and not re.search(qualifier, subject, re.IGNORECASE)
               and not re.search(r'\b(?:and|versus|vs)\b', subject, re.IGNORECASE)
               and not re.search(r'\b(?:19|20)\d\d\b', subject) for subject in subjects):
            variants.extend(subjects)
    elif normalized.count('?') >= 2 and normalized.endswith('?'):
        questions = [part.strip() + '?' for part in normalized[:-1].split('?') if part.strip()]
        starts = r'^(?:what|which|who|when|where|why|how|is|are|does|do|did|can)\b'
        dependency = r'\b(?:it|its|they|their|them|this|that|these|those|there|former|latter|both|same|above|previous|then|also|other)\b'
        if (2 <= len(questions) <= MAX_QUERIES - 1
                and all(re.match(starts, part, re.IGNORECASE)
                        and not re.search(dependency, part, re.IGNORECASE) for part in questions)):
            variants.extend(questions)
    result = []
    seen = set()
    for variant in variants:
        key = _clean_text(variant).casefold()
        if key and key not in seen and len(variant) <= MAX_QUERY_CHARS:
            seen.add(key)
            result.append(variant)
    return result[:MAX_QUERIES]


_COVERAGE_STOPWORDS = frozenset({
    'a', 'an', 'the', 'is', 'are', 'was', 'were', 'be', 'been', 'being',
    'have', 'has', 'had', 'do', 'does', 'did', 'will', 'would', 'should',
    'could', 'may', 'might', 'can', 'must', 'to', 'of', 'in', 'on', 'at',
    'by', 'for', 'with', 'from', 'as', 'into', 'about', 'and', 'or', 'but',
    'what', 'which', 'who', 'whom', 'when', 'where', 'why', 'how', 'compare',
    'differences', 'difference', 'between', 'versus', 'vs', 'it', 'its',
    'they', 'their', 'them', 'this', 'that', 'these', 'those',
})


def _stem_term(tok: str) -> str:
    for suffix in ('ations', 'ation', 'ments', 'ment', 'ings', 'ing', 'ies', 'ied', 'als', 'al', 'es', 'ed', 'ly', 's'):
        if len(tok) > len(suffix) + 2 and tok.endswith(suffix):
            return tok[:-3] + 'y' if suffix in ('ies', 'ied') else tok[:-len(suffix)]
    return tok


def _subquestion_terms(text: str) -> set[str]:
    return {_stem_term(t) for t in _lexical_terms(text) if t not in _COVERAGE_STOPWORDS and len(t) > 1}


def build_research_plan(query: str, mode: str) -> dict:
    """Create bounded research objective, subquestions, and execution budgets."""
    initial_queries = plan_queries(query, mode)
    objective = query.strip()
    if mode in {'single', 'quick', 'raw', 'basic'}:
        return {
            'objective': objective,
            'mode': 'quick',
            'subquestions': [objective],
            'initial_queries': initial_queries[:1],
            'budgets': {
                'max_search_calls': 1,
                'max_fetches': 6,
                'max_sources': MAX_SOURCES,
                'max_followups': 0,
                'max_generation_calls': 1,
                'context_tokens': DEFAULT_CONTEXT_TOKENS,
            },
        }

    # Deep mode: preserve plan_queries for initial search, and decompose compound
    # multi-intent questions into explicit subquestions for coverage tracking.
    subquestions = []
    if len(initial_queries) > 1:
        subquestions = initial_queries[1:]
    else:
        normalized = _clean_text(objective)
        # Conservative compound split on '; ' or ', and ' / ' and ' when both sides look like distinct questions/clauses
        parts = re.split(r'\s*(?:;\s*|,\s*and\s+|\s+and\s+(?=(?:who|what|when|where|why|how|which)\b))', normalized, flags=re.IGNORECASE)
        parts = [p.strip().rstrip('?.') + '?' for p in parts if len(_subquestion_terms(p)) >= 2]
        if 2 <= len(parts) <= 3:
            # Propagate primary subject tokens (excluding question words) into follow-up clauses.
            anchor_skip = {'what', 'which', 'who', 'whom', 'when', 'where', 'why', 'how', 'compare', 'only', 'the', 'this', 'that', 'for', 'under'}
            anchor_terms = [
                tok for tok in re.findall(r'\b[A-Z][A-Za-z0-9-]{2,}\b', parts[0])
                if tok.casefold() not in anchor_skip
            ][:2]
            anchored = [parts[0]]
            for p in parts[1:]:
                if anchor_terms and not any(a.casefold() in p.casefold() for a in anchor_terms):
                    anchored.append(f"{' '.join(anchor_terms)} {p}")
                else:
                    anchored.append(p)
            subquestions = anchored
        else:
            subquestions = [objective]

    return {
        'objective': objective,
        'mode': 'deep',
        'subquestions': subquestions[:3],
        'initial_queries': initial_queries[:MAX_QUERIES],
        'budgets': {
            'max_search_calls': 4,
            'max_fetches': 14,
            'max_initial_fetches': 10,
            'max_sources': MAX_DEEP_SOURCES,
            'max_followups': 1,
            'max_generation_calls': 2,
            'context_tokens': 2400,
        },
    }


def assess_coverage(subquestions: list[str], selected: list[Passage]) -> dict:
    """Heuristic potential evidence, not a claim that questions are answered."""
    if not subquestions:
        return {'subquestions': [], 'covered_count': 0, 'total_subquestions': 0, 'coverage_ratio': 1.0, 'unanswered': []}
    missing = re.compile(r'\b(?:unknown|undefined|undetermined|unavailable|unmeasured|not\s+(?:yet\s+)?(?:been\s+)?(?:announced|published|known|measured|defined|determined|specified|available|established|confirmed|decided)|awaiting\s+(?:confirmation|verification))\b', re.I)
    p_terms = [(p, _subquestion_terms(sentence)) for p in selected
               for sentence in re.split(r'(?<=[.!?])\s+', p.text) if not missing.search(sentence)]
    items = []
    unanswered = []
    for sq in subquestions:
        sq_terms = _subquestion_terms(sq)
        if not sq_terms:
            items.append({'question': sq, 'covered': False, 'best_coverage': 0.0, 'matched_passage_ids': []})
            unanswered.append(sq)
            continue
        best = 0.0
        matched_ids = []
        for p, terms in p_terms:
            ov = len(sq_terms & terms) / len(sq_terms)
            if ov >= 0.45:
                matched_ids.append(p.id)
            if ov > best:
                best = ov
        covered = best >= 0.55 or (len(sq_terms) >= 3 and best >= 0.45)
        if not covered:
            unanswered.append(sq)
        items.append({
            'question': sq,
            'covered': covered,
            'best_coverage': round(best, 3),
            'matched_passage_ids': list(dict.fromkeys(matched_ids))[:3],
        })
    covered_count = sum(1 for item in items if item['covered'])
    return {
        'subquestions': items,
        'covered_count': covered_count,
        'total_subquestions': len(items),
        'coverage_ratio': round(covered_count / len(items), 3),
        'unanswered': unanswered,
    }


def extract_source(requested_url: str, final_url: str, body: bytes) -> Source | None:
    """Extract a bounded snapshot with stable identity and actual provenance."""
    final_key = canonical_url(final_url)
    if (not final_key or not canonical_url(requested_url) or not isinstance(body, bytes)
            or not body or len(body) > MAX_SOURCE_BYTES):
        return None
    try:
        soup = BeautifulSoup(body, 'html.parser')
        title_node = soup.find('title') or soup.find('h1')
        title = _clean_text(title_node.get_text(' ', strip=True))[:500] if title_node else ''
        # This eliminates obvious boilerplate and hidden text, not prompt injection.
        for tag in soup.find_all(['script', 'style', 'noscript', 'template', 'nav', 'footer', 'form', 'aside', 'svg', 'iframe', 'head']):
            if tag.parent is not None:
                tag.decompose()
        for tag in soup.find_all(True):
            if tag.parent is None or tag.attrs is None:
                continue
            style = re.sub(r'\s+', '', str(tag.get('style', ''))).lower()
            classes = tag.get('class', [])
            if (tag.has_attr('hidden') or str(tag.get('aria-hidden', '')).lower() == 'true'
                    or 'display:none' in style or 'visibility:hidden' in style
                    or any(c in {'ad', 'sponsored', 'promo', 'advertisement'} for c in classes)):
                tag.decompose()
        tags = {'h1', 'h2', 'h3', 'h4', 'h5', 'h6', 'p', 'li', 'blockquote', 'pre', 'td', 'th'}
        blocks, sections = [], []
        size = 0
        heading = title[:120]
        for tag in soup.find_all(list(tags)):
            # Avoid repeating nested content (e.g. a paragraph inside a list item).
            if any(parent.name in tags for parent in tag.parents):
                continue
            value = _clean_text(tag.get_text(' ', strip=True))
            if not value:
                continue
            sep = 2 if blocks else 0
            remaining = MAX_SOURCE_CHARS - size - sep
            if remaining <= 0:
                break
            value = value[:remaining].rstrip()
            if not value:
                break
            if tag.name.startswith('h') and tag.name[1:].isdigit():
                heading = value[:120]
            start = size + sep
            size = start + len(value)
            blocks.append(value)
            sections.append((start, size, heading))
            if size >= MAX_SOURCE_CHARS:
                break
        if not blocks:
            return None
        text = '\n\n'.join(blocks)
        content_hash = _digest(_clean_text(text))
        source_id = 's_' + _digest(final_key + '\n' + content_hash)
        # Keep the actual final validated destination for display. Remove only
        # the fragment because it was never sent to the transport.
        final_display = final_url.split('#', 1)[0]
        return Source(source_id, final_display, title, text,
                      urlsplit(final_key).hostname or '', requested_url, content_hash,
                      datetime.now(timezone.utc).isoformat(), tuple(sections))
    except (UnicodeError, ValueError, TypeError, RecursionError):
        return None


def deduplicate_sources(sources, max_sources=MAX_SOURCES):
    """Keep first successful result by URL or exact normalized text hash."""
    result = []
    urls = set()
    hashes = set()
    for source in sources:
        if not isinstance(source, Source) or not source.text.strip():
            continue
        key = canonical_url(source.url)
        if not key:
            continue
        content_hash = source.content_hash or _digest(_clean_text(source.text))
        if key in urls or content_hash in hashes:
            # Track alias URL too, so subsequent changed copies of that exact
            # alias cannot re-enter this request's corpus.
            urls.add(key)
            continue
        urls.add(key)
        hashes.add(content_hash)
        result.append(source)
        if len(result) >= max_sources:
            break
    return result


def estimate_tokens(text):
    """Conservative practical estimate, not an exact provider token count.

    Use UTF-8 byte length as a safe upper bound for short contexts, avoiding
    word-count underestimates on punctuation, Unicode and identifiers. A caller
    with a real tokenizer can replace this estimate for larger passages.
    """
    return len(text.encode('utf-8'))


def _count(text, token_count):
    if token_count is None:
        return estimate_tokens(text)
    try:
        value = token_count(text)
        if isinstance(value, (int, np.integer)) and value >= (1 if text else 0):
            return int(value)
    except Exception:
        pass
    return estimate_tokens(text)


def _batch_count(texts, token_count):
    if not texts:
        return []
    batch_fn = getattr(token_count, 'batch', None) if token_count is not None else None
    if callable(batch_fn):
        try:
            values = batch_fn(texts)
            if isinstance(values, list) and len(values) == len(texts) and all(
                    isinstance(v, (int, np.integer)) and v >= (1 if t else 0) for v, t in zip(values, texts)):
                return [int(v) for v in values]
        except Exception:
            pass
    return [_count(t, token_count) for t in texts]


def _embedding_text(heading, text):
    return (heading + '\n' + text) if heading else text


def _fit_end(text, start, end, heading, token_count):
    """Find a fitting prefix, preferring a nearby word boundary."""
    lo, hi = start + 1, end
    best = start
    while lo <= hi:
        middle = (lo + hi) // 2
        if _count(_embedding_text(heading, text[start:middle]), token_count) <= CHUNK_LIMIT:
            best = middle
            lo = middle + 1
        else:
            hi = middle - 1
    if best < end:
        # Never lose non-whitespace content at an artificial boundary.
        last = max(text.rfind(' ', start, best), text.rfind('\n', start, best))
        if last > start + (best - start) // 2:
            best = last
    # Tokenizers can have non-monotonic counts; check the actual prefix again.
    while best > start and _count(_embedding_text(heading, text[start:best]), token_count) > CHUNK_LIMIT:
        best -= 1
    return best


def _source_passages(source, token_count):
    text = source.text
    sections = source.sections or ((0, len(text), source.title[:120]),)
    raw_spans = []
    heading_cache = {}
    for start, end, heading in sections:
        if not 0 <= start < end <= len(text):
            continue
        # Metadata should not consume the entire embedding window. Truncate
        # heading metadata, never the underlying evidence text.
        heading = heading[:120]
        if heading not in heading_cache:
            trimmed = heading
            while trimmed and _count(trimmed, token_count) > CHUNK_LIMIT // 3:
                trimmed = trimmed[:len(trimmed) // 2]
            heading_cache[heading] = (trimmed, _count(trimmed, token_count) if trimmed else 0)
        heading, _ = heading_cache[heading]
        # Prefer sentence boundaries; deterministic whitespace fallback for
        # oversized sentences, and character fallback for unbroken tokens.
        boundaries = [start] + [start + m.end() for m in re.finditer(r'(?<=[.!?])\s+', text[start:end])] + [end]
        for left, right in zip(boundaries, boundaries[1:]):
            while left < right and text[left].isspace():
                left += 1
            while right > left and text[right - 1].isspace():
                right -= 1
            if left < right:
                raw_spans.append((left, right, heading))

    if not raw_spans:
        return []
    span_counts = _batch_count([_embedding_text(h, text[l:r]) for l, r, h in raw_spans], token_count)

    units = []
    for (left, right, heading), cnt in zip(raw_spans, span_counts):
        if cnt <= CHUNK_LIMIT:
            units.append((left, right, heading, cnt))
            continue
        while left < right:
            if _count(_embedding_text(heading, text[left:right]), token_count) <= CHUNK_LIMIT:
                units.append((left, right, heading, _count(_embedding_text(heading, text[left:right]), token_count)))
                break
            cut = _fit_end(text, left, right, heading, token_count)
            if cut <= left and heading:
                # Prefer retaining evidence when unusually costly heading
                # metadata would otherwise preclude even one character.
                heading = ''
                cut = _fit_end(text, left, right, heading, token_count)
            if cut <= left:
                # A broken/unusable counter must not cause an unbounded loop.
                break
            units.append((left, cut, heading, _count(_embedding_text(heading, text[left:cut]), token_count)))
            left = cut
            while left < right and text[left].isspace():
                left += 1

    passages = []
    pending = None

    def emit(unit):
        if unit is None:
            return
        start, end, heading, count = unit
        value = text[start:end]
        if value.strip() and count <= CHUNK_LIMIT:
            ordinal = len(passages)
            pid = 'p_' + _digest(f'{source.id}\n{CHUNK_VERSION}\n{start}:{end}')
            passages.append(Passage(pid, source.id, value, heading, start, end, ordinal))

    for unit in units:
        if pending is None:
            pending = unit
            continue
        left, _, heading, acc_tokens = pending
        _, right, next_heading, next_tokens = unit
        h_tokens = heading_cache.get(heading, ('', 0))[1]
        est_merged = acc_tokens + max(0, next_tokens - h_tokens)
        if heading == next_heading and est_merged <= CHUNK_TARGET:
            merged_tokens = _count(_embedding_text(heading, text[left:right]), token_count)
            if merged_tokens <= CHUNK_TARGET:
                pending = (left, right, heading, merged_tokens)
                continue
        emit(pending)
        if len(passages) >= MAX_PASSAGES_PER_SOURCE:
            return passages
        pending = unit
    emit(pending)
    return passages[:MAX_PASSAGES_PER_SOURCE]


def chunk_sources(sources: list[Source], token_count=None, max_sources=MAX_SOURCES) -> list[Passage]:
    """Produce exact offset-addressable passages; share the global cap fairly."""
    groups = [_source_passages(source, token_count) for source in deduplicate_sources(sources, max_sources=max_sources)]
    result = []
    for ordinal in range(MAX_PASSAGES_PER_SOURCE):
        for group in groups:
            if ordinal < len(group):
                result.append(group[ordinal])
                if len(result) >= MAX_PASSAGES:
                    return result
    return result


def _rank_scores(scores, passages, *, positive_only):
    candidates = [(p.id, float(score)) for p, score in zip(passages, scores)
                  if np.isfinite(score) and (score > 0 or not positive_only)]
    return [pid for pid, _ in sorted(candidates, key=lambda pair: (-pair[1], pair[0]))[:RANK_LIMIT]]


def reciprocal_rank_fusion(rankings, k=RRF_K):
    """Fuse ranking IDs; absent IDs contribute nothing, duplicates count once."""
    if not isinstance(k, int) or k <= 0:
        raise ValueError('Invalid fusion constant')
    scores = {}
    for ranking in rankings:
        seen = set()
        for rank, pid in enumerate(ranking, start=1):
            if pid not in seen:
                scores[pid] = scores.get(pid, 0.0) + 1.0 / (k + rank)
                seen.add(pid)
    return sorted(scores, key=lambda pid: (-scores[pid], pid))


def _lexical_terms(text):
    return re.findall(r'\w+', text.casefold())


def _bm25_scores(query, documents, k1=BM25_K1, b=BM25_B):
    """Compute Okapi BM25 scores without external vocabulary/matrix allocation."""
    q_terms = list(dict.fromkeys(_lexical_terms(query)))
    n_docs = len(documents)
    scores = np.zeros(n_docs, dtype=float)
    if not q_terms or not n_docs:
        return scores
    doc_tokens = [_lexical_terms(doc) for doc in documents]
    avgdl = sum(len(t) for t in doc_tokens) / n_docs
    if avgdl <= 0:
        return scores
    q_set = set(q_terms)
    df = {}
    tfs = []
    for tokens in doc_tokens:
        counts = {}
        for tok in tokens:
            if tok in q_set:
                counts[tok] = counts.get(tok, 0) + 1
        tfs.append(counts)
        for tok in counts:
            df[tok] = df.get(tok, 0) + 1
    for term in q_terms:
        n_q = df.get(term, 0)
        if n_q == 0:
            continue
        idf = math.log((n_docs - n_q + 0.5) / (n_q + 0.5) + 1.0)
        for i, counts in enumerate(tfs):
            tf = counts.get(term, 0)
            if tf:
                dl = len(doc_tokens[i])
                denom = tf + k1 * (1.0 - b + b * dl / avgdl)
                scores[i] += idf * (tf * (k1 + 1.0)) / denom
    return scores


def rank_passages(query, passages, embed=None, dense_cap=MAX_DENSE_CANDIDATES) -> list[Passage]:
    """BM25 + batched dense ranking, with RRF and sparse-only fallback."""
    unique = {}
    for passage in passages:
        if passage.text.strip():
            unique.setdefault(passage.id, passage)
        if len(unique) >= MAX_PASSAGES:
            break
    passages = list(unique.values())
    if not passages or not isinstance(query, str) or not query.strip():
        return []
    documents = [_embedding_text(p.heading, p.text) for p in passages]
    scores = _bm25_scores(query, documents)
    # Zero lexical overlap is not evidence of relevance. In particular,
    # never turn an all-zero vector into a spurious corpus-order ranking.
    sparse = _rank_scores(scores, passages, positive_only=True)
    dense = []
    if embed is not None:
        if dense_cap and len(passages) > dense_cap:
            sparse_set = set(sparse[:dense_cap])
            keep = [i for i, p in enumerate(passages) if p.id in sparse_set]
            seen_sources = {passages[i].source_id for i in keep}
            for i, p in enumerate(passages):
                if p.source_id not in seen_sources:
                    keep.append(i)
                    seen_sources.add(p.source_id)
            keep.sort()
            sub_passages = [passages[i] for i in keep]
            sub_docs = [documents[i] for i in keep]
        else:
            sub_passages, sub_docs = passages, documents
        try:
            vectors = np.asarray(embed([query] + sub_docs), dtype=float)
            if vectors.ndim == 2 and vectors.shape[0] == len(sub_passages) + 1 and vectors.shape[1] > 0:
                valid = np.isfinite(vectors).all(axis=1)
                with np.errstate(over='ignore', invalid='ignore', divide='ignore'):
                    norms = np.linalg.norm(vectors, axis=1)
                    valid &= np.isfinite(norms) & (norms > 0)
                    if valid[0]:
                        cosine = np.full(len(sub_passages), np.nan)
                        rows = valid[1:]
                        cosine[rows] = (vectors[1:][rows] / norms[1:][rows, None]) @ (vectors[0] / norms[0])
                        # A cosine score is not a confidence/probability. A
                        # model-specific cutoff requires separate calibration.
                        dense = _rank_scores(cosine, sub_passages, positive_only=False)
        except Exception:
            # The injected adapter can be absent, time out or return malformed
            # values. No implicit retry, download, or other side effect.
            dense = []
    return [unique[pid] for pid in reciprocal_rank_fusion([sparse, dense])]


def select_context(ranked, max_tokens=DEFAULT_CONTEXT_TOKENS, token_count=None,
                   max_passages=MAX_CONTEXT_PASSAGES, max_per_source=MAX_CONTEXT_PER_SOURCE) -> list[Passage]:
    """Bound context by token cost and redundancy, never clip cited passages."""
    if not isinstance(max_tokens, int) or max_tokens < 0:
        raise ValueError('Invalid context budget')
    selected, seen_ids, seen_text, signatures, per_source = [], set(), set(), [], {}
    remaining = max_tokens
    # Batch count bounded windows rather than excluding candidates before knowing
    # which fit. This preserves smaller passages from a source after oversized ones.
    ranked = list(ranked)[:MAX_PASSAGES]
    for offset in range(0, len(ranked), max(1, max_passages * 3)):
        if len(selected) >= max_passages: break
        candidates = ranked[offset:offset + max(1, max_passages * 3)]
        serialized = [f'{p.id}\n{p.source_id}\n{_embedding_text(p.heading, p.text)}' for p in candidates]
        sizes = _batch_count(serialized, token_count)
        for passage, raw_size in zip(candidates, sizes):
            fingerprint = _digest(_clean_text(passage.text))
            if (not passage.text.strip() or passage.id in seen_ids or fingerprint in seen_text
                    or per_source.get(passage.source_id, 0) >= max_per_source): continue
            size = raw_size + CONTEXT_OVERHEAD
            if size > remaining: continue
            tokens = _lexical_terms(passage.text)
            ptoks = set(tokens)
            # Near copies with different ordered facts are not interchangeable.
            critical = tuple(re.findall(r'(?<!\w)[+-]?\d+(?:\.\d+)?|\b(?:not|no|never|without|before|after|more|less|only|some|all|may|must|will|inlet|outlet|input|output)\b', passage.text.casefold()))
            if ptoks and any(critical == prior and len(ptoks & prev) / len(ptoks | prev) >= .85 and
                             [t for t in tokens if t in prev] == [t for t in old if t in ptoks]
                             for prev, prior, old in signatures if prev): continue
            selected.append(passage); remaining -= size
            seen_ids.add(passage.id); seen_text.add(fingerprint); signatures.append((ptoks,critical,tokens))
            per_source[passage.source_id] = per_source.get(passage.source_id,0)+1
            if len(selected) >= max_passages: break
    return selected
