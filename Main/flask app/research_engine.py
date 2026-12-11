"""Local research workflow; provider boundaries are injected for offline use."""
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
import time
import threading

# Jobs may finish before a provider returns. Slots remain held until each task exits.
_FETCH_POOL = ThreadPoolExecutor(max_workers=4, thread_name_prefix="rag-fetch")
_FETCH_SLOTS = threading.BoundedSemaphore(4)

from evidence_verifier import verify_claims
from retrieval import (
    MAX_DEEP_SOURCES,
    MAX_SOURCES,
    assess_coverage,
    build_research_plan,
    canonical_url,
    chunk_sources,
    deduplicate_sources,
    extract_source,
    rank_passages,
    select_context,
)


class Cancelled(Exception):
    pass


class InvalidEvidence(ValueError):
    pass


def validate_generation(raw, passages):
    """Check references and verbatim quotes, not semantic entailment."""
    selected = {p.id: p for p in passages}
    if not isinstance(raw, dict) or raw.get('status') not in ('answered', 'partial', 'insufficient', 'conflicting'):
        raise InvalidEvidence('Invalid response schema')
    status = raw['status']
    claims = raw.get('claims')
    if not isinstance(claims, list) or len(claims) > 12:
        raise InvalidEvidence('Invalid claims')
    if status == 'insufficient':
        if claims:
            raise InvalidEvidence('Insufficient status cannot include claims')
        return status, []
    if not claims:
        raise InvalidEvidence('Missing claims')
    verified = []
    for claim in claims:
        if not isinstance(claim, dict):
            raise InvalidEvidence('Invalid claim')
        text = claim.get('text')
        refs = claim.get('citations')
        if not isinstance(text, str) or not text.strip() or len(text) > 1200 or not isinstance(refs, list) or not 1 <= len(refs) <= 4:
            raise InvalidEvidence('Invalid claim or references')
        citations = []
        for ref in refs:
            if not isinstance(ref, dict):
                raise InvalidEvidence('Invalid reference')
            pid, quote = ref.get('passage_id'), ref.get('quote')
            if not isinstance(pid, str) or pid not in selected or not isinstance(quote, str) or not 12 <= len(quote) <= 500:
                raise InvalidEvidence('Unknown passage or invalid quote')
            passage = selected[pid]
            if quote not in passage.text:
                raise InvalidEvidence('Quote not present in selected passage')
            item = {'passage_id': pid, 'source_id': passage.source_id, 'quote': quote}
            if item not in citations:
                citations.append(item)
        verified.append({'text': text.strip(), 'citations': citations})
    if status == 'conflicting' and len({c['source_id'] for claim in verified for c in claim['citations']}) < 2:
        raise InvalidEvidence('Conflict must reference at least two sources')
    return status, verified


def _result(status, claims, sources, passages, diagnostics,
            research_plan=None, coverage=None, verification_summary=None):
    used = {p.source_id for p in passages}
    answer_text = '\n\n'.join(c['text'] for c in claims) if claims else 'Insufficient evidence to answer this question reliably.'
    payload = {
        'status': status,
        'answer': answer_text,
        'claims': claims,
        'sources': [{'id': s.id, 'url': s.url, 'title': s.title, 'domain': s.domain,
                     'content_hash': s.content_hash, 'fetched_at': s.fetched_at}
                    for s in sources if s.id in used],
        'passages': [{'id': p.id, 'source_id': p.source_id, 'text': p.text} for p in passages],
        'diagnostics': diagnostics,
        'citation_validation': (
            'Deterministic provenance and proposition-local quantity, qualifier, relation and possible-conflict checks. '
            'These conservative heuristics are not semantic entailment or factual truth guarantees.'
        ),
    }
    if research_plan is not None:
        payload['research_plan'] = research_plan
    if coverage is not None:
        payload['coverage'] = coverage
    if verification_summary is not None:
        payload['verification_summary'] = verification_summary
    return payload


class ResearchEngine:
    """Search, bounded adaptive fetch, hybrid ranking, constrained synthesis, and verification."""
    def __init__(self, search, fetch, embed, generate, token_count=None, synthetic=False):
        self.search, self.fetch, self.embed, self.generate = search, fetch, embed, generate
        self.token_count = token_count
        self.synthetic = synthetic

    def run(self, query, mode, cancelled, report, deadline):
        diagnostics = {
            'synthetic': self.synthetic, 'search_calls': 0, 'fetched': 0,
            'failed_sources': 0, 'passages': 0, 'selected': 0, 'generation_calls': 0,
            'followup_rounds': 0, 'followup_queries': 0, 'unsupported_claims_withheld': 0,
            'provider_tokens': [], 'stage_ms': {},
        }
        started = time.monotonic()
        stage_start = started
        previous = None

        def check():
            if cancelled.is_set():
                raise Cancelled()
            if time.monotonic() >= deadline:
                raise TimeoutError('Research deadline exceeded')

        def stage(name, **counts):
            nonlocal previous, stage_start
            check()
            now = time.monotonic()
            if previous:
                diagnostics['stage_ms'][previous] = round((now - stage_start) * 1000, 1)
            previous, stage_start = name, now
            report(name, **counts)

        stage('planning')
        plan = build_research_plan(query, mode)
        effective_mode = plan['mode']
        # Reserve part of the wall-clock budget for ranking/synthesis/verification.
        retrieval_deadline = deadline - min(30 if effective_mode == 'deep' else 15,
                                            max(0, (deadline - started) * .35))
        budgets = plan['budgets']
        max_search_calls = budgets['max_search_calls']
        max_fetches = budgets['max_fetches']
        initial_fetch_limit = budgets.get('max_initial_fetches', max_fetches)
        max_sources = budgets['max_sources']
        context_tokens = budgets['context_tokens']
        queries = plan['initial_queries']
        subquestions = plan['subquestions']

        seen_queries = set()
        seen_urls = set()
        all_sources_ordered = []
        search_failures = 0
        fetches_attempted = 0

        def run_searches(query_list, per_query_limit, max_candidates):
            nonlocal search_failures
            hits_by_query = []
            for planned in query_list:
                check()
                if diagnostics['search_calls'] >= max_search_calls:
                    break
                if time.monotonic() >= retrieval_deadline:
                    diagnostics['retrieval_budget_exhausted'] = True
                    break
                qkey = ' '.join(planned.casefold().split())
                if qkey in seen_queries:
                    continue
                seen_queries.add(qkey)
                diagnostics['search_calls'] += 1
                try:
                    hits = self.search(planned, min(retrieval_deadline, time.monotonic() + 8))
                except Exception:
                    search_failures += 1
                    continue
                hits_by_query.append(hits[:per_query_limit] if isinstance(hits, list) else [])

            candidates = []
            for i in range(per_query_limit):
                for hits in hits_by_query:
                    if i >= len(hits):
                        continue
                    hit = hits[i]
                    url = hit.get('link') if isinstance(hit, dict) else None
                    key = canonical_url(url)
                    if key and key not in seen_urls:
                        seen_urls.add(key)
                        candidates.append(url)
                        if len(candidates) >= max_candidates:
                            return candidates
            return candidates

        def fetch_candidates(candidates, progress_stage):
            nonlocal fetches_attempted
            if not candidates:
                return []
            remaining_fetches = max(0, max_fetches - fetches_attempted)
            batch = candidates[:remaining_fetches]
            if not batch:
                return []
            fetches_attempted += len(batch)
            sources_by_order = {}

            def retrieve(url):
                check()
                if time.monotonic() >= retrieval_deadline:
                    return None
                page = self.fetch(url, min(retrieval_deadline, time.monotonic() + 8))
                return extract_source(url, page.final_url, page.body)

            pending = {}
            next_index = 0
            try:
                while pending or next_index < len(batch):
                    check()
                    if time.monotonic() >= retrieval_deadline:
                        diagnostics['retrieval_budget_exhausted'] = True
                        diagnostics['failed_sources'] += len(pending) + len(batch) - next_index
                        break
                    while next_index < len(batch) and len(pending) < 2:
                        if not _FETCH_SLOTS.acquire(blocking=False):
                            break
                        try:
                            future = _FETCH_POOL.submit(retrieve, batch[next_index])
                        except BaseException:
                            _FETCH_SLOTS.release()
                            raise
                        future.add_done_callback(lambda _future: _FETCH_SLOTS.release())
                        pending[future] = next_index
                        next_index += 1
                    if not pending:
                        cancelled.wait(min(0.05, max(0, retrieval_deadline - time.monotonic())))
                        continue
                    done, _ = wait(
                        pending,
                        timeout=min(0.2, max(0, retrieval_deadline - time.monotonic())),
                        return_when=FIRST_COMPLETED,
                    )
                    for future in done:
                        order = pending.pop(future)
                        try:
                            source = future.result()
                        except Exception:
                            source = None
                        if source is None:
                            diagnostics['failed_sources'] += 1
                        else:
                            diagnostics['fetched'] += 1
                            sources_by_order[order] = source
                    if done:
                        report(
                            progress_stage,
                            fetched=diagnostics['fetched'],
                            failed=diagnostics['failed_sources'],
                            candidates=len(batch),
                        )
            finally:
                for future in pending:
                    future.cancel()
            return [sources_by_order[i] for i in sorted(sources_by_order)]

        def bounded_embed(texts):
            check()
            diagnostics['dense_attempted'] = True
            try:
                vectors = self.embed(texts)
            except Exception:
                diagnostics['dense_adapter_failed'] = True
                raise
            check()
            return vectors

        def rank_and_select(raw_sources):
            sources = deduplicate_sources(raw_sources, max_sources=max_sources)
            diagnostics['unique_sources'] = len(sources)
            passages = chunk_sources(sources, token_count=self.token_count, max_sources=max_sources)
            check()
            diagnostics['passages'] = len(passages)
            ranked = rank_passages(
                query, passages, bounded_embed if self.embed is not None else None
            ) if passages else []
            check()
            selected = select_context(
                ranked,
                max_tokens=context_tokens,
                token_count=self.token_count,
                max_passages=8 if effective_mode == 'quick' else 10,
            )
            diagnostics['selected'] = len(selected)
            return sources, selected

        stage('searching', queries=len(queries))
        initial_candidates = run_searches(queries, initial_fetch_limit, initial_fetch_limit)
        if search_failures and search_failures == diagnostics['search_calls']:
            raise RuntimeError('Search unavailable')
        diagnostics['search_failures'] = search_failures

        stage('fetching', candidates=len(initial_candidates))
        all_sources_ordered.extend(fetch_candidates(initial_candidates, 'fetching'))

        stage('ranking')
        sources, selected = rank_and_select(all_sources_ordered)
        coverage = assess_coverage(subquestions, selected)
        diagnostics['coverage'] = coverage['coverage_ratio']

        # Phase C: Bounded targeted follow-up retrieval in Deep mode ONLY when gaps exist.
        if (
            effective_mode == 'deep'
            and budgets['max_followups'] > 0
            and (not selected or coverage['unanswered'])
            and diagnostics['search_calls'] < max_search_calls
            and fetches_attempted < max_fetches
            and time.monotonic() < retrieval_deadline - 1.5
        ):
            followup_queries = []
            for gap in coverage['unanswered']:
                gkey = ' '.join(gap.casefold().split())
                if gkey not in seen_queries:
                    followup_queries.append(gap)
                elif len(subquestions) == 1 and len(gap) <= 1975:
                    # Preserve original terms/qualifiers; ask for primary documentation once.
                    alternate = gap.rstrip('?') + ' primary source evidence'
                    if ' '.join(alternate.casefold().split()) not in seen_queries:
                        followup_queries.append(alternate)
            if followup_queries:
                stage('gap_analysis', unanswered=len(followup_queries), coverage=coverage['coverage_ratio'])
                diagnostics['followup_rounds'] = 1
                diagnostics['followup_queries'] = len(followup_queries)
                stage('followup_search', queries=len(followup_queries))
                extra_candidates = run_searches(
                    followup_queries,
                    max(2, max_fetches - fetches_attempted),
                    max_fetches - fetches_attempted,
                )
                diagnostics['search_failures'] = search_failures
                if extra_candidates:
                    stage('followup_fetch', candidates=len(extra_candidates))
                    all_sources_ordered.extend(fetch_candidates(extra_candidates, 'followup_fetch'))
                    stage('ranking')
                    sources, selected = rank_and_select(all_sources_ordered)
                    coverage = assess_coverage(subquestions, selected)
                    diagnostics['coverage'] = coverage['coverage_ratio']

        plan_summary = {
            'objective': plan['objective'],
            'mode': plan['mode'],
            'subquestions': subquestions,
            'budgets': {
                'search_calls_used': diagnostics['search_calls'],
                'search_calls_max': max_search_calls,
                'fetches_used': fetches_attempted,
                'fetches_max': max_fetches,
                'sources_max': max_sources,
                'context_tokens_max': context_tokens,
            },
        }

        if not selected:
            diagnostics['stage_ms']['ranking'] = round((time.monotonic() - stage_start) * 1000, 1)
            diagnostics['elapsed_ms'] = round((time.monotonic() - started) * 1000, 1)
            return _result(
                'insufficient', [], sources, [], diagnostics,
                research_plan=plan_summary,
                coverage=coverage,
                verification_summary={'supported': 0, 'partially_supported': 0, 'conflicting': 0,
                                      'unsupported_withheld': 0, 'insufficient': True, 'conflicts': []},
            )

        stage('synthesizing', passages=len(selected))
        status, claims = 'insufficient', []
        max_gen = budgets['max_generation_calls']
        for attempt in range(max_gen):
            check()
            diagnostics['generation_calls'] += 1
            raw = self.generate(query, selected, min(deadline, time.monotonic() + 35), attempt > 0)
            # Usage metadata originates in the adapter, not model JSON.
            if isinstance(raw, tuple) and len(raw) == 2:
                raw, usage = raw
                if isinstance(usage, dict):
                    diagnostics['provider_tokens'].append({
                        k: v for k, v in usage.items()
                        if k in ('input', 'output', 'total') and type(v) is int and 0 <= v <= 1_000_000
                    })
            check()
            try:
                status, claims = validate_generation(raw, selected)
                break
            except InvalidEvidence:
                diagnostics['invalid_generation'] = True
                if attempt + 1 < max_gen and deadline - time.monotonic() > 5:
                    report('validating', retry=True)
                    continue
                break

        stage('verifying', claims=len(claims))
        verification = verify_claims(query, status, claims, selected)
        status = verification['status']
        claims = verification['claims']
        diagnostics['unsupported_claims_withheld'] = verification['withheld_claims']
        diagnostics['supported_claims'] = verification['summary']['supported']
        diagnostics['total_claims'] = len(claims) + verification['withheld_claims']

        stage('validating', claims=len(claims))
        diagnostics['stage_ms']['validating'] = round((time.monotonic() - stage_start) * 1000, 1)
        diagnostics['elapsed_ms'] = round((time.monotonic() - started) * 1000, 1)

        if status == 'answered' and (
            search_failures
            or diagnostics['failed_sources']
            or diagnostics.get('retrieval_budget_exhausted')
            or (effective_mode == 'deep' and coverage['unanswered'])
        ):
            status = 'partial'

        plan_summary['budgets']['generation_calls_used'] = diagnostics['generation_calls']
        plan_summary['budgets']['generation_calls_max'] = max_gen
        return _result(
            status, claims, sources, selected, diagnostics,
            research_plan=plan_summary,
            coverage=coverage,
            verification_summary=verification['summary'],
        )
