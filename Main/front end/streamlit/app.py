"""Local search interface. Research UI is opt-in; the original route remains available."""
import ipaddress
import math
import os
import re
import string
import time
from urllib.parse import urlsplit

import requests
import streamlit as st
import session_history

DEMO_MODE = os.getenv("RAG_DEMO") == "1"
RESEARCH_UI = os.getenv("RAG_RESEARCH_UI") == "1"
BASE_URL = "http://127.0.0.1:5014" if DEMO_MODE else "http://127.0.0.1:5004"
FLASK_URL = BASE_URL + "/query"
JOBS_URL = BASE_URL + "/research/jobs"
ACTIVE = {"queued", "running"}
TERMINAL = {"completed", "failed", "cancelled"}
MAX_POLLS = 180
MAX_HISTORY = 10
JOB_TTL_MINUTES = 10
MAX_FOLLOWUP_CHARS = 450

DEMO_EXAMPLES = (
    ("Quick: What is RAG?", "What is RAG?", "Quick"),
    ("Deep: TF-IDF vs Dense", "Compare TF-IDF and dense retrieval", "Deep"),
    ("Deep: Conflict check", "conflict peak output", "Deep"),
    ("Quick: Partial source", "partial demo RAG", "Quick"),
    ("Quick: Abstain", "Unrelated zeppelin itinerary", "Quick"),
)

st.set_page_config(
    page_title="RAG Research" if RESEARCH_UI else "RAG Search",
    layout="wide" if RESEARCH_UI else "centered",
    initial_sidebar_state="auto",
)


def safe_text(text):
    """Display untrusted text with wrapping, without enabling HTML, links or images."""
    if not isinstance(text, str):
        return
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    # Escape all Markdown punctuation, including autolink/image delimiters. Never
    # use model- or page-generated Markdown as markup or reference targets.
    escaped = ''.join('\\' + c if c in string.punctuation else c for c in text)
    st.markdown(escaped, unsafe_allow_html=False)


def execute_search(query):
    try:
        with requests.Session() as session:
            session.trust_env = False
            response = session.post(FLASK_URL, json={"query": query}, timeout=(3, 45))
        if response.status_code == 200:
            payload = response.json()
            answer = payload.get('answer') if isinstance(payload, dict) else None
            if not isinstance(answer, str) or not answer.strip():
                st.error("The service returned an invalid response. Please try again.")
                return None
            session_history.add(st.session_state, query, answer)
            return answer
        messages = {400: "Please enter a valid question of up to 2,000 characters.",
                    404: "No usable information was found for this question.",
                    413: "Your request is too large.",
                    429: "Too many searches. Please wait a minute and try again.",
                    503: "The service is busy. Please try again shortly."}
        st.error(messages.get(response.status_code, "The search service could not complete your request."))
    except requests.Timeout:
        st.error("The search timed out. Please try again.")
    except (requests.RequestException, ValueError):
        st.error("The search service is unavailable. Please try again.")
    return None


def legacy_ui():
    st.title("RAG Search")
    st.caption("Ask a question and receive a response based on retrieved information.")
    if DEMO_MODE:
        st.info("Demo mode - synthetic sources and responses. No live search or model calls.")
    session_history.entries(st.session_state)
    with st.form("search_form"):
        query = st.text_input("Your question", key="query_input", placeholder="What would you like to know?")
        submitted = st.form_submit_button("Search", type="primary")
    if submitted:
        st.session_state.pop('latest_query', None)
        st.session_state.pop('latest_answer', None)
        if not query.strip():
            st.warning("Enter a question to start a search.")
        else:
            with st.spinner("Searching and preparing a response..."):
                answer = execute_search(query.strip())
            if answer:
                st.session_state['latest_query'] = query.strip()
                st.session_state['latest_answer'] = answer
    st.button("Clear history", on_click=session_history.clear, args=(st.session_state,))
    if 'latest_query' in st.session_state and 'latest_answer' in st.session_state:
        st.divider()
        st.subheader("Response")
        st.caption("Question")
        safe_text(st.session_state['latest_query'])
        st.caption("Answer" + (" - Synthetic demo" if DEMO_MODE else ""))
        safe_text(st.session_state['latest_answer'])


def job_id_valid(value):
    return isinstance(value, str) and bool(re.fullmatch(r"[A-Za-z0-9_-]{1,128}", value))


def known_status(value, statuses):
    return isinstance(value, str) and value in statuses


def api_call(method, url, expected_status, body=None, timeout=(2, 4)):
    """Bounded loopback UI requests. Never relay provider messages or exceptions."""
    errors = {400: "The query or request was invalid.",
              404: "This research job is no longer available.",
              409: "This research job is still active.",
              413: "The request was too large.",
              429: "Too many requests. Please wait and try again.",
              503: "The service is busy. Please try again shortly."}
    try:
        with requests.Session() as session:
            session.trust_env = False
            options = {"timeout": timeout, "allow_redirects": False}
            if method == 'post':
                if body is not None:
                    options['json'] = body
                response = session.post(url, **options)
            elif method == 'get':
                response = session.get(url, **options)
            elif method == 'delete':
                response = session.delete(url, **options)
            else:
                raise ValueError("Unsupported local request method")
        accepted = (expected_status,) if isinstance(expected_status, int) else expected_status
        if response.status_code not in accepted:
            return None, errors.get(response.status_code, "The research service could not complete the request."), response.status_code
        if method == 'delete':
            return {}, None, response.status_code
        payload = response.json()
        if isinstance(payload, dict):
            return payload, None, response.status_code
        return None, "The research service returned an invalid response.", response.status_code
    except requests.Timeout:
        return None, "The connection timed out. The job may still be running.", None
    except (requests.RequestException, ValueError):
        return None, "The research service is unavailable or returned an invalid response.", None


def current_job():
    return st.session_state.get('research_job')


def _latest_followup_summary():
    """Extract a bounded, non-persistent summary of the latest completed run if opted in."""
    if not st.session_state.get('research_followup_enabled'):
        return None
    history = st.session_state.get('research_history', [])
    for item in reversed(history):
        snap = item.get('snapshot', {})
        if snap.get('status') == 'completed':
            res = snap.get('result', {})
            if res.get('status') in ('answered', 'partial', 'conflicting') and res.get('claims'):
                q_cap = MAX_FOLLOWUP_CHARS // 3
                s_cap = MAX_FOLLOWUP_CHARS - q_cap
                q_prev = str(item.get('query', ''))[:q_cap]
                c_prev = ' '.join(str(c.get('text', '')) for c in res.get('claims', [])[:2])[:s_cap]
                return {'query': q_prev, 'summary': c_prev}
    return None


def _compose_submission_query(raw_query):
    """Prepend compact session-only follow-up context only when explicitly opted in."""
    followup = _latest_followup_summary()
    if not followup:
        return raw_query, False
    prefix = f"[Follow-up context from previous question '{followup['query']}': {followup['summary']}] "
    combined = prefix + raw_query
    if len(combined) <= 2000:
        return combined, True
    # If question alone is near the 2000-char ceiling, keep the question unclipped.
    return raw_query, False


def start_job(query, mode):
    # Reset the previous current result, but preserve explicitly reviewed history.
    submitted_query, used_followup = _compose_submission_query(query)
    followup_omitted = bool(_latest_followup_summary()) and not used_followup
    st.session_state.pop('research_job', None)
    st.session_state.pop('research_clear_notice', None)
    st.session_state.pop('focused_citation', None)
    st.session_state['research_history_selection'] = ''
    payload, error, _ = api_call('post', JOBS_URL, 202, {"query": submitted_query, "mode": mode})
    if error:
        st.error(error)
        st.caption("A timed-out submission may have reached the local service. Check before retrying.")
        return
    if not job_id_valid(payload.get('job_id')) or not known_status(payload.get('status'), ACTIVE):
        st.error("The service returned an invalid job acknowledgement.")
        return
    st.session_state['research_job'] = {
        'id': payload['job_id'], 'query': query, 'mode': mode,
        'used_followup': used_followup,
        'followup_omitted': followup_omitted,
        'snapshot': payload, 'started': time.monotonic(), 'polls': 0,
        'failures': 0, 'poll_error': None, 'recorded': False,
        'cancel_requested': False,
    }


def active(job):
    return bool(job and job['snapshot'].get('status') in ACTIVE)


def paused(job):
    return job['polls'] >= MAX_POLLS or job['failures'] >= 3


def discard_job(job_id):
    """Best-effort removal of a known terminal job; no provider calls or redirects."""
    if not job_id_valid(job_id):
        return False
    _, error, code = api_call('delete', JOBS_URL + '/' + job_id, (200, 204, 404), timeout=(1, 1))
    return error is None and code in (200, 204, 404)


def discard_warning():
    return ("Some server jobs could not be discarded. The local service normally expires "
            f"terminal jobs after {JOB_TTL_MINUTES} minutes; clearing does not erase provider-side data.")


def record_terminal(job):
    if job['snapshot'].get('status') in TERMINAL and not job['recorded']:
        history = st.session_state.setdefault('research_history', [])
        history.append({'id': job['id'], 'query': job['query'], 'mode': job['mode'],
                        'snapshot': job['snapshot']})
        # The server may still hold terminal jobs dropped from this bounded UI history.
        for old_job in history[:-MAX_HISTORY]:
            if not discard_job(old_job['id']):
                st.session_state['research_eviction_warning'] = True
        del history[:-MAX_HISTORY]
        job['recorded'] = True


def poll_job(job):
    if not active(job) or paused(job):
        return
    job['polls'] += 1
    payload, error, code = api_call('get', JOBS_URL + '/' + job['id'], 200)
    if code == 404:
        job['snapshot'] = {'status': 'failed', 'stage': 'expired'}
        job['poll_error'] = error
        record_terminal(job)
        return
    if error or payload.get('job_id') != job['id'] or not known_status(payload.get('status'), ACTIVE | TERMINAL):
        job['failures'] += 1
        job['poll_error'] = error or "The research service returned an invalid status response."
        return
    job['snapshot'] = payload
    job['poll_error'] = None
    job['failures'] = 0
    record_terminal(job)


def cancel_job(job):
    if not active(job):
        return
    payload, error, code = api_call('post', JOBS_URL + '/' + job['id'] + '/cancel', 200)
    if code == 404:
        job['snapshot'] = {'status': 'failed', 'stage': 'expired'}
        job['poll_error'] = error
        record_terminal(job)
        return
    if error or payload.get('job_id') != job['id'] or not known_status(payload.get('status'), ACTIVE | TERMINAL):
        st.error(error or "The service did not confirm the cancellation request.")
        return
    job['cancel_requested'] = True
    job['polls'] = 0
    job['failures'] = 0
    # The cancel acknowledgement need not include progress or result. Recheck
    # a 'completed' response via GET so a race with completion is not hidden.
    status = payload['status']
    if status == 'completed' and not isinstance(payload.get('result'), dict):
        poll_job(job)
    else:
        job['snapshot'] = {**job['snapshot'], **payload}
        job['poll_error'] = None
        record_terminal(job)


STAGES = {
    'queued': 'Queued', 'planning': 'Planning', 'plan': 'Planning',
    'search': 'Searching', 'searching': 'Searching',
    'fetch': 'Fetching sources', 'fetching': 'Fetching sources',
    'retrieval': 'Retrieving passages', 'retrieving': 'Retrieving passages',
    'ranking': 'Ranking passages', 'rank': 'Ranking passages',
    'reranking': 'Ranking passages', 'chunking': 'Preparing passages',
    'gap_analysis': 'Checking subquestion coverage',
    'followup_search': 'Targeted follow-up search',
    'followup_fetch': 'Fetching follow-up sources',
    'generating': 'Synthesizing answer', 'generation': 'Synthesizing answer',
    'synthesis': 'Synthesizing answer', 'synthesizing': 'Synthesizing answer',
    'verifying': 'Verifying claims',
    'validating': 'Checking citations', 'validation': 'Checking citations',
    'verification': 'Checking citations',
    'completed': 'Completed', 'cancelled': 'Cancelled', 'failed': 'Failed',
    'cancel_requested': 'Cancellation requested',
    'expired': 'Job unavailable', 'running': 'Running',
}

STAGE_PROGRESS = {
    'queued': 0.05, 'planning': 0.12, 'searching': 0.25, 'fetching': 0.42,
    'ranking': 0.58, 'gap_analysis': 0.64, 'followup_search': 0.70,
    'followup_fetch': 0.76, 'synthesizing': 0.84, 'verifying': 0.92,
    'validating': 0.97, 'completed': 1.0,
}


def stage_label(stage):
    return STAGES.get(stage, 'Processing') if isinstance(stage, str) else 'Processing'


def _format_event_line(event):
    label = stage_label(event.get('stage'))
    details = []
    for key, text in (('queries', 'queries'), ('candidates', 'candidates'),
                      ('fetched', 'fetched'), ('failed', 'failed'),
                      ('unanswered', 'gaps'), ('passages', 'passages'), ('claims', 'claims')):
        val = event.get(key)
        if type(val) is int and val >= 0:
            details.append(f"{val} {text}")
    return f"{label} ({', '.join(details)})" if details else label


def list_dicts(value, limit):
    return [entry for entry in value[:limit] if isinstance(entry, dict)] if isinstance(value, list) else []


def _safe_int(value, default=0):
    return value if type(value) is int and value >= 0 else default


def render_activity(job):
    snapshot = job['snapshot']
    status = snapshot.get('status')
    events = list_dicts(snapshot.get('progress'), 100)
    if job.get('followup_omitted'):
        st.caption("Follow-up context omitted because the combined input exceeds 2,000 characters. Your full question was sent independently.")

    if status in ACTIVE:
        with st.container(border=True):
            st.subheader("Research in progress")
            safe_text(job['query'])
            cur_stage = snapshot.get('stage')
            progress = max(
                [STAGE_PROGRESS.get(cur_stage, 0.3) if isinstance(cur_stage, str) else 0.3]
                + [STAGE_PROGRESS.get(e.get('stage'), 0.0) for e in events if isinstance(e.get('stage'), str)]
            )
            st.progress(progress, text=f"{status.capitalize()} - {stage_label(cur_stage)}")
            st.caption(f"Mode: {job['mode'].capitalize()} | Elapsed: {max(0, int(time.monotonic() - job['started']))}s")
            if job['cancel_requested']:
                st.warning("Cancellation requested. Waiting for the server; an in-flight provider call may still finish or incur charges.")
            if st.button("Cancel research", key='cancel_research', disabled=job['cancel_requested']):
                cancel_job(job)
            if active(job) and paused(job):
                st.warning("Automatic status checks are paused. The job may still be running.")
                if st.button("Resume status checks", key='resume_research'):
                    job['polls'] = job['failures'] = 0
                    poll_job(job)
            with st.expander("Activity - reported stages", expanded=True):
                if events:
                    for step_num, event in enumerate(events, start=1):
                        st.caption(f"{step_num}. {_format_event_line(event)}")
                else:
                    st.caption("No stage events received yet.")
        if job['poll_error']:
            st.warning(job['poll_error'])
        return

    # Completed / terminal states: keep execution metadata compact so the Answer leads.
    if status == 'completed':
        note = f"Completed ({job['mode'].capitalize()} mode)"
        if job.get('used_followup'):
            note += " | Follow-up context applied"
        if job['cancel_requested']:
            note += " | The job completed before cancellation took effect."
        st.caption(note)
    elif status == 'cancelled':
        st.warning("Research cancelled by the server. No answer is shown. An already-started provider call may still finish or incur charges.")
    else:
        st.error("Research did not complete. No answer is shown.")

    if job['poll_error']:
        st.warning(job['poll_error'])
    if events:
        with st.expander(f"Activity - reported stages ({len(events)})", expanded=False):
            for step_num, event in enumerate(events, start=1):
                st.caption(f"{step_num}. {_format_event_line(event)}")


def record_map(records, limit):
    indexed = {}
    for record in list_dicts(records, limit):
        identifier = record.get('id')
        if isinstance(identifier, str) and identifier and len(identifier) <= 128:
            indexed.setdefault(identifier, record)
    return indexed


def public_http_url(value):
    """Conservative syntactic check of links; never fetch them in the frontend."""
    if not isinstance(value, str) or not value or len(value) > 4096:
        return None
    if any(c.isspace() or ord(c) < 32 or ord(c) == 127 for c in value) or '\\' in value:
        return None
    try:
        parts = urlsplit(value)
        host = parts.hostname
        if (parts.scheme.lower() not in ('http', 'https') or not host or
                parts.username is not None or parts.password is not None or '%' in host or
                parts.port not in (None, 443 if parts.scheme.lower() == 'https' else 80)):
            return None
        try:
            ip = ipaddress.ip_address(host)
        except ValueError:
            host = host.rstrip('.')
            if ('.' not in host or host.endswith(('.localhost', '.local', '.internal')) or
                    not re.fullmatch(r"[a-zA-Z0-9.-]+", host) or
                    # Reject dotted numeric/hex encodings which browsers may parse as IPs.
                    re.fullmatch(r"(?:[0-9]+|0[xX][0-9a-fA-F]+)(?:\.(?:[0-9]+|0[xX][0-9a-fA-F]+))*", host)):
                return None
        else:
            if (not ip.is_global or ip.is_multicast or ip.is_reserved or
                    (ip.version == 6 and ip.ipv4_mapped is not None)):
                return None
    except ValueError:
        return None
    return value


DIAGNOSTIC_LABELS = {
    'source_count': 'Sources', 'sources_retrieved': 'Sources retrieved',
    'sources_fetched': 'Sources fetched', 'retrieved_sources': 'Sources retrieved',
    'passage_count': 'Passages', 'candidate_count': 'Candidates',
    'selected_count': 'Selected passages', 'selected_passages': 'Selected passages',
    'claim_count': 'Claims', 'supported_claims': 'Supported claims',
    'total_claims': 'Total claims', 'citation_count': 'Citations',
    'dropped_citations': 'Dropped citations', 'search_calls': 'Search calls',
    'followup_rounds': 'Follow-up rounds', 'followup_queries': 'Follow-up queries',
    'unsupported_claims_withheld': 'Unsupported claims withheld',
    'generation_calls': 'Generation calls', 'duration_ms': 'Duration (ms)',
    'elapsed_ms': 'Elapsed (ms)', 'elapsed_seconds': 'Elapsed (seconds)',
    'dense_available': 'Dense retrieval available', 'dense_used': 'Dense retrieval used',
    'fallback_used': 'Fallback used', 'budget_exhausted': 'Budget exhausted',
    'warning_count': 'Warnings', 'coverage': 'Coverage', 'fetch_failures': 'Fetch failures',
    'fetched': 'Sources fetched', 'failed_sources': 'Failed sources',
    'passages': 'Passages', 'selected': 'Selected passages', 'synthetic': 'Synthetic data',
    'invalid_generation': 'Invalid generation rejected',
}


def _claim_verification_state(claim):
    ver = claim.get('verification')
    if not isinstance(ver, dict):
        return None, None
    label = ver.get('label')
    labels = {
        'supported': 'Supported',
        'partially_supported': 'Partially supported',
        'conflicting': 'Conflicting',
        'unsupported': 'Unsupported',
    }
    return label, labels.get(label)


def synthesize_grounded_takeaway(status, valid_claims, withheld_count=0, conflicts=None):
    """Build a concise user-facing summary strictly from validated claims and citations.

    Never reads raw unvalidated answer text and never reintroduces withheld claims.
    """
    if status in ('insufficient', 'insufficient_evidence', 'no_evidence', 'unsupported', 'abstained') or not valid_claims:
        if withheld_count > 0:
            return f"Insufficient verified evidence to answer reliably ({withheld_count} unverified claim(s) withheld)."
        return "Insufficient evidence to answer this question reliably from retrieved sources."

    lines = []
    if status == 'conflicting':
        lines.append("Sources disagree on key findings. Review the conflicting evidence below before relying on any single figure:")
    elif status == 'partial':
        lines.append("Partial answer based on currently verified evidence (some sources or subquestions were incomplete):")

    if isinstance(conflicts, list) and conflicts:
        for conflict in conflicts[:2]:
            if isinstance(conflict, dict) and conflict.get('kind') == 'measurement_mismatch':
                vals = conflict.get('values')
                unit = str(conflict.get('unit', '')).strip()
                if isinstance(vals, list) and len(vals) == 2:
                    v1 = ', '.join(str(x) for x in vals[0]) if isinstance(vals[0], list) else str(vals[0])
                    v2 = ', '.join(str(x) for x in vals[1]) if isinstance(vals[1], list) else str(vals[1])
                    lines.append(f"Reported values differ across sources: {v1} {unit} vs {v2} {unit}.".strip())

    # Synthesize from validated claims with inline citation markers, avoiding duplicates.
    seen = set()
    bullets = []
    for item in valid_claims:
        text = item['text'].strip()
        key = ' '.join(text.casefold().split())
        if key in seen:
            continue
        seen.add(key)
        markers = ' '.join(item['markers'])
        bullets.append(f"{text} {markers}".strip())
        if len(bullets) >= 3:
            break
    lines.extend(bullets)
    if withheld_count > 0:
        lines.append(f"Note: {withheld_count} ungrounded claim(s) were withheld.")
    return '\n'.join(lines)


def render_diagnostics(diagnostics, research_plan=None, valid_claims=None):
    with st.expander("Diagnostics - local, sanitized"):
        if not isinstance(diagnostics, dict):
            st.caption("No diagnostics received.")
            return
        count = 0
        for key, label in DIAGNOSTIC_LABELS.items():
            value = diagnostics.get(key)
            if isinstance(value, bool):
                st.caption(f"{label}: {'yes' if value else 'no'}")
                count += 1
            elif type(value) is int or (type(value) is float and math.isfinite(value)):
                st.caption(f"{label}: {value}")
                count += 1
        timings = diagnostics.get('stage_ms', diagnostics.get('timings_ms'))
        if isinstance(timings, dict):
            for key in STAGES:
                value = timings.get(key)
                if type(value) is int or (type(value) is float and math.isfinite(value)):
                    st.caption(f"{STAGES[key]} (ms): {value}")
                    count += 1
        if isinstance(research_plan, dict) and isinstance(research_plan.get('budgets'), dict):
            b = research_plan['budgets']
            st.caption(
                f"Budgets: searches {_safe_int(b.get('search_calls_used'))}/{_safe_int(b.get('search_calls_max'))}, "
                f"fetches {_safe_int(b.get('fetches_used'))}/{_safe_int(b.get('fetches_max'))}, "
                f"generations {_safe_int(b.get('generation_calls_used'))}/{_safe_int(b.get('generation_calls_max'))}"
            )
            count += 1
        if valid_claims:
            st.caption("Verification signals (heuristic lexical/semantic checks, not truth probabilities):")
            for idx, item in enumerate(valid_claims, start=1):
                ver = item.get('verification') if isinstance(item.get('verification'), dict) else {}
                checks = ver.get('checks') if isinstance(ver.get('checks'), dict) else {}
                cov = checks.get('term_coverage')
                sim = checks.get('semantic_similarity')
                parts = [f"Claim {idx}: {ver.get('label', 'checked')}"]
                if type(cov) in (int, float) and math.isfinite(cov):
                    parts.append(f"term overlap={round(cov, 2)}")
                if type(sim) in (int, float) and math.isfinite(sim):
                    parts.append(f"cosine={round(sim, 2)}")
                st.caption(" | ".join(parts))
                count += 1
        if not count:
            st.caption("No displayable diagnostic counters. Raw provider details are intentionally hidden.")


def render_coverage_panel(research_plan, coverage):
    if not isinstance(coverage, dict) and not isinstance(research_plan, dict):
        return
    subqs = list_dicts(coverage.get('subquestions') if isinstance(coverage, dict) else [], 6)
    if not subqs:
        return
    covered = _safe_int(coverage.get('covered_count') if isinstance(coverage, dict) else 0)
    total = _safe_int(coverage.get('total_subquestions') if isinstance(coverage, dict) else len(subqs), len(subqs))
    with st.expander(f"Research plan & coverage ({covered}/{total} subquestions with potential evidence)", expanded=False):
        if isinstance(research_plan, dict) and isinstance(research_plan.get('objective'), str):
            st.caption("Objective")
            safe_text(research_plan['objective'])
        for idx, item in enumerate(subqs, start=1):
            q_text = item.get('question')
            state = "Potential evidence found" if item.get('covered') else "Unresolved gap"
            if isinstance(q_text, str) and q_text.strip():
                safe_text(f"{idx}. [{state}] {q_text}")


def render_focused_evidence(focused, sources, passages, source_labels, marker_by_passage, view_job_id=None):
    if not isinstance(focused, dict):
        return
    if view_job_id and focused.get('job_id') != view_job_id:
        return
    pid = focused.get('passage_id')
    sid = focused.get('source_id')
    if (not isinstance(pid, str) or not isinstance(sid, str)
            or pid not in passages or sid not in sources
            or passages[pid].get('source_id') != sid):
        return
    source = sources[sid]
    passage = passages[pid]
    marker = marker_by_passage.get(pid, pid)
    with st.container(border=True):
        top_left, top_right = st.columns([4, 1])
        with top_left:
            st.subheader(f"Focused evidence [{marker}]")
        with top_right:
            if st.button("Close", key="close_focused_evidence"):
                st.session_state.pop('focused_citation', None)
                st.rerun()
        safe_text(f"Source {source_labels[sid]}: {source.get('title') or source.get('domain') or 'Untitled'}")
        quote = focused.get('quote')
        if isinstance(quote, str) and quote:
            st.caption("Cited excerpt")
            safe_text(quote)
        st.caption("Full passage")
        snippet = passage.get('text', '')
        safe_text(snippet[:1400] + (' ... [preview truncated]' if len(snippet) > 1400 else ''))


def render_result(result, view_job_id=None):
    if not isinstance(result, dict):
        st.error("The completed job did not contain a usable result.")
        return
    status = result.get('status')
    insufficient = status in ('insufficient', 'insufficient_evidence', 'no_evidence', 'unsupported', 'abstained')
    if insufficient:
        st.warning("Insufficient evidence to support an answer.")
    elif status == 'partial':
        st.warning("Partial result - some evidence or research steps were unavailable.")
    elif status == 'conflicting':
        st.warning("Conflicting evidence - sources disagree. Source independence has not been established. Inspect the cited passages below.")
    elif status != 'answered':
        st.error("The service returned an unknown result status; the answer is not shown.")
        return

    ver_summary = result.get('verification_summary') if isinstance(result.get('verification_summary'), dict) else {}
    sources = record_map(result.get('sources'), 50)
    passages = record_map(result.get('passages'), 300)
    source_labels = {source_id: f'S{index}' for index, source_id in enumerate(sources, start=1)}
    marker_by_passage = {}
    number_by_source = {}
    for passage in passages.values():
        source_id = passage.get('source_id')
        if isinstance(source_id, str) and source_id in source_labels:
            number_by_source[source_id] = number_by_source.get(source_id, 0) + 1
            marker_by_passage[passage['id']] = f"{source_labels[source_id]}.P{number_by_source[source_id]}"

    source_quotes = {}
    raw_claims = [] if insufficient else list_dicts(result.get('claims'), 12)
    valid_claims = []
    client_withheld = 0

    for claim in raw_claims:
        content = claim.get('text')
        if not isinstance(content, str) or not content.strip():
            continue
        ver_obj = claim.get('verification')
        if isinstance(ver_obj, dict) and ver_obj.get('label') == 'unsupported':
            client_withheld += 1
            continue
        references = []
        valid_cits = []
        for citation in list_dicts(claim.get('citations'), 4):
            source_id = citation.get('source_id')
            passage_id = citation.get('passage_id')
            quote = citation.get('quote')
            if (not isinstance(source_id, str) or source_id not in sources or
                    not isinstance(passage_id, str) or passage_id not in passages):
                continue
            passage = passages[passage_id]
            passage_text = passage.get('text')
            if (passage.get('source_id') != source_id or not isinstance(quote, str) or
                    not 12 <= len(quote) <= 500 or not isinstance(passage_text, str) or quote not in passage_text):
                continue
            marker = f"[{marker_by_passage[passage_id]}]"
            if marker not in references:
                references.append(marker)
                valid_cits.append({'source_id': source_id, 'passage_id': passage_id, 'quote': quote, 'marker': marker})
            quotes = source_quotes.setdefault(source_id, [])
            if (passage_id, quote) not in quotes:
                quotes.append((passage_id, quote))
        if references:
            valid_claims.append({
                'text': content.strip(),
                'markers': references,
                'citations': valid_cits,
                'verification': claim.get('verification'),
            })
        else:
            client_withheld += 1

    withheld_total = _safe_int(ver_summary.get('unsupported_withheld')) + client_withheld

    st.subheader("Answer" + (" - Synthetic demo" if DEMO_MODE else ""))

    # Compact, mobile-friendly verification summary strip (single line instead of 4 tall stacked metrics).
    if not insufficient and ver_summary:
        parts = []
        for key, label in (('supported', 'Supported'), ('partially_supported', 'Partial'),
                           ('conflicting', 'Conflicting'), ('unsupported_withheld', 'Withheld')):
            val = _safe_int(ver_summary.get(key))
            if val > 0:
                parts.append(f"{label}: {val}")
        if parts:
            st.caption("Evidence status: " + " | ".join(parts))

    # U02: Concise user-facing takeaway constructed strictly from validated claims.
    takeaway = synthesize_grounded_takeaway(
        status,
        valid_claims,
        withheld_count=withheld_total,
        conflicts=ver_summary.get('conflicts'),
    )
    with st.container(border=True):
        st.caption("Key takeaway (grounded in verified claims)")
        safe_text(takeaway)

    st.caption("Markers such as [S1.P1] identify a source and passage in Source inspection below. "
               "Reference and verbatim quote checks do not prove that a claim is supported or correct.")

    if client_withheld > 0:
        st.caption("A claim was withheld because no valid evidence reference was found.")
    if not valid_claims and not insufficient:
        st.warning("No answer with a valid claim-level evidence reference was returned.")

    # U03 & U04: Detailed structured claims with accessible status labels and navigable citation buttons.
    if valid_claims:
        st.subheader(f"Verified claims ({len(valid_claims)})")
        for idx, item in enumerate(valid_claims):
            raw_label, nice_label = _claim_verification_state(item)
            with st.container(border=True):
                if nice_label:
                    if raw_label == 'supported':
                        st.caption(f"Status: [Supported]")
                    elif raw_label == 'conflicting':
                        st.caption("Status: [Conflicting] - sources disagree; independence not established")
                    elif raw_label == 'partially_supported':
                        st.caption(f"Status: [Partially supported] - partial evidence grounding")
                    else:
                        st.caption(f"Status: [{nice_label}]")
                safe_text(item['text'])
                safe_text("Evidence: " + " ".join(item['markers']))
                # Interactive citation navigation buttons (safe session-state jump to passage).
                cit_cols = st.columns(min(4, max(1, len(item['citations']))))
                for c_idx, cit in enumerate(item['citations']):
                    with cit_cols[c_idx % len(cit_cols)]:
                        if st.button(f"Inspect {cit['marker']}", key=f"inspect_{idx}_{cit['passage_id']}"):
                            st.session_state['focused_citation'] = {
                                'job_id': view_job_id,
                                'source_id': cit['source_id'],
                                'passage_id': cit['passage_id'],
                                'quote': cit['quote'],
                            }

    # Dedicated focused-evidence inspector when user clicks an interactive citation marker.
    focused = st.session_state.get('focused_citation')
    render_focused_evidence(focused, sources, passages, source_labels, marker_by_passage, view_job_id=view_job_id)

    render_coverage_panel(result.get('research_plan'), result.get('coverage'))

    st.subheader(f"Source inspection ({len(sources)})")
    if not sources:
        st.caption("No sources were returned for inspection.")
    focused_sid = (
        focused.get('source_id')
        if isinstance(focused, dict) and (not view_job_id or focused.get('job_id') == view_job_id)
        else None
    )
    for source_id, source in sources.items():
        with st.expander(
            f"Source {source_labels[source_id]} - {'cited' if source_id in source_quotes else 'not cited'}",
            expanded=(source_id == focused_sid),
        ):
            safe_text(source.get('title'))
            safe_text(source.get('domain'))
            retrieved_at = source.get('retrieved_at') or source.get('fetched_at')
            if isinstance(retrieved_at, str):
                safe_text('Retrieved: ' + retrieved_at)
            url = public_http_url(source.get('url'))
            if url:
                # Literal text prevents auto-linking, especially in demo mode.
                st.text(url)
                if DEMO_MODE:
                    st.caption("Synthetic source URL - external navigation is disabled in demo mode.")
                else:
                    st.link_button("Open source (external)", url)
            else:
                st.caption("Source link unavailable or rejected by the URL safety check.")
            quotes = source_quotes.get(source_id, [])
            for passage_id, quote in quotes:
                with st.container(border=True):
                    safe_text(f"Cited evidence [{marker_by_passage[passage_id]}]")
                    safe_text(quote)
            # Selected passages are inspectable even when not cited. No raw HTML.
            related = [p for p in passages.values() if p.get('source_id') == source_id][:12]
            for passage in related:
                snippet = passage.get('text')
                if isinstance(snippet, str) and snippet.strip():
                    safe_text(f"Passage [{marker_by_passage[passage['id']]}]")
                    safe_text(snippet[:1000] + (' ... [preview truncated]' if len(snippet) > 1000 else ''))
            if not quotes and not related:
                st.caption("No evidence passages available for this source.")
    render_diagnostics(result.get('diagnostics'), result.get('research_plan'), valid_claims=valid_claims)


def clear_research():
    job = current_job()
    if active(job):
        return
    terminal_jobs = list(st.session_state.get('research_history', []))
    if job:
        terminal_jobs.append(job)
    ids = {item['id'] for item in terminal_jobs if item['snapshot'].get('status') in TERMINAL}
    failed = False
    for job_id in ids:
        if not discard_job(job_id):
            failed = True
    if st.session_state.pop('research_eviction_warning', False):
        failed = True  # Earlier history eviction may have failed on the server.
    for key in ('research_history', 'research_job', 'research_history_selection', 'research_query',
                'research_mode', 'focused_citation'):
        st.session_state.pop(key, None)
    st.session_state['research_followup_enabled'] = False
    st.session_state['research_clear_notice'] = 'failed' if failed else 'cleared'


def render_sidebar():
    job = current_job()
    with st.sidebar:
        st.subheader("Session")
        st.button("Clear session", key='clear_research', on_click=clear_research, disabled=active(job))
        if active(job):
            st.caption("Cancel the active research before clearing the session.")
        if st.session_state.get('research_eviction_warning'):
            st.warning(discard_warning())
        clear_notice = st.session_state.get('research_clear_notice')
        if clear_notice == 'failed':
            st.warning("Session history cleared. " + discard_warning())
        elif clear_notice == 'cleared':
            st.success("Session history cleared; known terminal server jobs discarded or already unavailable.")
            st.caption("This does not erase provider-side data.")
        history = st.session_state.setdefault('research_history', [])
        by_id = {item['id']: item for item in history}
        options = [''] + list(reversed(list(by_id)))
        if st.session_state.get('research_history_selection') not in options:
            st.session_state['research_history_selection'] = ''
        selected = st.selectbox(
            "Review history", options, key='research_history_selection',
            format_func=lambda value: ("Current run" if not value else
                                      f"{by_id[value]['mode'].capitalize()} - {by_id[value]['query'][:60]}"),
        )
        st.caption(f"{len(history)} of {MAX_HISTORY} recent runs in memory (server TTL: {JOB_TTL_MINUTES} minutes).")
        st.divider()
        st.session_state.setdefault('research_followup_enabled', False)
        if not DEMO_MODE:
            st.caption("Privacy notice: Questions run independently by default. Enabling follow-up sends a bounded summary of your prior answer to external providers.")
        else:
            st.caption("Follow-up context is off by default and stays in local session memory only.")
        st.checkbox(
            "Include previous run as follow-up context",
            key='research_followup_enabled',
            disabled=active(job),
        )
        if st.session_state.get('research_followup_enabled'):
            st.caption("Follow-up context resets on Clear session. In live mode, the previous-answer summary is transmitted to providers; clearing locally does not erase provider-side data.")
    return by_id, selected


def _apply_demo_example(ex_query, ex_mode):
    st.session_state['research_query'] = ex_query
    st.session_state['research_mode'] = ex_mode


@st.fragment(run_every=2)
def research_ui():
    # Fragment polling makes status/cancel controls reactive without long waits
    # in the Streamlit script. Idle fragments do not issue network requests.
    job = current_job()
    was_active = active(job)
    if was_active:
        poll_job(job)
        if not active(job):
            st.rerun()

    history = st.session_state.setdefault('research_history', [])
    by_id = {item['id']: item for item in history}
    selected = st.session_state.get('research_history_selection', '')
    if selected not in by_id:
        selected = ''

    # Main workspace uses full width (no empty gutter alongside results).
    with st.container(border=True):
        with st.form("research_form"):
            query = st.text_input("Your question", key='research_query', max_chars=2000,
                                  placeholder="Ask a research question...", disabled=active(job))
            mode = st.radio("Research mode", ['Quick', 'Deep'], horizontal=True,
                            key='research_mode',
                            help="Quick: single-pass search (up to 6 sources). Deep: subquestion coverage, follow-up retrieval (up to 14 sources), and conflict checks.",
                            disabled=active(job))
            submitted = st.form_submit_button("Start research", type="primary", disabled=active(job))
        st.caption("Quick: fast single-pass retrieval (up to 6 sources). Deep: subquestion decomposition, follow-up search, and cross-source checks (up to 14 sources).")
        if DEMO_MODE and not active(job):
            ex_cols = st.columns(len(DEMO_EXAMPLES))
            for idx, (label, ex_query, ex_mode) in enumerate(DEMO_EXAMPLES):
                with ex_cols[idx]:
                    st.button(
                        label,
                        key=f"demo_ex_{idx}",
                        on_click=_apply_demo_example,
                        args=(ex_query, ex_mode),
                    )

    if submitted and not active(job):
        st.session_state.pop('research_clear_notice', None)
        if not isinstance(query, str) or not query.strip() or len(query.strip()) > 2000:
            st.session_state.pop('research_job', None)
            st.session_state['research_history_selection'] = ''
            st.warning("Enter a question of up to 2,000 characters.")
        else:
            start_job(query.strip(), mode.lower())
        job = current_job()

    if job:
        render_activity(job)

    selected_job = by_id.get(selected) if selected else job
    if selected:
        st.divider()
        st.subheader("Past research - history review")
        safe_text(selected_job['query'])
    if selected_job:
        snapshot = selected_job['snapshot']
        if snapshot.get('status') == 'completed':
            render_result(snapshot.get('result'), view_job_id=selected_job.get('id'))
        elif selected and snapshot.get('status') in TERMINAL:
            st.caption("This past run did not produce a completed answer.")


if RESEARCH_UI:
    st.title("RAG Research")
    st.caption("Evidence-first local research workspace")
    if DEMO_MODE:
        st.info("Demo mode - synthetic sources and responses. No live search or model calls.")
    else:
        st.warning("Live mode - search/model calls may incur charges. Queries and selected source content may be sent to providers. Local use only.")
    research_ui()
    render_sidebar()
else:
    legacy_ui()
