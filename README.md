# RAG System 2.1 - validated local research prototype

**Experimental synthetic-only release.** Authentic model loading is disabled by the
deny-all model policy. Live research and the normal live backend are not
operational in this release. The demo uses fictional content and a synthetic
embedding substitute; it does not load model weights or call live providers.
Production use and publication still require separate approval.

RAG 2.1 adds an opt-in evidence-oriented research workspace alongside the
original search endpoint. It plans bounded research queries, retrieves
deduplicated sources and passages, combines lexical and dense rankings, and
returns claims with inspectable quotations and source references. The new
workflow is development-stage: the synthetic tests do not establish live
answer accuracy or performance improvements.

## Research demonstration

Use the verified dependency environment, or install the lock as described
below after package provenance is verified. Run only in a trusted local environment. Outbound network isolation has not been independently verified.
In two PowerShell terminals from the repository root:

```powershell
python -B demo/run_demo.py
```

```powershell
$env:RAG_DEMO = '1'
$env:RAG_RESEARCH_UI = '1'
python -B -m streamlit run 'Main/front end/streamlit/app.py' --server.address 127.0.0.1 --server.port 8501 --browser.gatherUsageStats false
```

Open http://127.0.0.1:8501 and ask "What is RAG?" in Quick mode, or
"Compare TF-IDF and dense retrieval" in Deep mode. Expand the source cards
to inspect cited passages. An unrelated question should abstain. The demo
uses fictional pages, a synthetic lexical embedding substitute and an
extractive generator, not live web search or a real LLM.

Research jobs use `POST /research/jobs` with `query` and `mode` (quick/deep),
`GET /research/jobs/<id>`, `POST /research/jobs/<id>/cancel`, and
`DELETE /research/jobs/<id>` for terminal results. Successful job results
include answer status, claims, stable source/passage IDs, quotes, provenance
and sanitized diagnostics. The verifier uses conservative ordered proposition, quantity and qualifier checks, not an NLI model. It can miss valid paraphrases and cannot establish source truth. Partial claims show only retained supported fragments. No user data is stored persistently by the local application. Opt-in follow-up summaries are included in live provider queries; clearing the session does not erase provider-side records.
Jobs are capped at 12 and terminal entries expire in roughly ten minutes;
clearing the session requests best-effort deletion of known terminal jobs.
The two-request semaphore and ten-per-minute limit are shared with
`/query`. Cancellation and time budgets are cooperative: a provider or
encoder already executing may finish afterward. Four global research fetch slots remain occupied until underlying fetch workers exit, including after cancellation; legacy fetches have separate bounds. No hard termination, authentication or multi-user deployment guarantees are provided.

The live backend and live research are not operational while the deny-all
model policy is active. Do not enable live provider settings.
Historical synthetic pilot results do not establish independent performance or model-answer quality. Authentic-model reproduction remains blocked pending verified outbound isolation.

### Architecture

```mermaid
flowchart TD
  UI[Streamlit research workspace] --> API[Local Flask job API]
  API --> Gate[Shared admission and job limits]
  Gate --> Plan[Quick or bounded Deep query plan]
  Plan --> Search[Search adapter]
  Search --> Fetch[Validated concurrent HTML fetch]
  Fetch --> Passages[Extraction and stable passage IDs]
  Passages --> Rank[BM25 plus bounded batched MiniLM and RRF]
  Rank --> Context[Bounded evidence selection]
  Context --> Gen[Structured generation adapter]
  Gen --> Validate[Provenance and conservative proposition checks]
  Validate --> UI
```

This repository contains an early RAG prototype with a Flask backend and a
Streamlit client. This release supports the synthetic demonstration only;
it is not production-ready.

## Setup (Windows, Python 3.11)

The checked-in dependency lock targets Windows 64-bit and Python 3.11.8. Other
platforms and versions have not been verified. From the repository root in
PowerShell:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r 'Main/flask app/requirements-lock.txt'
```

Do not add provider credentials for the synthetic demo. The model-loading
policy rejects authentic model loads.

## Start

Use the two commands under **Research demonstration** above. The synthetic
backend listens on `127.0.0.1:5014`; the frontend listens on loopback.
Do not expose either development server publicly.

## Offline tests

```powershell
python -m unittest discover -s tests -v
```

Tests mock external search, page fetching, model generation and embedding model
construction. They do not validate live providers or the quality of retrieval
and generation.

## Offline demonstration

The demo uses the real Flask route and retrieval flow with synthetic search,
embedding rankings and generation. It makes no live provider calls and does
not load model weights. It binds a separate backend port and is visibly labeled
in the UI. Activate the virtual environment in each terminal. From the
repository root, start the demo backend:

```powershell
python demo/run_demo.py
```

In a second terminal, start the demo frontend:

```powershell
$env:RAG_DEMO = '1'
streamlit run 'Main/front end/streamlit/app.py' --server.address 127.0.0.1
```

Open the local Streamlit URL printed in that terminal and try “What is RAG?”.
The answer and sources are synthetic. Live research and authentic model loading are disabled.
The demo backend listens only on `127.0.0.1:5014`. Demo mode fails if that
backend is unavailable rather than falling back to the live backend.
