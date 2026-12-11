"""Run the real Flask route with synthetic, offline-only provider substitutes."""
import os
import ipaddress
import sys
import types
from pathlib import Path
from unittest.mock import patch

BACKEND = Path(__file__).resolve().parents[1] / 'Main' / 'flask app'
sys.path.insert(0, str(BACKEND))
sys.path.insert(0, str(Path(__file__).resolve().parent))

# Block telemetry, model initialization, and dotenv loading before importing the real code.
os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['TRANSFORMERS_OFFLINE'] = '1'
os.environ['HF_HUB_DISABLE_TELEMETRY'] = '1'
os.environ['DISABLE_TELEMETRY'] = '1'
os.environ['DO_NOT_TRACK'] = '1'
os.environ['HF_HUB_DISABLE_IMPLICIT_TOKEN'] = '1'
os.environ['STREAMLIT_BROWSER_GATHER_USAGE_STATS'] = 'false'

# Defense in depth for synthetic mode: disallow Python-level non-loopback DNS
# and socket calls. This is not an OS firewall or browser isolation guarantee.
def _local_only(host):
    if host in (None, 'localhost'): return True
    try: return ipaddress.ip_address(host).is_loopback
    except (TypeError, ValueError): return False

def _offline_demo_audit(event, args):
    if event in ('socket.connect', 'socket.sendto') and isinstance(args[1], tuple) and not _local_only(args[1][0]):
        raise PermissionError('Synthetic demo: external socket blocked')
    if event in ('socket.getaddrinfo', 'socket.gethostbyname', 'socket.gethostbyname_ex') and not _local_only(args[0]):
        raise PermissionError('Synthetic demo: external DNS blocked')

sys.addaudithook(_offline_demo_audit)


sentence = types.ModuleType('sentence_transformers')
sentence.SentenceTransformer = lambda *_args, **_kwargs: None
sentence.util = types.SimpleNamespace()
sys.modules['sentence_transformers'] = sentence
os.environ.pop('SERPER_API_KEY', None)
os.environ.pop('GOOGLE_API_KEY', None)
with patch('dotenv.load_dotenv'), patch('google.generativeai.configure'), patch('model_policy.load_verified_model', return_value=None):
    import utils
    import app

SOURCES = {
    'demo:1': {'title': 'Synthetic guide: retrieval', 'content': 'Retrieval finds relevant passages from a collection.'},
    'demo:2': {'title': 'Synthetic guide: generation', 'content': 'Generation uses the retrieved passages to form an answer.'},
}


def demo_search(_query):
    return [{'link': key} for key in SOURCES]


def demo_fetch(url):
    article = SOURCES.get(url)
    return (article, article['content'].split()) if article else (None, [])


def demo_generate(_content, _query):
    return ('Retrieval-augmented generation (RAG) first finds relevant information, '
            'then uses it as context to produce an answer. This example uses synthetic data.')


utils.search_articles = demo_search
utils.fetch_article_content = demo_fetch
utils.dense_retrieval = lambda _query, tokens: list(range(len(tokens)))
utils.generate_answer = demo_generate
# Fail closed if a future change tries to use an external HTTP client in demo mode.
utils.safe_http.fetch = lambda *_args, **_kwargs: (_ for _ in ()).throw(RuntimeError('Offline demo'))
utils.safe_http.fetch_page = utils.safe_http.fetch
utils.genai.GenerativeModel = utils.safe_http.fetch
utils.requests.Session = lambda *_args, **_kwargs: (_ for _ in ()).throw(RuntimeError('Offline demo'))

from research_data import make_demo_engine
app.app.config['RESEARCH_ENGINE_FACTORY'] = make_demo_engine

if __name__ == '__main__':
    app.app.run(host='127.0.0.1', port=5014, debug=False, request_handler=app.SafeRequestHandler)
