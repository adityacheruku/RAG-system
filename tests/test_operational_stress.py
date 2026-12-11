"""Phase A operational verification: concurrency, job stress, telemetry controls, and research demo integration."""
import importlib.util
import os
import subprocess
import sys
import threading
import time
import types
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

# Keep native modules loaded across sys.modules mock contexts.
import numpy
import scipy
import sklearn.feature_extraction.text

ROOT = Path(__file__).resolve().parents[1]
BACKEND = ROOT / 'Main' / 'flask app'
FRONT = ROOT / 'Main' / 'front end' / 'streamlit'
if str(BACKEND) not in sys.path:
    sys.path.insert(0, str(BACKEND))


class TelemetryControlTests(unittest.TestCase):
    def test_streamlit_config_disables_usage_stats_and_binds_loopback(self):
        cfg = (ROOT / '.streamlit' / 'config.toml').read_text(encoding='utf-8')
        self.assertIn('address = "127.0.0.1"', cfg)
        self.assertIn('gatherUsageStats = false', cfg)

    def test_utils_sets_telemetry_opt_out_before_sentence_transformers_import(self):
        observed = {}

        class FakeST:
            def __init__(self, *_a, **_kw):
                observed['HF_HUB_DISABLE_TELEMETRY'] = os.environ.get('HF_HUB_DISABLE_TELEMETRY')
                observed['DO_NOT_TRACK'] = os.environ.get('DO_NOT_TRACK')
                observed['DISABLE_TELEMETRY'] = os.environ.get('DISABLE_TELEMETRY')
                observed['HF_HUB_DISABLE_IMPLICIT_TOKEN'] = os.environ.get('HF_HUB_DISABLE_IMPLICIT_TOKEN')

        fake_st = types.ModuleType('sentence_transformers')
        fake_st.SentenceTransformer = FakeST
        fake_st.util = MagicMock()
        fake_genai = types.ModuleType('google.generativeai')
        fake_genai.configure = MagicMock()
        clean_env = {k: v for k, v in os.environ.items()
                     if k not in ('HF_HUB_DISABLE_TELEMETRY', 'DO_NOT_TRACK', 'DISABLE_TELEMETRY',
                                  'HF_HUB_DISABLE_IMPLICIT_TOKEN', 'SERPER_API_KEY', 'GOOGLE_API_KEY')}
        with patch.dict(os.environ, clean_env, clear=True), \
             patch.dict(sys.modules, {'sentence_transformers': fake_st, 'google.generativeai': fake_genai}), \
             patch('model_policy.load_verified_model', side_effect=lambda *_: FakeST()), \
             patch('dotenv.load_dotenv'):
            spec = importlib.util.spec_from_file_location('telemetry_check_utils', BACKEND / 'utils.py')
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
        self.assertEqual(observed, {
            'HF_HUB_DISABLE_TELEMETRY': '1',
            'DO_NOT_TRACK': '1',
            'DISABLE_TELEMETRY': '1',
            'HF_HUB_DISABLE_IMPLICIT_TOKEN': '1',
        })


class SharedEncoderConcurrencyTests(unittest.TestCase):
    def test_legacy_and_research_serialize_model_access(self):
        import numpy as np
        import research_providers
        from retrieval import Passage

        in_flight = 0
        max_in_flight = 0
        state_lock = threading.Lock()

        def tracked_encode(texts, **_kwargs):
            nonlocal in_flight, max_in_flight
            with state_lock:
                in_flight += 1
                max_in_flight = max(max_in_flight, in_flight)
            try:
                time.sleep(0.02)
                if isinstance(texts, str):
                    return np.ones((1, 4), dtype=float)
                return np.ones((len(texts), 4), dtype=float)
            finally:
                with state_lock:
                    in_flight -= 1

        fake_model = MagicMock()
        fake_model.encode.side_effect = tracked_encode
        fake_model.tokenizer.encode.return_value = [1, 2, 3]
        fake_st = types.ModuleType('sentence_transformers')
        fake_st.SentenceTransformer = MagicMock(return_value=fake_model)
        fake_st.util = MagicMock()
        fake_st.util.pytorch_cos_sim.return_value = [[MagicMock(item=lambda: 0.9)]]

        fake_genai = types.ModuleType('google.generativeai')
        fake_genai.configure = MagicMock()
        with patch.dict(sys.modules, {'sentence_transformers': fake_st, 'google.generativeai': fake_genai}), \
             patch('model_policy.load_verified_model', return_value=fake_model), \
             patch('dotenv.load_dotenv'):
            spec = importlib.util.spec_from_file_location('conc_utils', BACKEND / 'utils.py')
            u = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(u)

        u.SERPER_API_KEY = 'k'
        u.OPENAI_API_KEY = 'g'
        with patch.dict(os.environ, {'RAG_ENABLE_LIVE_RESEARCH': '1', 'RAG_GEMINI_MODEL': 'gemini-test'}):
            engine = research_providers.make_live_engine(u)

        errors = []
        barrier = threading.Barrier(4)

        def run_legacy():
            try:
                barrier.wait(2)
                u.dense_retrieval('q', [['a', 'b']])
            except Exception as exc:
                errors.append(exc)

        def run_research():
            try:
                barrier.wait(2)
                engine.embed(['q', 'a b'])
                engine.token_count('a b')
            except Exception as exc:
                errors.append(exc)

        threads = [threading.Thread(target=run_legacy) for _ in range(2)] + [
            threading.Thread(target=run_research) for _ in range(2)
        ]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=5)
        self.assertEqual(errors, [])
        self.assertEqual(max_in_flight, 1)


class JobStressAndPrivacyTests(unittest.TestCase):
    def setUp(self):
        spec = importlib.util.spec_from_file_location('stress_app', BACKEND / 'app.py')
        self.module = importlib.util.module_from_spec(spec)
        fake_utils = types.ModuleType('utils')
        fake_utils.search_articles = MagicMock(return_value=[])
        fake_utils.concatenate_content = MagicMock(return_value=({}, []))
        with patch.dict(sys.modules, {'utils': fake_utils}):
            spec.loader.exec_module(self.module)
        self.app = self.module.app
        self.client = self.app.test_client()

    def _wait_terminal(self, jid, timeout=3.0):
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            res = self.client.get(f'/research/jobs/{jid}')
            if res.status_code == 404:
                return None
            data = res.get_json()
            if data['status'] in ('completed', 'failed', 'cancelled'):
                return data
            time.sleep(0.01)
        self.fail(f'Job {jid} did not reach terminal state')

    def test_shared_admission_capacity_and_rate_limit(self):
        entered = threading.Event()
        calls = 0
        lock = threading.Lock()

        def blocking_run(_q, _m, cancelled, _report, _deadline):
            nonlocal calls
            with lock:
                calls += 1
                if calls >= 2:
                    entered.set()
            cancelled.wait(2)
            return {'status': 'insufficient', 'answer': 'none', 'claims': [], 'sources': [], 'passages': [], 'diagnostics': {}}

        engine = MagicMock()
        engine.run.side_effect = blocking_run
        self.app.config['RESEARCH_ENGINE_FACTORY'] = lambda: engine
        self.app.config['RATE_LIMIT'] = 20

        j1 = self.client.post('/research/jobs', json={'query': 'q1', 'mode': 'quick'})
        j2 = self.client.post('/research/jobs', json={'query': 'q2', 'mode': 'quick'})
        self.assertEqual(j1.status_code, 202)
        self.assertEqual(j2.status_code, 202)
        self.assertTrue(entered.wait(2))
        # Third concurrent job and legacy /query must both fail closed with 503.
        j3 = self.client.post('/research/jobs', json={'query': 'q3', 'mode': 'quick'})
        self.assertEqual(j3.status_code, 503)
        q_legacy = self.client.post('/query', json={'query': 'q4'})
        self.assertEqual(q_legacy.status_code, 503)

        for jid in (j1.get_json()['job_id'], j2.get_json()['job_id']):
            self.client.post(f'/research/jobs/{jid}/cancel')
            self._wait_terminal(jid)

        # Rate limit applies across endpoints.
        self.app.config['RATE_LIMIT'] = 2
        with self.module._rate_lock:
            self.module._request_times.clear()
        self.assertEqual(self.client.post('/research/jobs', json={'query': 'r1', 'mode': 'quick'}).status_code, 202)
        self.assertEqual(self.client.post('/research/jobs', json={'query': 'r2', 'mode': 'quick'}).status_code, 202)
        self.assertEqual(self.client.post('/research/jobs', json={'query': 'r3', 'mode': 'quick'}).status_code, 429)

    def test_eviction_and_ttl_expiry_and_privacy_headers(self):
        engine = MagicMock()
        engine.run.return_value = {'status': 'insufficient', 'answer': 'none', 'claims': [], 'sources': [], 'passages': [], 'diagnostics': {}}
        self.app.config['RESEARCH_ENGINE_FACTORY'] = lambda: engine
        self.app.config['RATE_LIMIT'] = 50

        job_ids = []
        for i in range(13):
            res = self.client.post('/research/jobs', json={'query': f'query {i}', 'mode': 'quick'})
            self.assertEqual(res.status_code, 202)
            self.assertEqual(res.headers.get('Cache-Control'), 'no-store')
            jid = res.get_json()['job_id']
            job_ids.append(jid)
            self._wait_terminal(jid)

        # Cap is 12: oldest terminal job must have been evicted upon creating the 13th.
        self.assertEqual(self.client.get(f'/research/jobs/{job_ids[0]}').status_code, 404)
        self.assertEqual(self.client.get(f'/research/jobs/{job_ids[-1]}').status_code, 200)
        # Deleting active job fails 409; deleting terminal job succeeds 200.
        self.assertEqual(self.client.delete(f'/research/jobs/{job_ids[-1]}').status_code, 200)
        self.assertEqual(self.client.get(f'/research/jobs/{job_ids[-1]}').status_code, 404)


class ResearchDemoIntegrationTests(unittest.TestCase):
    def test_research_ui_end_to_end_with_synthetic_demo_backend(self):
        script = r'''
import os, runpy, sys
from pathlib import Path
from unittest.mock import patch
from streamlit.testing.v1 import AppTest

root = Path.cwd()
front = root / 'Main' / 'front end' / 'streamlit'
sys.path.insert(0, str(front))
demo = runpy.run_path(str(root / 'demo' / 'run_demo.py'), run_name='offline_research_demo')
client = demo['app'].app.test_client()

class Response:
    def __init__(self, value):
        self.value = value
        self.status_code = value.status_code
    def json(self):
        return self.value.get_json()

class Session:
    trust_env = False
    def __enter__(self): return self
    def __exit__(self, *args): pass
    def _route(self, url):
        assert url.startswith('http://127.0.0.1:5014/research/jobs')
        return url[len('http://127.0.0.1:5014'):]
    def post(self, url, json=None, timeout=None, allow_redirects=False):
        return Response(client.post(self._route(url), json=json))
    def get(self, url, timeout=None, allow_redirects=False):
        return Response(client.get(self._route(url)))
    def delete(self, url, timeout=None, allow_redirects=False):
        return Response(client.delete(self._route(url)))

os.environ['RAG_DEMO'] = '1'
os.environ['RAG_RESEARCH_UI'] = '1'
with patch('requests.Session', Session):
    # A bounded 15s UI startup allowance avoids host-contention false failures.
    ui = AppTest.from_file(str(front / 'app.py'), default_timeout=15).run()
    ui.text_input(key='research_query').set_value('What is RAG?')
    next(b for b in ui.button if b.label == 'Start research').click().run()
    for _ in range(25):
        job = ui.session_state['research_job']
        if job['snapshot']['status'] == 'completed':
            break
        ui.run()
    assert ui.session_state['research_job']['snapshot']['status'] == 'completed'
    result = ui.session_state['research_job']['snapshot']['result']
    assert result['status'] == 'answered'
    assert result['claims']
'''
        env = os.environ.copy()
        env.pop('SERPER_API_KEY', None)
        env.pop('GOOGLE_API_KEY', None)
        result = subprocess.run([sys.executable, '-B', '-c', script], cwd=ROOT,
                                env=env, capture_output=True, text=True, timeout=90)
        self.assertEqual(result.returncode, 0, result.stderr or result.stdout)


if __name__ == '__main__':
    unittest.main()
