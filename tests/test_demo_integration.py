"""Exercise the real Streamlit and Flask route together without network access."""
import os
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class DemoIntegrationTests(unittest.TestCase):
    def test_frontend_to_flask_with_synthetic_providers(self):
        # A child interpreter isolates demo-only module replacements from other tests.
        script = r'''
import os, runpy, sys
from pathlib import Path
from unittest.mock import patch
from streamlit.testing.v1 import AppTest
root = Path.cwd()
front = root / 'Main' / 'front end' / 'streamlit'
sys.path.insert(0, str(front))
demo = runpy.run_path(str(root / 'demo' / 'run_demo.py'), run_name='offline_demo')
client = demo['app'].app.test_client()
calls = []
class Response:
    def __init__(self, value): self.value = value; self.status_code = value.status_code
    def json(self): return self.value.get_json()
class Session:
    trust_env = False
    def __enter__(self): return self
    def __exit__(self, *args): pass
    def post(self, url, json, timeout):
        assert url == 'http://127.0.0.1:5014/query'
        calls.append(json)
        return Response(client.post('/query', json=json))
os.environ['RAG_DEMO'] = '1'
with patch('requests.Session', Session):
    # A bounded 15s UI startup allowance avoids host-contention false failures.
    ui = AppTest.from_file(str(front / 'app.py'), default_timeout=15).run()
    ui.text_input[0].set_value('What is RAG?')
    ui.button[0].click().run()
    assert len(calls) == 1
    assert 'synthetic data' in ui.session_state['latest_answer']
    assert any('demo mode' in item.value.lower() for item in ui.info)
    ui.run()
    assert len(calls) == 1
'''
        env = os.environ.copy()
        env.pop('SERPER_API_KEY', None)
        env.pop('GOOGLE_API_KEY', None)
        result = subprocess.run([sys.executable, '-B', '-c', script], cwd=ROOT,
                                env=env, capture_output=True, text=True, timeout=90)
        self.assertEqual(result.returncode, 0, 'Synthetic integration failed')


if __name__ == '__main__':
    unittest.main()
