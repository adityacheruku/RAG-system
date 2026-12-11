"""Streamlit interaction tests with a mocked local HTTP client."""
import os
import sys
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import requests
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
FRONT = ROOT / 'Main' / 'front end' / 'streamlit'


class FrontendTests(unittest.TestCase):
    def setUp(self):
        sys.path.insert(0, str(FRONT))
        self.env = patch.dict(os.environ, {'RAG_DEMO': '0'})
        self.env.start()
        self.session = MagicMock()
        self.session.__enter__.return_value = self.session
        self.response = MagicMock(status_code=200)
        self.response.json.return_value = {'answer': 'Synthetic answer'}
        self.session.post.return_value = self.response
        self.http = patch('requests.Session', return_value=self.session)
        self.http.start()
        self.app = AppTest.from_file(str(FRONT / 'app.py')).run()

    def tearDown(self):
        self.http.stop(); self.env.stop(); sys.path.remove(str(FRONT))

    def submit(self, query):
        self.app.text_input[0].set_value(query)
        self.app.button[0].click().run()

    def test_empty_submission_is_explained_without_request(self):
        self.submit('   ')
        self.session.post.assert_not_called()
        self.assertTrue(self.app.warning)

    def test_one_submission_calls_backend_once_and_rerun_does_not_resubmit(self):
        self.submit('What is RAG?')
        self.assertEqual(self.session.post.call_count, 1)
        self.app.run()
        self.assertEqual(self.session.post.call_count, 1)
        self.assertEqual(len(self.app.session_state['history']), 1)

    def test_failed_submission_does_not_show_stale_result(self):
        self.submit('first')
        self.response.status_code = 503
        self.submit('second')
        self.assertTrue(self.app.error)
        self.assertNotIn('latest_answer', self.app.session_state)

    def test_timeout_and_malformed_response_show_safe_error(self):
        self.session.post.side_effect = requests.Timeout('private exception sentinel')
        self.submit('hello')
        self.assertTrue(self.app.error)
        self.assertNotIn('private exception sentinel', self.app.error[0].value)
        self.session.post.side_effect = None
        self.response.json.return_value = []
        self.submit('again')
        self.assertTrue(self.app.error)

    def test_unavailable_service_and_empty_results_are_explained(self):
        self.session.post.side_effect = requests.ConnectionError('internal details')
        self.submit('hello')
        self.assertIn('unavailable', self.app.error[0].value.lower())
        self.assertNotIn('internal details', self.app.error[0].value)
        self.session.post.side_effect = None
        self.response.status_code = 404
        self.submit('try again')
        self.assertIn('no usable', self.app.error[0].value.lower())

    def test_demo_mode_is_explicit_and_uses_separate_port(self):
        with patch.dict(os.environ, {'RAG_DEMO': '1'}):
            app = AppTest.from_file(str(FRONT / 'app.py')).run()
            self.assertTrue(any('demo' in x.value.lower() for x in app.info))
            app.text_input[0].set_value('demo')
            app.button[0].click().run()
        self.assertIn(':5014/', self.session.post.call_args.args[0])


if __name__ == '__main__':
    unittest.main()
