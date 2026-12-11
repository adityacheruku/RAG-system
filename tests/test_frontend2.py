"""Offline Streamlit research UI interaction and privacy regression tests."""
import os
import sys
import unittest
from pathlib import Path
from unittest.mock import MagicMock, call, patch

import requests
from streamlit.testing.v1 import AppTest


ROOT = Path(__file__).resolve().parents[1]
FRONT = ROOT / 'Main' / 'front end' / 'streamlit'
LIVE = 'http://127.0.0.1:5004/research/jobs'
DEMO = 'http://127.0.0.1:5014/research/jobs'
SOURCE = 'source_a' * 10
PASSAGE = 'passage_a' * 10
QUOTE = 'Retrieval finds relevant passages.'
SECRET = 'PRIVATE_PROVIDER_DETAILS_SENTINEL'


def response(status, body=None):
    result = MagicMock(status_code=status)
    result.json.return_value = body
    return result


def acknowledgement(job_id):
    return response(202, {'job_id': job_id, 'status': 'queued'})


def snapshot(job_id, status='running', **kwargs):
    return response(200, {'job_id': job_id, 'status': status, 'stage': status,
                          'progress': [{'stage': 'planning'}, {'stage': 'fetching'}], **kwargs})


def result(text='Cited answer', status='answered', quote=QUOTE):
    return {
        'status': status,
        'answer': 'Raw duplicate answer should not appear',
        'claims': [{'text': text, 'citations': [{'source_id': SOURCE, 'passage_id': PASSAGE, 'quote': quote}]}],
        'sources': [
            {'id': SOURCE, 'title': 'Guide', 'domain': 'guide.example', 'url': 'https://guide.example/rag',
             'retrieved_at': '2026-12-10T00:00:00Z'},
            {'id': 'private', 'title': 'Private network', 'url': 'http://127.0.0.1:5004/secret'},
            {'id': 'unsafe', 'title': 'Untrusted <img src="https://attacker.example/pixel">',
             'url': 'https://user:pass@example.com'},
        ],
        'passages': [{'id': PASSAGE, 'source_id': SOURCE, 'text': QUOTE}],
        'diagnostics': {'search_calls': 1, 'fetched': 1, 'stage_ms': {'planning': 12.5},
                        'raw_error': SECRET, 'raw_request': {'secret': SECRET}},
    }


class ResearchFrontendTests(unittest.TestCase):
    def setUp(self):
        sys.path.insert(0, str(FRONT))
        self.addCleanup(sys.path.remove, str(FRONT))
        env = patch.dict(os.environ, {'RAG_RESEARCH_UI': '1', 'RAG_DEMO': '0'})
        env.start()
        self.addCleanup(env.stop)
        self.session = MagicMock()
        self.session.__enter__.return_value = self.session
        self.session.delete.return_value = response(204)
        http = patch('requests.Session', return_value=self.session)
        http.start()
        self.addCleanup(http.stop)
        self.reset_app()

    def reset_app(self):
        self.app = AppTest.from_file(str(FRONT / 'app.py')).run()
        self.assertFalse(self.app.exception)

    def button(self, label):
        return next(button for button in self.app.button if button.label == label)

    def values(self, elements):
        return '\n'.join(str(item.value) for item in elements)

    def shown(self):
        return '\n'.join(self.values(self.app.get(kind)) for kind in
                         ('markdown', 'text', 'caption', 'error', 'warning', 'info', 'success'))

    def submit(self, query, job_id='job_one', mode='Quick'):
        self.session.post.return_value = acknowledgement(job_id)
        self.app.text_input(key='research_query').set_value(query)
        self.app.radio(key='research_mode').set_value(mode)
        self.button('Start research').click().run()
        self.assertFalse(self.app.exception)

    def complete(self, job_id='job_one', payload=None):
        self.session.get.return_value = snapshot(job_id, 'completed', result=payload or result())
        self.app.run()
        self.assertFalse(self.app.exception)

    def test_idle_and_blank_submission_never_call_service(self):
        self.assertIn('Live mode', self.values(self.app.warning))
        self.assertIn('10 minutes', self.shown())
        self.assertEqual(self.app.radio(key='research_mode').value, 'Quick')
        self.submit('   ')
        self.session.post.assert_not_called()
        self.session.get.assert_not_called()
        self.assertIn('Enter a question', self.values(self.app.warning))

    def test_submit_deep_once_progress_and_no_duplicate_on_rerun(self):
        self.submit(' question ', mode='Deep')
        self.session.post.assert_called_once_with(LIVE, timeout=(2, 4), allow_redirects=False,
                                                 json={'query': 'question', 'mode': 'deep'})
        self.assertFalse(self.session.trust_env)
        self.session.get.return_value = snapshot('job_one')
        self.app.run()
        self.assertFalse(self.app.exception)
        self.session.get.assert_called_once_with(LIVE + '/job_one', timeout=(2, 4), allow_redirects=False)
        self.assertIn('Fetching sources', self.shown())
        self.assertTrue(self.button('Start research').disabled)
        self.assertTrue(self.button('Clear session').disabled)
        self.session.post.assert_called_once()

    def test_cancel_request_waits_for_server_terminal_ack(self):
        self.submit('cancel me')
        self.session.get.return_value = snapshot('job_one')
        self.app.run()
        self.session.post.return_value = snapshot('job_one')
        self.button('Cancel research').click().run()
        self.assertFalse(self.app.exception)
        self.assertEqual(self.session.post.call_args, call(LIVE + '/job_one/cancel', timeout=(2, 4), allow_redirects=False))
        self.assertTrue(self.app.session_state['research_job']['cancel_requested'])
        self.assertEqual(self.app.session_state['research_job']['snapshot']['status'], 'running')
        self.session.get.return_value = snapshot('job_one', 'cancelled')
        self.app.run()
        self.assertIn('Research cancelled by the server', self.shown())
        self.assertNotIn('Cited answer', self.shown())
        self.assertFalse(self.button('Clear session').disabled)

    def test_completion_racing_with_cancel_preserves_result(self):
        self.submit('race')
        self.session.get.return_value = snapshot('job_one')
        self.app.run()
        self.session.post.return_value = snapshot('job_one', 'completed', result=result())
        self.button('Cancel research').click().run()
        self.app.run()
        self.assertFalse(self.app.exception)
        self.assertIn('Cited answer', self.shown())
        self.assertIn('completed before cancellation', self.shown())
        self.assertEqual(len(self.app.session_state['research_history']), 1)

    def test_citation_markers_and_sanitized_diagnostics(self):
        self.submit('cite it')
        self.complete()
        shown = self.shown()
        self.assertIn('Cited answer', shown)
        self.assertIn('S1\\.P1', shown)  # Markdown escapes punctuation; displayed marker is [S1.P1].
        self.assertIn('Retrieval finds relevant passages', shown)
        self.assertIn('Search calls: 1', shown)
        self.assertIn('Planning (ms): 12.5', shown)
        self.assertIn('do not prove that a claim is supported or correct', shown)
        self.assertNotIn(SECRET, shown)
        self.assertNotIn(SOURCE, shown)
        self.assertNotIn(PASSAGE, shown)
        self.assertNotIn('Raw duplicate answer', shown)
        self.assertNotIn('user:pass', shown)
        self.assertNotIn('127.0.0.1:5004/secret', shown)
        self.assertIn('\\<img ', shown)  # The title is rendered as escaped, inert text.
        self.assertTrue(all(not element.proto.allow_html for element in self.app.markdown))
        self.assertTrue(any(item.label == 'Source S1 - cited' for item in self.app.expander))
        self.assertEqual(len(self.app.get('link_button')), 1)

    def test_demo_port_and_zero_external_link_buttons(self):
        with patch.dict(os.environ, {'RAG_DEMO': '1'}):
            self.reset_app()
            self.submit('demo')
            self.complete()
            self.assertIn('Demo mode - synthetic sources', self.shown())
            self.assertIn('external navigation is disabled', self.shown())
            self.assertEqual(self.session.post.call_args.args[0], DEMO)
            self.assertEqual(self.session.get.call_args.args[0], DEMO + '/job_one')
            self.assertFalse(self.app.get('link_button'))

    def test_invalid_claim_quote_is_withheld_and_insufficient_status_is_explicit(self):
        self.submit('unsupported')
        self.complete(payload=result(text='Fabricated claim', quote='Not present in passage'))
        self.assertNotIn('Fabricated claim', self.shown())
        self.assertIn('withheld', self.shown())
        self.assertIn('No answer with a valid', self.shown())
        self.submit('insufficient', job_id='job_two')
        self.complete('job_two', result(text='Must not display', status='insufficient'))
        self.assertIn('Insufficient evidence', self.shown())
        self.assertNotIn('Must not display', self.shown())

    def test_partial_and_conflicting_results_are_labeled(self):
        self.submit('partial')
        self.complete(payload=result(status='partial'))
        self.assertIn('Partial result', self.shown())
        self.submit('conflict', 'job_two')
        self.complete('job_two', result(status='conflicting'))
        self.assertIn('Conflicting evidence', self.shown())

    def test_history_review_and_clear_discard_known_ids(self):
        self.submit('first query')
        self.complete(payload=result(text='First answer'))
        self.submit('second query', 'job_two', mode='Deep')
        self.complete('job_two', result(text='Second answer'))
        self.assertEqual(self.session.post.call_args.kwargs['json'], {'query': 'second query', 'mode': 'deep'})
        self.assertIn('Second answer', self.shown())
        self.assertNotIn('First answer', self.shown())
        self.app.selectbox(key='research_history_selection').set_value('job_one').run()
        self.assertFalse(self.app.exception)
        self.assertIn('First answer', self.shown())
        self.assertNotIn('Second answer', self.shown())
        self.button('Clear session').click().run()
        self.assertFalse(self.app.exception)
        self.assertEqual(self.session.delete.call_count, 2)
        self.assertCountEqual([c.args[0] for c in self.session.delete.call_args_list],
                              [LIVE + '/job_one', LIVE + '/job_two'])
        self.assertTrue(all(c.kwargs == {'timeout': (1, 1), 'allow_redirects': False}
                            for c in self.session.delete.call_args_list))
        self.assertNotIn('research_job', self.app.session_state)
        self.assertEqual(self.app.session_state['research_history'], [])
        self.assertEqual(self.app.text_input(key='research_query').value, '')
        self.assertIn('known terminal server jobs discarded', self.shown())
        self.assertNotIn('First answer', self.shown())
        self.assertNotIn('Second answer', self.shown())

    def test_clear_failure_is_safe_and_discloses_ttl(self):
        self.submit('clear')
        self.complete()
        self.session.delete.side_effect = requests.Timeout(SECRET)
        self.button('Clear session').click().run()
        self.assertFalse(self.app.exception)
        self.assertNotIn('research_job', self.app.session_state)
        self.assertIn('could not be discarded', self.shown())
        self.assertIn('10 minutes', self.shown())
        self.assertIn('does not erase provider-side data', self.shown())
        self.assertNotIn(SECRET, self.shown())

    def test_already_expired_job_discard_is_success(self):
        self.submit('expired')
        self.session.get.return_value = response(404, {'error': SECRET})
        self.app.run()
        self.assertFalse(self.app.exception)
        self.assertIn('no longer available', self.shown())
        self.session.delete.return_value = response(404)
        self.button('Clear session').click().run()
        self.assertIn('already unavailable', self.shown())
        self.assertNotIn(SECRET, self.shown())

    def test_failed_polls_pause_resume_without_leaking_error_or_resubmitting(self):
        self.submit('poll')
        self.session.get.side_effect = requests.Timeout(SECRET)
        for _ in range(3):
            self.app.run()
        self.assertFalse(self.app.exception)
        self.assertIn('Automatic status checks are paused', self.shown())
        self.assertNotIn(SECRET, self.shown())
        polls = self.session.get.call_count
        self.app.run()
        self.assertEqual(self.session.get.call_count, polls)
        self.session.get.side_effect = None
        self.session.get.return_value = snapshot('job_one')
        self.button('Resume status checks').click().run()
        self.assertGreater(self.session.get.call_count, polls)
        self.assertEqual(self.app.session_state['research_job']['failures'], 0)
        self.session.post.assert_called_once()

    def test_malformed_acknowledgement_never_creates_job(self):
        self.session.post.return_value = response(202, {'job_id': '../../query', 'status': []})
        self.app.text_input(key='research_query').set_value('malformed')
        self.button('Start research').click().run()
        self.assertFalse(self.app.exception)
        self.assertIn('invalid job acknowledgement', self.shown())
        self.assertNotIn('research_job', self.app.session_state)
        self.session.get.assert_not_called()


if __name__ == '__main__':
    unittest.main()
