"""U08 regression tests: grounded synthesis, interactive citation navigation, claim states, and privacy UX."""
import os
import sys
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
FRONT = ROOT / 'Main' / 'front end' / 'streamlit'


def _resp(code, body=None):
    r = MagicMock(status_code=code)
    r.json.return_value = body
    return r


class UxPolishTests(unittest.TestCase):
    def setUp(self):
        sys.path.insert(0, str(FRONT))
        self.addCleanup(sys.path.remove, str(FRONT))
        self.session = MagicMock()
        self.session.__enter__.return_value = self.session
        self.session.delete.return_value = _resp(204)
        self.http = patch('requests.Session', return_value=self.session)
        self.http.start()
        self.addCleanup(self.http.stop)

    def _shown(self, app):
        return '\n'.join(
            str(el.value)
            for kind in ('subheader', 'markdown', 'text', 'caption', 'error', 'warning', 'info', 'success')
            for el in app.get(kind)
        )

    def _run_completed(self, payload, demo='0', query='Compare output'):
        with patch.dict(os.environ, {'RAG_RESEARCH_UI': '1', 'RAG_DEMO': demo}):
            app = AppTest.from_file(str(FRONT / 'app.py')).run()
            self.session.post.return_value = _resp(202, {'job_id': 'j1', 'status': 'queued'})
            app.text_input(key='research_query').set_value(query)
            next(b for b in app.button if b.label == 'Start research').click().run()
            self.session.get.return_value = _resp(200, {
                'job_id': 'j1', 'status': 'completed', 'stage': 'completed',
                'progress': [{'stage': 'verifying', 'claims': len(payload.get('claims', []))} ],
                'result': payload,
            })
            app.run()
            self.assertFalse(app.exception)
            self.assertTrue(all(not el.proto.allow_html for el in app.markdown))
            return app

    def test_grounded_takeaway_never_leaks_withheld_or_raw_answer(self):
        payload = {
            'status': 'partial',
            'answer': 'UNVERIFIED_RAW_ANSWER_SENTINEL',
            'claims': [
                {
                    'text': 'Verified claim alpha.',
                    'citations': [{'source_id': 's1', 'passage_id': 'p1', 'quote': 'Verified claim alpha in source'}],
                    'verification': {'label': 'supported', 'checks': {'term_coverage': 0.95}},
                },
                {
                    'text': 'WITHHELD_FABRICATED_CLAIM_SENTINEL',
                    'citations': [{'source_id': 's1', 'passage_id': 'p1', 'quote': 'Not present in passage text'}],
                    'verification': {'label': 'supported'},
                },
                {
                    'text': 'EXPLICIT_UNSUPPORTED_SENTINEL',
                    'citations': [{'source_id': 's1', 'passage_id': 'p1', 'quote': 'Verified claim alpha in source'}],
                    'verification': {'label': 'unsupported'},
                },
            ],
            'sources': [{'id': 's1', 'title': 'Source Alpha', 'domain': 'alpha.example', 'url': 'https://alpha.example/a'}],
            'passages': [{'id': 'p1', 'source_id': 's1', 'text': 'Verified claim alpha in source one.'}],
            'verification_summary': {'supported': 1, 'partially_supported': 0, 'conflicting': 0, 'unsupported_withheld': 1},
            'diagnostics': {'search_calls': 1, 'fetched': 1},
        }
        app = self._run_completed(payload)
        shown = self._shown(app)
        self.assertIn('Key takeaway', shown)
        self.assertIn('Verified claim alpha', shown)
        self.assertNotIn('UNVERIFIED_RAW_ANSWER_SENTINEL', shown)
        self.assertNotIn('WITHHELD_FABRICATED_CLAIM_SENTINEL', shown)
        self.assertNotIn('EXPLICIT_UNSUPPORTED_SENTINEL', shown)
        self.assertNotIn('Term grounding:', shown)

    def test_conflicting_evidence_and_interactive_citation_navigation(self):
        payload = {
            'status': 'conflicting',
            'claims': [
                {
                    'text': 'Lab bulletin reports peak output at 420 kPa.',
                    'citations': [{'source_id': 's1', 'passage_id': 'p1', 'quote': 'peak output at 420 kPa'}],
                    'verification': {'label': 'conflicting', 'checks': {'term_coverage': 1.0}},
                },
                {
                    'text': 'Field audit measures peak output at 380 kPa.',
                    'citations': [{'source_id': 's2', 'passage_id': 'p2', 'quote': 'peak output at 380 kPa'}],
                    'verification': {'label': 'conflicting', 'checks': {'term_coverage': 1.0}},
                },
            ],
            'sources': [
                {'id': 's1', 'title': 'Lab Bulletin Alpha', 'domain': 'lab.example', 'url': 'https://lab.example/a'},
                {'id': 's2', 'title': 'Field Audit Beta', 'domain': 'field.example', 'url': 'https://field.example/b'},
            ],
            'passages': [
                {'id': 'p1', 'source_id': 's1', 'text': 'Lab bulletin Alpha reports Alder peak output at 420 kPa under standard load.'},
                {'id': 'p2', 'source_id': 's2', 'text': 'Field audit Beta measures Alder peak output at 380 kPa under standard load.'},
            ],
            'verification_summary': {
                'supported': 0, 'partially_supported': 0, 'conflicting': 2, 'unsupported_withheld': 0,
                'conflicts': [{'kind': 'measurement_mismatch', 'unit': 'kpa', 'values': [['420'], ['380']]}],
            },
            'diagnostics': {'search_calls': 2, 'fetched': 2},
        }
        with patch.dict(os.environ, {'RAG_RESEARCH_UI': '1', 'RAG_DEMO': '1'}):
            app = AppTest.from_file(str(FRONT / 'app.py')).run()
            self.session.post.return_value = _resp(202, {'job_id': 'j1', 'status': 'queued'})
            app.text_input(key='research_query').set_value('conflict peak output')
            next(b for b in app.button if b.label == 'Start research').click().run()
            self.session.get.return_value = _resp(200, {
                'job_id': 'j1', 'status': 'completed', 'stage': 'completed',
                'progress': [{'stage': 'verifying', 'claims': 2}],
                'result': payload,
            })
            app.run()
            shown = self._shown(app)
            self.assertIn('420 kpa vs 380 kpa', shown)
            self.assertIn('Status: [Conflicting]', shown)
            self.assertNotIn('independent sources disagree', shown)
            self.assertIn('Source independence has not been established', shown)
            # Click interactive citation button for S2.P1
            next(b for b in app.button if b.label == 'Inspect [S2.P1]').click().run()
            self.assertFalse(app.exception)
            focused_shown = self._shown(app)
            self.assertIn('Focused evidence [S2.P1]', focused_shown)
            self.assertIn('Field Audit Beta', focused_shown)
            self.assertFalse(app.get('link_button'))  # Demo mode still blocks external links

            # A selection from another job must never appear in this job's inspector.
            app.session_state['focused_citation'] = {
                'job_id': 'another_job', 'source_id': 's2', 'passage_id': 'p2', 'quote': 'STALE_QUOTE_SENTINEL',
            }
            app.run()
            self.assertNotIn('Focused evidence [S2.P1]', self._shown(app))
            self.assertNotIn('STALE_QUOTE_SENTINEL', self._shown(app))
            next(b for b in app.button if b.label == 'Inspect [S2.P1]').click().run()

            # Close focused evidence
            next(b for b in app.button if b.label == 'Close').click().run()
            self.assertNotIn('focused_citation', app.session_state)

    def test_live_mode_privacy_disclosure_visible_before_enabling_followup(self):
        with patch.dict(os.environ, {'RAG_RESEARCH_UI': '1', 'RAG_DEMO': '0'}):
            app = AppTest.from_file(str(FRONT / 'app.py')).run()
            self.assertFalse(app.checkbox(key='research_followup_enabled').value)
            shown = self._shown(app)
            self.assertIn('Enabling follow-up sends a bounded summary', shown)
            self.assertIn('10 minutes', shown)

    def test_demo_example_button_populates_query_and_mode_without_exception(self):
        with patch.dict(os.environ, {'RAG_RESEARCH_UI': '1', 'RAG_DEMO': '1'}):
            app = AppTest.from_file(str(FRONT / 'app.py')).run()
            next(b for b in app.button if b.label == 'Deep: Conflict check').click().run()
            self.assertFalse(app.exception)
            self.assertEqual(app.text_input(key='research_query').value, 'conflict peak output')
            self.assertEqual(app.radio(key='research_mode').value, 'Deep')

    def test_long_followup_discloses_omission_and_preserves_full_question(self):
        with patch.dict(os.environ, {'RAG_RESEARCH_UI': '1', 'RAG_DEMO': '1'}):
            app = AppTest.from_file(str(FRONT / 'app.py')).run()
            app.session_state['research_history'] = [{
                'id': 'prior', 'query': 'Prior question', 'mode': 'quick',
                'snapshot': {'status': 'completed', 'result': {
                    'status': 'answered', 'claims': [{'text': 'Prior answer'}],
                }},
            }]
            app.checkbox(key='research_followup_enabled').set_value(True).run()
            query = 'x' * 2000
            self.session.post.return_value = _resp(202, {'job_id': 'long', 'status': 'queued'})
            app.text_input(key='research_query').set_value(query)
            next(b for b in app.button if b.label == 'Start research').click().run()
            self.assertFalse(app.exception)
            self.assertEqual(self.session.post.call_args.kwargs['json']['query'], query)
            self.assertIn('Follow-up context omitted because the combined input exceeds 2,000 characters', self._shown(app))
            self.assertFalse(app.session_state['research_job']['used_followup'])


if __name__ == '__main__':
    unittest.main()
