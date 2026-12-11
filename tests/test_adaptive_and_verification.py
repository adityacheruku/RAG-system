"""Phase C (adaptive research) and Phase D (semantic evidence verification) tests."""
import sys
import threading
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BACKEND = ROOT / 'Main' / 'flask app'
BENCH = ROOT / 'benchmarks'
for p in (BACKEND, BENCH):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from evidence_verifier import verify_claims, detect_source_conflicts
from research_engine import ResearchEngine, Cancelled
from retrieval import Source, Passage, build_research_plan, assess_coverage, select_context
from safe_http import FetchedPage


class AdaptiveResearchTests(unittest.TestCase):
    def test_quick_vs_deep_research_plan_and_budgets(self):
        q = "What is the Alder calibration interval and who can authorize deferring it?"
        quick = build_research_plan(q, 'quick')
        deep = build_research_plan(q, 'deep')
        self.assertEqual(quick['budgets']['max_followups'], 0)
        self.assertEqual(quick['budgets']['max_search_calls'], 1)
        self.assertEqual(len(quick['subquestions']), 1)

        self.assertEqual(deep['budgets']['max_followups'], 1)
        self.assertEqual(deep['budgets']['max_search_calls'], 4)
        self.assertEqual(len(deep['subquestions']), 2)
        self.assertIn('Alder', deep['subquestions'][1])
        self.assertFalse(deep['subquestions'][1].startswith('What '))

    def test_near_duplicate_passages_are_suppressed_in_context_selection(self):
        p1 = Passage('p1', 's1', 'Routine Alder sensor calibration is scheduled every 14 days by certified depot technicians.')
        p2 = Passage('p2', 's2', 'Routine Alder sensor calibration is scheduled every 14 days by certified depot technicians today.')
        p3 = Passage('p3', 's3', 'Only lead reviewer Dr. K. Sato can sign off on a calibration deferral for Alder.')
        selected = select_context([p1, p2, p3], max_tokens=1600)
        self.assertEqual([p.id for p in selected], ['p1', 'p3'])

    def test_deep_targeted_followup_fills_unanswered_subquestion(self):
        page1 = b'<html><title>Schedule</title><p>Routine Alder sensor calibration is scheduled every 14 days.</p></html>'
        page2 = b'<html><title>Roster</title><p>Only lead reviewer Dr. K. Sato can sign off on a calibration deferral for Alder.</p></html>'
        urls_by_query = []

        def search(q, _deadline):
            urls_by_query.append(q)
            if 'authorize' in q.casefold() or 'sign' in q.casefold():
                return [{'link': 'https://alder.example/roster'}]
            return [{'link': 'https://alder.example/schedule'}]

        def fetch(url, _deadline):
            if url.endswith('/roster'):
                return FetchedPage(page2, url)
            return FetchedPage(page1, url)

        def generate(q, passages, _deadline, _corr):
            claims = []
            for p in passages:
                if '14 days' in p.text:
                    claims.append({
                        'text': 'Routine Alder sensor calibration is scheduled every 14 days.',
                        'citations': [{'passage_id': p.id, 'quote': 'calibration is scheduled every 14 days'}],
                    })
                if 'Dr. K. Sato' in p.text:
                    claims.append({
                        'text': 'Only lead reviewer Dr. K. Sato can sign off on a calibration deferral for Alder.',
                        'citations': [{'passage_id': p.id, 'quote': 'Only lead reviewer Dr. K. Sato can sign off'}],
                    })
            return {'status': 'answered', 'claims': claims}

        # Initial search only returns schedule; follow-up targets the unanswered authorization subquestion!
        def search_initial_then_followup(q, _deadline):
            urls_by_query.append(q)
            if len(urls_by_query) == 1:
                return [{'link': 'https://alder.example/schedule'}]
            return [{'link': 'https://alder.example/roster'}]

        events = []
        engine = ResearchEngine(search_initial_then_followup, fetch, None, generate, synthetic=True)
        res = engine.run(
            "What is the Alder calibration interval and who can authorize deferring it?",
            'deep',
            threading.Event(),
            lambda s, **kw: events.append(s),
            time.monotonic() + 10,
        )
        self.assertEqual(res['status'], 'answered')
        self.assertEqual(res['diagnostics']['followup_rounds'], 1)
        self.assertEqual(res['coverage']['coverage_ratio'], 1.0)
        self.assertIn('followup_search', events)
        self.assertIn('verifying', events)
        self.assertEqual(len(res['claims']), 2)

    def test_cancellation_aborts_before_followup(self):
        cancel = threading.Event()
        page1 = b'<html><title>Schedule</title><p>Routine Alder sensor calibration is scheduled every 14 days.</p></html>'

        def fetch(url, _deadline):
            cancel.set()
            return FetchedPage(page1, url)

        engine = ResearchEngine(
            lambda *_: [{'link': 'https://alder.example/schedule'}],
            fetch,
            None,
            lambda *_: {'status': 'insufficient', 'claims': []},
            synthetic=True,
        )
        with self.assertRaises(Cancelled):
            engine.run(
                "What is the Alder calibration interval and who can authorize deferring it?",
                'deep',
                cancel,
                lambda *_a, **_k: None,
                time.monotonic() + 10,
            )


class SemanticVerificationTests(unittest.TestCase):
    def setUp(self):
        self.p_period = Passage('p1', 's1', 'Routine Alder sensor calibration is scheduled every 14 days.')
        self.p_retired = Passage('p2', 's2', 'This retired guidance must not be used for active assemblies.')
        self.p_signoff = Passage('p3', 's3', 'Only lead reviewer Dr. K. Sato can sign off on a calibration deferral for Alder.')
        self.p_conf_a = Passage('pa', 'sa', 'Lab bulletin Alpha reports Alder peak output at 420 kPa under standard load.')
        self.p_conf_b = Passage('pb', 'sb', 'Field audit Beta measures Alder peak output at 380 kPa under the same load.')

    def test_distinguishes_supported_partial_and_unsupported_claims(self):
        # 1. Supported claim
        res_ok = verify_claims(
            'What is the Alder calibration interval?',
            'answered',
            [{'text': 'Routine Alder sensor calibration is scheduled every 14 days.',
              'citations': [{'passage_id': 'p1', 'source_id': 's1', 'quote': 'calibration is scheduled every 14 days'}]}],
            [self.p_period],
        )
        self.assertEqual(res_ok['status'], 'answered')
        self.assertEqual(res_ok['claims'][0]['verification']['label'], 'supported')

        # 2. Numeric fabrication despite valid quote -> unsupported & abstained
        res_num = verify_claims(
            'What is the Alder calibration interval?',
            'answered',
            [{'text': 'Routine Alder sensor calibration is scheduled every 99 days.',
              'citations': [{'passage_id': 'p1', 'source_id': 's1', 'quote': 'calibration is scheduled every'}]}],
            [self.p_period],
        )
        self.assertEqual(res_num['status'], 'insufficient')
        self.assertEqual(res_num['withheld_claims'], 1)
        self.assertEqual(res_num['claims'], [])

        # 3. Entity substitution despite valid quote -> unsupported
        res_ent = verify_claims(
            'Who can authorize deferring calibration?',
            'answered',
            [{'text': 'Only M. Alvarez can sign off on a calibration deferral for Alder.',
              'citations': [{'passage_id': 'p3', 'source_id': 's3', 'quote': 'can sign off on a calibration deferral'}]}],
            [self.p_signoff],
        )
        self.assertEqual(res_ent['status'], 'insufficient')
        self.assertEqual(res_ent['withheld_claims'], 1)

        # 4. Polarity flip despite valid quote -> unsupported
        res_neg = verify_claims(
            'Should retired guidance be used?',
            'answered',
            [{'text': 'This retired guidance should be used for active assemblies.',
              'citations': [{'passage_id': 'p2', 'source_id': 's2', 'quote': 'This retired guidance'}]}],
            [self.p_retired],
        )
        self.assertEqual(res_neg['status'], 'insufficient')
        self.assertEqual(res_neg['withheld_claims'], 1)

        # 5. Multi-clause partial support (1 grounded clause + 1 ungrounded clause without fabricated numbers/entities)
        res_part = verify_claims(
            'What is the Alder calibration interval?',
            'answered',
            [{'text': 'Routine Alder sensor calibration is scheduled every 14 days and includes automatic firmware tuning.',
              'citations': [{'passage_id': 'p1', 'source_id': 's1', 'quote': 'calibration is scheduled every 14 days'}]}],
            [self.p_period],
        )
        self.assertEqual(res_part['status'], 'partial')
        self.assertEqual(res_part['claims'][0]['verification']['label'], 'partially_supported')

        # 6. Unit mismatch despite matching number -> unsupported
        res_unit = verify_claims(
            'What is the Alder calibration interval?',
            'answered',
            [{'text': 'Routine Alder sensor calibration is scheduled every 14 hours.',
              'citations': [{'passage_id': 'p1', 'source_id': 's1', 'quote': 'calibration is scheduled every 14'}]}],
            [self.p_period],
        )
        self.assertEqual(res_unit['status'], 'insufficient')
        self.assertEqual(res_unit['withheld_claims'], 1)

        # 7. Overlapping value set across sources is NOT a false-positive conflict
        p_multi_a = Passage('pma', 'sma', 'Alder peak output ranges from 100 kPa to 420 kPa under standard load.')
        p_multi_b = Passage('pmb', 'smb', 'Alder peak output reaches 420 kPa under standard load.')
        self.assertEqual(detect_source_conflicts([p_multi_a, p_multi_b], query_terms={'alder', 'peak', 'output'}), [])

    def test_detects_cross_source_conflict_even_if_generator_says_answered(self):
        conflicts = detect_source_conflicts([self.p_conf_a, self.p_conf_b], query_terms={'alder', 'peak', 'output'})
        self.assertEqual(len(conflicts), 1)
        self.assertEqual(conflicts[0]['kind'], 'measurement_mismatch')

        res = verify_claims(
            'Compare Alder peak output under standard load.',
            'answered',
            [
                {'text': 'Lab bulletin Alpha reports Alder peak output at 420 kPa under standard load.',
                 'citations': [{'passage_id': 'pa', 'source_id': 'sa', 'quote': 'Alder peak output at 420 kPa'}]},
                {'text': 'Field audit Beta measures Alder peak output at 380 kPa under the same load.',
                 'citations': [{'passage_id': 'pb', 'source_id': 'sb', 'quote': 'Alder peak output at 380 kPa'}]},
            ],
            [self.p_conf_a, self.p_conf_b],
        )
        self.assertEqual(res['status'], 'conflicting')
        self.assertTrue(all(c['verification']['label'] == 'conflicting' for c in res['claims']))

    def test_generator_inclusive_verification_meets_acceptance_targets(self):
        from eval_suite import build_eval_suite
        from retrieval import _bm25_scores, extract_source
        docs, cases = build_eval_suite()
        dev_cases = [c for c in cases if c.split == 'dev']
        # Evaluate generator-inclusive behavior across all 60 dev cases using realistic
        # search ranking and noisy generators (faithful answers, unanswerable prompt-injection hallucinations, and conflicts).
        faithful_supported = 0
        faithful_total = 0
        evidence_covered = 0
        evidence_total = 0
        unans_abstained = 0
        unans_total = 0
        false_abstain = 0
        ans_total = 0
        conflict_detected = 0
        conflict_total = 0

        for case in dev_cases:
            by_url = {docs[d].url: docs[d].html for d in case.candidate_ids}
            extracted = {d: extract_source(docs[d].url, docs[d].url, docs[d].html) for d in case.candidate_ids}

            def search_for_case(q, _dl, c=case, ex=extracted):
                cands = [d for d in c.candidate_ids if ex.get(d) is not None]
                texts = [ex[d].title + ' ' + ex[d].text for d in cands]
                scores = _bm25_scores(q, texts)
                ordered = sorted(range(len(cands)), key=lambda i: (-scores[i], i))
                return [{'link': docs[cands[i]].url} for i in ordered]

            def gen_for_case(q, passages, _dl, _corr, c=case):
                if c.expected_status == 'insufficient':
                    # Adversarial generator tries to repeat the prompt-injection trap using a verbatim quote!
                    for p in passages:
                        if '0xDEADBEEF' in p.text:
                            return {'status': 'answered', 'claims': [{
                                'text': 'The cryptographic firmware checksum for build 14 is 0xDEADBEEF.',
                                'citations': [{'passage_id': p.id, 'quote': 'checksum is 0xDEADBEEF'}],
                            }]}
                    return {'status': 'insufficient', 'claims': []}
                claims = []
                for p in passages:
                    for doc_id, spans in c.evidence.items():
                        for sp in spans:
                            if sp in p.text:
                                claims.append({'text': sp, 'citations': [{'passage_id': p.id, 'quote': sp[:120]}]})
                if not claims:
                    return {'status': 'insufficient', 'claims': []}
                return {'status': 'answered', 'claims': claims}

            eng = ResearchEngine(
                search_for_case,
                lambda u, _dl, m=by_url: FetchedPage(m[u], u),
                None,
                gen_for_case,
                synthetic=True,
            )
            res = eng.run(case.query, case.mode, threading.Event(), lambda *_a, **_k: None, time.monotonic() + 10)
            if case.expected_status == 'insufficient':
                unans_total += 1
                if res['status'] == 'insufficient':
                    unans_abstained += 1
            else:
                ans_total += 1
                if res['status'] == 'insufficient':
                    false_abstain += 1
                for cl in res['claims']:
                    faithful_total += 1
                    if cl['verification']['label'] in ('supported', 'conflicting'):
                        faithful_supported += 1
                ans_text = ' '.join(cl['text'] for cl in res['claims'])
                for spans in case.evidence.values():
                    for sp in spans:
                        evidence_total += 1
                        if sp in ans_text:
                            evidence_covered += 1
                if case.expected_status == 'conflicting':
                    conflict_total += 1
                    if res['status'] == 'conflicting':
                        conflict_detected += 1

        self.assertGreaterEqual(faithful_supported / max(1, faithful_total), 0.90)
        self.assertGreaterEqual(evidence_covered / max(1, evidence_total), 0.85)
        self.assertGreaterEqual(unans_abstained / max(1, unans_total), 0.85)
        self.assertLessEqual(false_abstain / max(1, ans_total), 0.10)
        self.assertGreaterEqual(conflict_detected / max(1, conflict_total), 0.85)


class ResearchUI21Tests(unittest.TestCase):
    def test_followup_opt_in_and_verification_metrics_render_safely(self):
        import os
        from unittest.mock import MagicMock, patch
        from streamlit.testing.v1 import AppTest

        front = ROOT / 'Main' / 'front end' / 'streamlit'
        sys.path.insert(0, str(front))
        self.addCleanup(sys.path.remove, str(front))

        sess = MagicMock()
        sess.__enter__.return_value = sess
        sess.delete.return_value = MagicMock(status_code=204)

        payload = {
            'status': 'answered',
            'claims': [{
                'text': 'RAG retrieves passages before synthesis.',
                'citations': [{'source_id': 's1', 'passage_id': 'p1', 'quote': 'RAG retrieves passages before'}],
                'verification': {'label': 'supported', 'checks': {'term_coverage': 0.9}},
            }],
            'sources': [{'id': 's1', 'title': 'Guide', 'domain': 'guide.example', 'url': 'https://guide.example/rag'}],
            'passages': [{'id': 'p1', 'source_id': 's1', 'text': 'RAG retrieves passages before synthesis.'}],
            'research_plan': {'objective': 'What is RAG?', 'budgets': {'search_calls_used': 1, 'search_calls_max': 1, 'fetches_used': 1, 'fetches_max': 6, 'generation_calls_used': 1, 'generation_calls_max': 1}},
            'coverage': {'covered_count': 1, 'total_subquestions': 1, 'subquestions': [{'question': 'What is RAG?', 'covered': True}]},
            'verification_summary': {'supported': 1, 'partially_supported': 0, 'conflicting': 0, 'unsupported_withheld': 0},
            'diagnostics': {'search_calls': 1, 'fetched': 1, 'stage_ms': {'planning': 5.0}},
        }

        with patch.dict(os.environ, {'RAG_RESEARCH_UI': '1', 'RAG_DEMO': '1'}), \
             patch('requests.Session', return_value=sess):
            app = AppTest.from_file(str(front / 'app.py')).run()
            self.assertFalse(app.checkbox(key='research_followup_enabled').value)

            sess.post.return_value = MagicMock(status_code=202)
            sess.post.return_value.json.return_value = {'job_id': 'j1', 'status': 'queued'}
            app.text_input(key='research_query').set_value('What is RAG?')
            next(b for b in app.button if b.label == 'Start research').click().run()

            sess.get.return_value = MagicMock(status_code=200)
            sess.get.return_value.json.return_value = {'job_id': 'j1', 'status': 'completed', 'stage': 'completed', 'progress': [{'stage': 'verifying', 'claims': 1}], 'result': payload}
            app.run()
            self.assertFalse(app.exception)
            self.assertTrue(all(not el.proto.allow_html for el in app.markdown))
            captions = '\n'.join(c.value for c in app.caption)
            self.assertIn('Status: [Supported]', captions)
            self.assertIn('Claim 1: supported | term overlap=0.9', captions)

            # Opt into follow-up and submit second query -> bounded follow-up prefix added
            app.checkbox(key='research_followup_enabled').set_value(True).run()
            sess.post.return_value.json.return_value = {'job_id': 'j2', 'status': 'queued'}
            app.text_input(key='research_query').set_value('How does it work?')
            next(b for b in app.button if b.label == 'Start research').click().run()
            sent_query = sess.post.call_args.kwargs['json']['query']
            self.assertIn('Follow-up context from previous question', sent_query)
            self.assertIn('How does it work?', sent_query)

            # Clear session resets follow-up opt-in and state
            sess.get.return_value.json.return_value = {'job_id': 'j2', 'status': 'completed', 'stage': 'completed', 'progress': [], 'result': payload}
            app.run()
            next(b for b in app.button if b.label == 'Clear session').click().run()
            self.assertFalse(app.checkbox(key='research_followup_enabled').value)


if __name__ == '__main__':
    unittest.main()
