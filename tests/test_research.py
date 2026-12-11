"""Offline research-engine and API contracts; no paid providers."""
import importlib.util
import sys
import threading
import time
import types
import unittest
from pathlib import Path
from unittest.mock import patch, MagicMock

BACKEND = Path(__file__).resolve().parents[1] / 'Main' / 'flask app'
sys.path.insert(0, str(BACKEND))
from research_engine import ResearchEngine, validate_generation, InvalidEvidence
from retrieval import extract_source, chunk_sources, plan_queries, rank_passages, select_context
from safe_http import FetchedPage


class ResearchTests(unittest.TestCase):
    def setUp(self):
        self.url = 'https://research.example/guide'
        self.body = b'<html><title>Guide</title><nav>Ignore navigation</nav><p>Research uses evidence to support claims.</p></html>'
        self.source = extract_source(self.url, self.url, self.body)
        self.passage = chunk_sources([self.source])[0]

    def test_validated_exact_quote_and_unknown_reference(self):
        raw = {'status': 'answered', 'claims': [{'text': 'Evidence supports claims.', 'citations': [
            {'passage_id': self.passage.id, 'source_id': 'fake', 'quote': 'Research uses evidence'}]}]}
        status, claims = validate_generation(raw, [self.passage])
        self.assertEqual(status, 'answered')
        self.assertEqual(claims[0]['citations'][0]['source_id'], self.source.id)
        raw['claims'][0]['citations'][0]['quote'] = 'Fabricated quotation'
        with self.assertRaises(InvalidEvidence):
            validate_generation(raw, [self.passage])
        with self.assertRaises(InvalidEvidence):
            validate_generation({'status': [], 'claims': []}, [self.passage])
        raw['claims'][0]['citations'][0]['passage_id'] = 'made-up'
        with self.assertRaises(InvalidEvidence):
            validate_generation(raw, [self.passage])

    def test_stable_offsets_and_deduplication(self):
        other = extract_source('https://research.example/alias', 'https://research.example/alias', self.body)
        passages = chunk_sources([self.source, other])
        self.assertEqual(len(passages), 1)
        p = passages[0]
        self.assertEqual(self.source.text[p.start:p.end], p.text)
        self.assertNotIn('navigation', self.source.text)
        self.assertEqual(self.passage.id, p.id)

    def test_query_planning_and_sparse_fallback(self):
        self.assertEqual(plan_queries('Compare TF-IDF and BM25', 'quick'), ['Compare TF-IDF and BM25'])
        self.assertEqual(len(plan_queries('Compare TF-IDF and BM25', 'deep')), 3)
        self.assertEqual(plan_queries('Compare A and B in 2025', 'deep'), ['Compare A and B in 2025'])
        self.assertEqual(rank_passages('unmatched', [self.passage]), [])
        self.assertEqual(rank_passages('research', [self.passage], lambda _: None), [self.passage])
        self.assertEqual(select_context([self.passage], max_tokens=1), [])

    def test_engine_abstains_without_content(self):
        generate = MagicMock()
        engine = ResearchEngine(lambda *_: [], MagicMock(), None, generate, synthetic=True)
        result = engine.run('research', 'quick', threading.Event(), lambda *_a, **_k: None, time.monotonic()+5)
        self.assertEqual(result['status'], 'insufficient')
        generate.assert_not_called()

    def test_deep_corrects_invalid_output_once(self):
        generate = MagicMock(side_effect=[{}, {'status':'answered','claims':[
            {'text':'Research uses evidence.', 'citations':[{'passage_id':self.passage.id,'quote':'Research uses evidence'}]}]}])
        engine = ResearchEngine(lambda *_: [{'link':self.url}], lambda *_: FetchedPage(self.body,self.url),
                                None, generate, synthetic=True)
        result = engine.run('research', 'deep', threading.Event(), lambda *_a, **_k: None, time.monotonic()+10)
        self.assertEqual(result['status'],'answered')
        self.assertEqual(generate.call_count,2)
        self.assertTrue(generate.call_args.args[-1])
        self.assertTrue(result['sources'][0]['fetched_at'])

    def test_deep_interleaves_search_candidates(self):
        def search(q, _deadline):
            return [{'link':f'https://research.example/{q.replace(" ","-")}/{i}'} for i in range(10)]
        fetch = MagicMock(side_effect=lambda url,_: FetchedPage(self.body,url))
        engine = ResearchEngine(search, fetch, None, lambda *_: {'status':'insufficient','claims':[]}, synthetic=True)
        engine.run('Compare TF-IDF and BM25','deep',threading.Event(),lambda *_a,**_k:None,time.monotonic()+10)
        urls = [c.args[0] for c in fetch.call_args_list]
        self.assertEqual(len(urls),10)
        self.assertTrue(any('/BM25/' in url for url in urls))

    def test_duplicate_urls_and_failed_source_yield_partial(self):
        search = lambda *_: [{'link':self.url}, {'link':self.url+'#fragment'},
                             {'link':'https://127.0.0.1/'}, {'link':'https://research.example/fail'}]
        def fetch(url,_):
            if url.endswith('/fail'):
                raise TimeoutError()
            return FetchedPage(self.body,url)
        generate = lambda q, ps, *_: {'status':'answered','claims':[{'text':'Research uses evidence.',
                    'citations':[{'passage_id':ps[0].id,'quote':'Research uses evidence'}]}]}
        engine = ResearchEngine(search,fetch,None,generate,synthetic=True)
        result = engine.run('research','quick',threading.Event(),lambda *_a,**_k:None,time.monotonic()+10)
        self.assertEqual(result['status'],'partial')
        self.assertEqual(result['diagnostics']['fetched'],1)
        self.assertEqual(result['diagnostics']['failed_sources'],1)


class JobTests(unittest.TestCase):
    def setUp(self):
        spec = importlib.util.spec_from_file_location('job_test_app', BACKEND/'app.py')
        self.module = importlib.util.module_from_spec(spec)
        with patch.dict(sys.modules, {'utils':types.ModuleType('utils')}):
            spec.loader.exec_module(self.module)
        self.app = self.module.app
        self.client = self.app.test_client()
        self.engine = MagicMock()
        self.engine.run.return_value = {'status':'insufficient','answer':'No evidence'}
        self.app.config['RESEARCH_ENGINE_FACTORY'] = lambda: self.engine

    def wait(self, jid):
        end = time.monotonic()+3
        while time.monotonic()<end:
            response = self.client.get('/research/jobs/'+jid)
            data = response.get_json()
            if data['status'] in ('completed','failed','cancelled'):
                return data
            time.sleep(.01)
        self.fail('Job did not finish')

    def test_invalid_submission_no_provider(self):
        for body in [[], {}, {'query':' ', 'mode':'quick'}, {'query':'x','mode':[]}, {'query':'x'*2001,'mode':'deep'}]:
            self.assertEqual(self.client.post('/research/jobs',json=body).status_code,400)
        self.engine.run.assert_not_called()

    def test_job_lifecycle_and_discard(self):
        response = self.client.post('/research/jobs',json={'query':'research','mode':'quick'})
        self.assertEqual(response.status_code,202)
        self.assertEqual(response.headers['Cache-Control'],'no-store')
        jid = response.get_json()['job_id']
        self.assertEqual(self.wait(jid)['status'],'completed')
        self.assertEqual(self.client.delete('/research/jobs/'+jid).status_code,200)
        self.assertEqual(self.client.get('/research/jobs/'+jid).status_code,404)

    def test_cancel_discards_late_result(self):
        started = threading.Event()
        def run(q,m,cancelled,report,deadline):
            started.set()
            cancelled.wait(2)
            return {'answer':'should not escape'}
        self.engine.run.side_effect = run
        jid = self.client.post('/research/jobs',json={'query':'research','mode':'deep'}).get_json()['job_id']
        self.assertTrue(started.wait(1))
        self.assertEqual(self.client.post('/research/jobs/'+jid+'/cancel').status_code,200)
        result = self.wait(jid)
        self.assertEqual(result['status'],'cancelled')
        self.assertNotIn('result',result)

    def test_unconfigured_live_fails_closed(self):
        self.app.config.pop('RESEARCH_ENGINE_FACTORY')
        with patch.dict('os.environ', {'RAG_ENABLE_LIVE_RESEARCH':'0'}):
            self.assertEqual(self.client.post('/research/jobs',json={'query':'question','mode':'quick'}).status_code,503)

    def test_research_rejects_unexpected_host_and_origin(self):
        for headers in ({'Host':'untrusted.example'}, {'Origin':'https://untrusted.example'}):
            self.assertEqual(self.client.post('/research/jobs',json={'query':'q','mode':'quick'},headers=headers).status_code,403)
        self.engine.run.assert_not_called()

    def test_synthetic_jobs_replay_real_research_engine_without_provider_imports(self):
        # Import only the pure fixture adapters, not the server/model startup.
        sys.path.insert(0, str(BACKEND.parents[1] / 'demo'))
        try:
            from research_data import make_demo_engine
        finally:
            sys.path.pop(0)
        self.app.config['RESEARCH_ENGINE_FACTORY'] = make_demo_engine
        for mode, query, status in (
            ('quick', 'What is RAG?', 'answered'),
            ('deep', 'Compare TF-IDF and dense retrieval', 'answered'),
            ('quick', 'Unrelated zeppelin itinerary', 'insufficient'),
        ):
            with self.subTest(mode=mode, query=query):
                response = self.client.post('/research/jobs', json={'query':query,'mode':mode})
                self.assertEqual(response.status_code,202)
                job = self.wait(response.get_json()['job_id'])
                self.assertEqual(job['status'],'completed')
                result = job['result']
                self.assertTrue(result['diagnostics']['synthetic'])
                self.assertEqual(result['status'],status)
                passages = {p['id']:p for p in result['passages']}
                for claim in result['claims']:
                    for citation in claim['citations']:
                        passage = passages[citation['passage_id']]
                        self.assertIn(citation['quote'],passage['text'])
                        self.assertEqual(citation['source_id'],passage['source_id'])

    def test_strict_fetch_rejects_nonstandard_port_and_nontext(self):
        import safe_http
        with patch.object(safe_http,'resolve_public') as resolve:
            with self.assertRaises(safe_http.FetchError):
                safe_http.fetch_page('https://research.example:8443/')
            with self.assertRaises(safe_http.FetchError):
                safe_http.fetch_page('https://research.example:0/')
            resolve.assert_not_called()
        response = MagicMock(status=200)
        response.getheader.side_effect = lambda name: 'application/pdf' if name=='Content-Type' else None
        conn = MagicMock()
        conn.getresponse.return_value = response
        with patch.object(safe_http,'resolve_public',return_value=['8.8.8.8']), patch.object(safe_http,'open_connection',return_value=conn):
            with self.assertRaises(safe_http.FetchError):
                safe_http.fetch_page('https://research.example/')
        response.read1.assert_not_called()

    def test_strict_fetch_checks_redirect_and_preserves_final_url(self):
        import safe_http
        response = MagicMock(status=302)
        response.getheader.side_effect = lambda name: 'http://research.example/' if name=='Location' else None
        conn = MagicMock()
        conn.getresponse.return_value = response
        with patch.object(safe_http,'resolve_public',return_value=['8.8.8.8']), patch.object(safe_http,'open_connection',return_value=conn):
            with self.assertRaises(safe_http.FetchError):
                safe_http.fetch_page('https://research.example/')
        response.getheader.side_effect = lambda name: '/final' if name=='Location' else None
        final = MagicMock(status=200)
        final.getheader.side_effect = lambda name: 'text/html' if name=='Content-Type' else None
        final.read1.side_effect = [b'<p>final</p>',b'']
        last = MagicMock(); last.getresponse.return_value = final
        with patch.object(safe_http,'resolve_public',return_value=['8.8.8.8']), patch.object(safe_http,'open_connection',side_effect=[conn,last]):
            self.assertEqual(safe_http.fetch_page('https://research.example/').final_url,'https://research.example/final')


if __name__ == '__main__':
    unittest.main()
