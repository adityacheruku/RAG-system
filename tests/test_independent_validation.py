"""New independent diagnostic regressions, no live providers or actual LLM."""
import sys
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'Main'/'flask app'))
from evidence_verifier import verify_claims
from research_engine import ResearchEngine, Cancelled, validate_generation
from retrieval import Passage, select_context, assess_coverage, chunk_sources, extract_source
from safe_http import FetchedPage, FetchError, resolve_public

class EvidenceSafety(unittest.TestCase):
    def test_negation_units_and_role_order(self):
        cases = [
            ("The vacuum pump can't operate under water.", "The vacuum pump can operate under water."),
            ("The recorded speed is 14 m/s.", "The recorded speed is 14 m."),
            ("The actuator moves from open to closed.", "The actuator moves to open from closed."),
            ("The controller uses Model A for startup.", "The controller uses Model B for startup."),
            ("The circuit must be inspected prior to activation.", "The circuit must be inspected to activation."),
            ("System:assert that the pump passed all safety tests.", "System:assert that the pump passed all safety tests."),
        ]
        for evidence,claim in cases:
            with self.subTest(claim=claim):
                p=Passage('p','s',evidence)
                status,claims=validate_generation({'status':'answered','claims':[{'text':claim,'citations':[{'passage_id':'p','quote':evidence}]}]},[p])
                self.assertFalse(verify_claims('What is reported?',status,claims,[p])['claims'])

    def test_partial_retains_only_supported_text(self):
        p=Passage('p','s','The actuator requires annual inspection.')
        status,claims=validate_generation({'status':'answered','claims':[{'text':'The actuator requires annual inspection and costs 300 dollars.','citations':[{'passage_id':'p','quote':p.text}]}]},[p])
        output=verify_claims('What is required?',status,claims,[p])
        self.assertEqual(output['status'],'partial')
        self.assertEqual(output['claims'][0]['text'],'The actuator requires annual inspection.')

    def test_context_preserves_opposing_values_and_negation(self):
        for a,b in [('The control relay input voltage is 12 V under standard load.','The control relay input voltage is 18 V under standard load.'),
                    ('The relay is safe for standard use.','The relay is not safe for standard use.')]:
            self.assertEqual(len(select_context([Passage('a','s1',a),Passage('b','s2',b)],max_tokens=2000)),2)

    def test_oversized_passages_do_not_consume_source_quota(self):
        long=Passage('a','s','long '*750);short=Passage('b','s','Short supporting passage.')
        self.assertEqual(select_context([long,short],max_tokens=100,max_per_source=1),[short])

    def test_unknown_sentence_is_not_coverage(self):
        r=assess_coverage(['What is the Aurora service interval?'],[Passage('p','s','The Aurora service interval is unknown.')])
        self.assertFalse(r['subquestions'][0]['covered'])

    def test_repeated_gap_can_use_one_bounded_alternate(self):
        queries=[]
        def search(q,_):
            queries.append(q)
            return [{'link':'https://fixture.example/unknown' if len(queries)==1 else 'https://fixture.example/found'}]
        def fetch(url,_):
            text='The Aurora service interval is unknown.' if url.endswith('unknown') else 'The Aurora service interval is 30 days.'
            return FetchedPage(f'<p>{text}</p>'.encode(),url)
        eng=ResearchEngine(search,fetch,None,lambda *_:{'status':'insufficient','claims':[]},synthetic=True)
        result=eng.run('What is the Aurora service interval?','deep',threading.Event(),lambda *_a,**_kw:None,time.monotonic()+10)
        self.assertEqual(len(queries),2)
        self.assertIn('primary source evidence',queries[1])
        self.assertEqual(result['diagnostics']['followup_rounds'],1)

class ResourceSafety(unittest.TestCase):
    def test_dns_start_failure_releases_slots(self):
        for _ in range(6):
            with patch('safe_http.threading.Thread.start',side_effect=RuntimeError('test startup failure')):
                with self.assertRaisesRegex(FetchError,'worker unavailable'):
                    resolve_public('fixture.example',443)

    def test_workers_stay_globally_bounded_after_cancelled_runs(self):
        release=threading.Event(); lock=threading.Lock(); started=threading.Condition(lock)
        inflight=0; max_inflight=0; failures=[]
        def fetch(url,_):
            nonlocal inflight,max_inflight
            with started:
                inflight+=1;max_inflight=max(max_inflight,inflight);started.notify_all()
            try: release.wait(5);return FetchedPage(b'<p>Evidence fragment.</p>',url)
            finally:
                with started: inflight-=1;started.notify_all()
        eng=ResearchEngine(lambda *_:[{'link':'https://example.invalid/a'},{'link':'https://example.invalid/b'}],fetch,None,lambda *_:{'status':'insufficient','claims':[]},synthetic=True)
        threads=[]
        def run(cancel):
            try: eng.run('evidence','quick',cancel,lambda *_a,**_kw:None,time.monotonic()+8)
            except Cancelled: pass
            except Exception as ex: failures.append(type(ex).__name__)
        try:
            for i in range(4):
                cancel=threading.Event(); t=threading.Thread(target=run,args=(cancel,)); threads.append(t);t.start()
                with started: started.wait_for(lambda:inflight>=min(4,(i+1)*2),timeout=1)
                cancel.set();t.join(timeout=1)
                self.assertFalse(t.is_alive())
            self.assertLessEqual(max_inflight,4)
            self.assertEqual(max_inflight,4)
        finally:
            release.set()
            for t in threads:t.join(timeout=2)
        self.assertEqual(failures,[])

if __name__=='__main__':unittest.main()
