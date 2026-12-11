"""Offline characterization tests for the existing Flask prototype."""
import importlib.util
import sys
import unittest
from pathlib import Path
from types import ModuleType
from unittest.mock import MagicMock, patch

ROOT = Path(__file__).resolve().parents[1]
APP_PATH = ROOT / 'Main' / 'flask app' / 'app.py'


class BaselineTests(unittest.TestCase):
    def setUp(self):
        self.utils = ModuleType('utils')
        for name in ('search_articles', 'concatenate_content', 'sparse_retrieval',
                     'dense_retrieval', 'rerank_results', 'generate_answer'):
            setattr(self.utils, name, MagicMock())
        self.utils.search_articles.return_value = [{'link': 'https://example.invalid'}]
        self.utils.concatenate_content.return_value = ({1: {'title': 'A', 'content': 'sample'}}, [['sample']])
        self.utils.sparse_retrieval.return_value = [0]
        self.utils.dense_retrieval.return_value = [0]
        self.utils.rerank_results.return_value = [0]
        self.utils.generate_answer.return_value = 'mock answer'
        self.modules = patch.dict(sys.modules, {'utils': self.utils})
        self.modules.start()
        spec = importlib.util.spec_from_file_location('baseline_app', APP_PATH)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        self.module = module
        self.app = module.app
        self.app.config['RAG_TOP_K'] = 3
        self.client = self.app.test_client()

    def tearDown(self):
        self.modules.stop()

    def test_valid_query_uses_mocked_pipeline(self):
        response = self.client.post('/query', json={'query': 'hello'})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.get_json(), {'answer': 'mock answer'})
        self.utils.search_articles.assert_called_once_with('hello')
        self.utils.generate_answer.assert_called_once()

    def test_empty_query_rejected_without_search(self):
        response = self.client.post('/query', json={'query': ''})
        self.assertEqual(response.status_code, 400)
        self.utils.search_articles.assert_not_called()

    def test_upstream_error_returns_500(self):
        self.utils.search_articles.side_effect = RuntimeError('synthetic error')
        self.assertEqual(self.client.post('/query', json={'query': 'hello'}).status_code, 500)
        self.utils.generate_answer.assert_not_called()

    def test_existing_non_object_input_should_be_client_error(self):
        response = self.client.post('/query', json=['not', 'an', 'object'])
        self.assertEqual(response.status_code, 400)
        self.utils.search_articles.assert_not_called()

    def test_existing_retrieval_should_filter_generation_context(self):
        docs = {1: {'title': 'A', 'content': 'first'}, 2: {'title': 'B', 'content': 'second'}}
        self.utils.concatenate_content.return_value = (docs, [['first'], ['second']])
        self.utils.rerank_results.return_value = [1]
        self.client.post('/query', json={'query': 'hello'})
        passed = self.utils.generate_answer.call_args.args[0]
        self.assertEqual(len(passed), 1)
        self.assertEqual(next(iter(passed.values()))['title'], 'B')

    def test_invalid_requests_do_not_call_providers(self):
        cases = [None, [], 3, 'text', {}, {'query': None}, {'query': 42},
                 {'query': []}, {'query': '   '}, {'query': 'x' * 2001}]
        for body in cases:
            with self.subTest(body_type=type(body).__name__):
                response = self.client.post('/query', json=body)
                self.assertEqual(response.status_code, 400)
                self.assertEqual(response.get_json(), {'answer': 'Invalid query'})
        self.assertEqual(self.client.post('/query', data='{', content_type='application/json').status_code, 400)
        self.assertEqual(self.client.post('/query', data='abc', content_type='text/plain').status_code, 400)
        self.utils.search_articles.assert_not_called()
        self.utils.generate_answer.assert_not_called()

    def test_valid_query_boundary(self):
        response = self.client.post('/query', json={'query': 'x' * 2000})
        self.assertEqual(response.status_code, 200)

    def test_skipped_ids_follow_rank_and_top_k(self):
        docs = {1: {'title':'A','content':'alpha'}, 3: {'title':'C','content':'charlie'}, 4: {'title':'D','content':'delta'}}
        self.utils.concatenate_content.return_value = (docs, [['alpha'], ['charlie'], ['delta']])
        self.utils.rerank_results.return_value = [2, 0, 1]
        self.app.config['RAG_TOP_K'] = 2
        self.assertEqual(self.client.post('/query', json={'query':'test'}).status_code, 200)
        passed = self.utils.generate_answer.call_args.args[0]
        self.assertEqual(list(passed), [4, 1])
        self.assertEqual([x['title'] for x in passed.values()], ['D', 'A'])

    def test_empty_corpus_never_invokes_retrieval_or_generation(self):
        self.utils.concatenate_content.return_value = ({}, [])
        response = self.client.post('/query', json={'query': 'test'})
        self.assertEqual(response.status_code, 404)
        self.assertEqual(response.get_json(), {'answer': 'No usable content found'})
        self.utils.sparse_retrieval.assert_not_called()
        self.utils.generate_answer.assert_not_called()

    def test_upstream_error_does_not_expose_exception(self):
        self.utils.search_articles.side_effect = RuntimeError('sensitive-sentinel')
        response = self.client.post('/query', json={'query': 'test'})
        self.assertEqual(response.status_code, 500)
        self.assertNotIn('sensitive-sentinel', response.get_data(as_text=True))

    def test_sparse_empty_still_uses_dense_retrieval(self):
        self.utils.sparse_retrieval.return_value = []
        self.utils.dense_retrieval.return_value = [0]
        self.utils.rerank_results.return_value = [0]
        response = self.client.post('/query', json={'query': 'test'})
        self.assertEqual(response.status_code, 200)
        self.utils.dense_retrieval.assert_called_once()
        self.utils.generate_answer.assert_called_once()

    def test_top_k_configuration_is_bounded_and_has_safe_default(self):
        for value, expected in [('0', 1), ('100', 10), ('2', 2), ('not-a-number', 3)]:
            with self.subTest(value=value), patch.dict('os.environ', {'RAG_TOP_K': value}, clear=True):
                self.assertEqual(self.module.configured_top_k(), expected)
        with patch.dict('os.environ', {}, clear=True):
            self.assertEqual(self.module.configured_top_k(), 3)

    def test_oversized_request_rejected_without_provider_calls(self):
        response = self.client.post('/query', data='x' * 20000, content_type='application/json')
        self.assertEqual(response.status_code, 413)
        response = self.client.post('/query', data='x' * 20000, content_type='text/plain')
        self.assertEqual(response.status_code, 413)
        self.utils.search_articles.assert_not_called()

    def test_excessive_requests_are_rejected(self):
        self.app.config['RATE_LIMIT'] = 2
        for _ in range(2): self.assertEqual(self.client.post('/query', json={'query':'hello'}).status_code, 200)
        self.assertEqual(self.client.post('/query', json={'query':'hello'}).status_code, 429)
        self.assertEqual(self.utils.search_articles.call_count, 2)

    def test_failure_diagnostics_do_not_log_input_or_exception(self):
        self.utils.search_articles.side_effect = RuntimeError('secret-exception-sentinel')
        with self.assertLogs(self.module.logger, level='WARNING') as captured:
            response = self.client.post('/query', json={'query': 'private-query-sentinel'})
        self.assertEqual(response.status_code, 500)
        output = '\n'.join(captured.output)
        self.assertNotIn('private-query-sentinel', output)
        self.assertNotIn('secret-exception-sentinel', output)

    def test_server_logs_do_not_include_request_target(self):
        handler = object.__new__(self.module.SafeRequestHandler)
        with self.assertLogs(self.module.logger, level='INFO') as captured:
            handler.log('info', 'request %s', '/query?secret=sentinel')
            handler.log_request(200)
        self.assertNotIn('sentinel', '\n'.join(captured.output))


if __name__ == '__main__':
    unittest.main()
