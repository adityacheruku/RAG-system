"""Exercise the actual utility functions without provider calls or credentials."""
import importlib.util
import os
import sys
import types
import unittest
import threading
from pathlib import Path
from unittest.mock import MagicMock, patch

UTILS = Path(__file__).resolve().parents[1] / 'Main' / 'flask app' / 'utils.py'


class UtilityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Block .env loading and expensive model construction before import.
        sentence = types.ModuleType('sentence_transformers')
        sentence.SentenceTransformer = MagicMock()
        sentence.util = MagicMock()
        with patch.dict(sys.modules, {'sentence_transformers': sentence}), \
             patch.dict(os.environ, {'SERPER_API_KEY': '', 'GOOGLE_API_KEY': ''}), \
             patch('model_policy.load_verified_model', return_value=MagicMock()), \
             patch('dotenv.load_dotenv') as load_env, \
             patch('google.generativeai.configure'):
            spec = importlib.util.spec_from_file_location('baseline_utils', UTILS)
            cls.utils = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(cls.utils)
            cls.loaded_env_path = load_env.call_args.args[0]

    def test_environment_path_is_relative_to_backend(self):
        self.assertEqual(self.loaded_env_path, UTILS.parent / '.env')

    def test_provider_call_returns_on_deadline(self):
        gate = threading.Event()
        try:
            with self.assertRaises(TimeoutError):
                self.utils.bounded_provider_call(lambda: gate.wait(1), 0.01)
        finally:
            gate.set()

    def test_search_uses_mock_provider(self):
        response = MagicMock(status_code=200)
        response.headers = {}
        response.iter_content.return_value = [b'{"organic_results":[{"link":"https://example.invalid"}]}']
        session = MagicMock(); session.__enter__.return_value = session
        session.get.return_value.__enter__.return_value = response
        with patch.object(self.utils.requests, 'Session', return_value=session):
            self.assertEqual(len(self.utils.search_articles('hello')), 1)
        self.assertFalse(session.trust_env)
        self.assertFalse(session.get.call_args.kwargs['allow_redirects'])
        self.assertEqual(session.get.call_args.kwargs['params']['output'], 'json')

    def test_fetch_uses_mock_http(self):
        response = b'<html><title>Title</title><p>Sample text</p></html>'
        with patch.object(self.utils.safe_http, 'fetch', return_value=response) as get:
            article, tokens = self.utils.fetch_article_content('https://example.invalid')
        self.assertEqual(article['title'], 'Title')
        self.assertEqual(tokens, ['Sample', 'text'])
        get.assert_called_once()

    def test_generate_uses_mock_model(self):
        model = MagicMock()
        model.generate_content.return_value.text = 'synthetic answer'
        with patch.object(self.utils.genai, 'GenerativeModel', return_value=model):
            result = self.utils.generate_answer({1: {'title': 'Title', 'content': 'Sample'}}, 'hello')
        self.assertEqual(result, 'synthetic answer')
        model.generate_content.assert_called_once()

    def test_failed_article_without_redirect_should_be_skipped(self):
        with patch.object(self.utils, 'fetch_article_content', return_value=(None, [])):
            documents, tokens = self.utils.concatenate_content([{'link': 'https://example.invalid'}])
        self.assertEqual((documents, tokens), ({}, []))

    def test_search_missing_organic_results_is_empty(self):
        response = MagicMock(status_code=200)
        response.headers = {}
        response.iter_content.return_value = [b'{}']
        session = MagicMock(); session.__enter__.return_value = session
        session.get.return_value.__enter__.return_value = response
        with patch.object(self.utils.requests, 'Session', return_value=session):
            self.assertEqual(self.utils.search_articles('hello'), [])

    def test_search_provider_error_is_not_empty_success(self):
        response = MagicMock(status_code=200)
        response.headers = {}
        response.iter_content.return_value = [b'{"error":"synthetic provider failure"}']
        session = MagicMock(); session.__enter__.return_value = session
        session.get.return_value.__enter__.return_value = response
        with patch.object(self.utils.requests, 'Session', return_value=session):
            with self.assertRaises((ValueError, RuntimeError)):
                self.utils.search_articles('hello')

    def test_search_response_size_is_bounded(self):
        response = MagicMock(status_code=200)
        response.headers = {}
        response.iter_content.return_value = [b'x' * 1000001]
        session = MagicMock(); session.__enter__.return_value = session
        session.get.return_value.__enter__.return_value = response
        with patch.object(self.utils.requests, 'Session', return_value=session):
            with self.assertRaises(RuntimeError):
                self.utils.search_articles('hello')

    def test_skipped_invalid_and_failed_sources_keep_stable_ids(self):
        articles = [{'link':'one'}, {}, {'link':'three'}, {'link':'four'}]
        def fetch(url):
            if url == 'one': return None, []
            if url == 'three': return {'title':'C','content':'charlie'}, ['charlie']
            return {'title':'D','content':'delta'}, ['delta']
        with patch.object(self.utils, 'fetch_article_content', side_effect=fetch):
            docs, tokens = self.utils.concatenate_content(articles)
        self.assertEqual(list(docs), [3, 4])
        self.assertEqual(tokens, [['charlie'], ['delta']])

    def test_partial_exception_does_not_abort_remaining_articles(self):
        def fetch(url):
            if url == 'one': raise RuntimeError('synthetic failure')
            return {'title':'B','content':'bravo'}, ['bravo']
        with patch.object(self.utils, 'fetch_article_content', side_effect=fetch):
            docs, tokens = self.utils.concatenate_content([{'link':'one'}, {'link':'two'}])
        self.assertEqual(list(docs), [2])
        self.assertEqual(tokens, [['bravo']])

    def test_empty_or_unusable_content_does_not_enter_corpus(self):
        with patch.object(self.utils, 'fetch_article_content', return_value=({'title':'A','content':' '}, [])):
            docs, tokens = self.utils.concatenate_content([{'link':'one'}])
        self.assertEqual((docs, tokens), ({}, []))

    def test_empty_tfidf_vocabulary_returns_no_rankings(self):
        self.assertEqual(len(self.utils.sparse_retrieval('anything', [['a']])), 0)

    def test_redirect_failure_is_isolated(self):
        articles = [{'link':'one', 'redirect_link':'fallback'}, {'link':'two'}]
        def fetch(url):
            if url == 'one': return None, []
            return {'title':'B', 'content':'bravo'}, ['bravo']
        with patch.object(self.utils, 'fetch_article_content', side_effect=fetch), \
             patch.object(self.utils.safe_http, 'fetch', side_effect=RuntimeError('offline')):
            docs, tokens = self.utils.concatenate_content(articles)
        self.assertEqual(list(docs), [2])
        self.assertEqual(tokens, [['bravo']])

    def test_actual_pipeline_preserves_id_and_rank_after_failed_source(self):
        articles = [{'link':'one'}, {'link':'two'}, {'link':'three'}]
        def fetch(url):
            if url == 'one': return None, []
            return {'title':url, 'content':url}, [url]
        with patch.dict(sys.modules, {'utils': self.utils}):
            spec = importlib.util.spec_from_file_location('integrated_app', UTILS.parent / 'app.py')
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
        module.app.config['RAG_TOP_K'] = 1
        with patch.object(self.utils, 'search_articles', return_value=articles), \
             patch.object(self.utils, 'fetch_article_content', side_effect=fetch), \
             patch.object(self.utils, 'sparse_retrieval', return_value=[1, 0]), \
             patch.object(self.utils, 'dense_retrieval', return_value=[1, 0]), \
             patch.object(self.utils, 'generate_answer', return_value='synthetic') as generate:
            response = module.app.test_client().post('/query', json={'query':'hello'})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(list(generate.call_args.args[0]), [3])
        self.assertEqual(generate.call_args.args[0][3]['title'], 'three')


if __name__ == '__main__':
    unittest.main()
