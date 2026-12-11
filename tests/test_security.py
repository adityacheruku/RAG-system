"""Security regressions: no live DNS, network, providers, or credentials."""
import importlib.util
import socket
import sys
import types
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

ROOT = Path(__file__).resolve().parents[1]
BACKEND = ROOT / 'Main' / 'flask app'
sys.path.insert(0, str(BACKEND))


class NetworkSafetyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import safe_http
        cls.safe = safe_http

    def addresses(self, *ips):
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, '', (ip, 80)) for ip in ips]

    def test_reject_private_loopback_link_local_and_mixed_dns(self):
        for ip in ['127.0.0.1', '10.1.2.3', '169.254.169.254', '192.168.1.1', '224.0.0.1', 'ff02::1', '::ffff:8.8.8.8']:
            with self.subTest(ip=ip), patch.object(socket, 'getaddrinfo', return_value=self.addresses(ip)):
                with self.assertRaises(self.safe.UnsafeURL):
                    self.safe.resolve_public('test.example', 80)
        with patch.object(socket, 'getaddrinfo', return_value=self.addresses('8.8.8.8', '127.0.0.1')):
            with self.assertRaises(self.safe.UnsafeURL):
                self.safe.resolve_public('test.example', 80)

    def test_unsafe_scheme_and_credentials_rejected(self):
        for url in ['file:///etc/passwd', 'http://name:password@example.test/', 'http://127.0.0.1/']:
            with self.subTest(url=url), self.assertRaises(self.safe.FetchError):
                self.safe.fetch(url)

    def test_redirect_to_private_destination_is_rejected(self):
        response = MagicMock(status=302)
        response.getheader.side_effect = lambda name, default=None: {'Location': 'http://127.0.0.1/'}.get(name, default)
        connection = MagicMock()
        connection.getresponse.return_value = response
        with patch.object(self.safe, 'resolve_public', return_value=['8.8.8.8']), \
             patch.object(self.safe, 'open_connection', return_value=connection) as opened:
            with self.assertRaises(self.safe.FetchError): self.safe.fetch('http://example.test/')
        self.assertEqual(opened.call_count, 1)

    def test_size_limit_and_timeout_are_safe(self):
        response = MagicMock(status=200)
        response.getheader.side_effect = lambda name, default=None: {'Content-Length': '999999999'}.get(name, default)
        conn = MagicMock(); conn.getresponse.return_value = response
        with patch.object(self.safe, 'resolve_public', return_value=['8.8.8.8']), \
             patch.object(self.safe, 'open_connection', return_value=conn):
            with self.assertRaises(self.safe.FetchError): self.safe.fetch('http://example.test/')
        with patch.object(self.safe, 'resolve_public', side_effect=TimeoutError):
            with self.assertRaises(self.safe.FetchError): self.safe.fetch('http://example.test/')

    def test_dns_answer_is_pinned_to_connection(self):
        response = MagicMock(status=200)
        response.getheader.return_value = None
        response.read1.side_effect = [b'hello', b'']
        conn = MagicMock(); conn.getresponse.return_value = response
        with patch.object(self.safe, 'resolve_public', side_effect=[['8.8.8.8'], ['127.0.0.1']]) as resolve, \
             patch.object(self.safe, 'open_connection', return_value=conn) as opened:
            self.assertEqual(self.safe.fetch('http://example.test/'), b'hello')
        self.assertEqual(resolve.call_count, 1)
        self.assertEqual(opened.call_args.args[1], '8.8.8.8')

    def test_actual_connection_uses_pinned_ip_and_original_tls_hostname(self):
        raw = MagicMock()
        context = MagicMock()
        with patch.object(socket, 'create_connection', return_value=raw) as connect, \
             patch.object(self.safe.ssl, 'create_default_context', return_value=context):
            connection = self.safe.open_connection('https', '8.8.8.8', 'example.test', 443, 3)
            connection.connect()
        self.assertEqual(connect.call_args.args[0], ('8.8.8.8', 443))
        self.assertEqual(context.wrap_socket.call_args.kwargs['server_hostname'], 'example.test')

    def test_streamed_response_over_limit_and_compression_rejected(self):
        response = MagicMock(status=200)
        response.getheader.return_value = None
        response.read1.side_effect = [b'x' * (self.safe.MAX_BYTES + 1)]
        conn = MagicMock(); conn.getresponse.return_value = response
        with patch.object(self.safe, 'resolve_public', return_value=['8.8.8.8']), \
             patch.object(self.safe, 'open_connection', return_value=conn):
            with self.assertRaises(self.safe.FetchError): self.safe.fetch('http://example.test/')
        response.getheader.side_effect = lambda name, default=None: 'gzip' if name == 'Content-Encoding' else None
        with patch.object(self.safe, 'resolve_public', return_value=['8.8.8.8']), \
             patch.object(self.safe, 'open_connection', return_value=conn):
            with self.assertRaises(self.safe.FetchError): self.safe.fetch('http://example.test/')

    def test_redirect_count_is_bounded(self):
        response = MagicMock(status=302)
        response.getheader.side_effect = lambda name, default=None: '/next' if name == 'Location' else default
        conn = MagicMock(); conn.getresponse.return_value = response
        with patch.object(self.safe, 'resolve_public', return_value=['8.8.8.8']), \
             patch.object(self.safe, 'open_connection', return_value=conn) as opened:
            with self.assertRaises(self.safe.FetchError): self.safe.fetch('http://example.test/')
        self.assertEqual(opened.call_count, self.safe.MAX_REDIRECTS + 1)


class SessionPrivacyTests(unittest.TestCase):
    def test_session_data_is_isolated_and_reset(self):
        path = ROOT / 'Main' / 'front end' / 'streamlit' / 'session_history.py'
        spec = importlib.util.spec_from_file_location('session_history', path)
        module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
        first, second = {}, {}
        module.add(first, 'q', 'a')
        self.assertEqual(module.entries(second), [])
        first['latest_query'] = 'q'; first['latest_answer'] = 'a'; first['query_input'] = 'q'
        module.clear(first)
        self.assertEqual(module.entries(first), [])
        self.assertNotIn('latest_answer', first)
        self.assertNotIn('query_input', first)

    def test_session_history_is_bounded(self):
        path = ROOT / 'Main' / 'front end' / 'streamlit' / 'session_history.py'
        spec = importlib.util.spec_from_file_location('bounded_history', path)
        module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
        state = {}
        for index in range(60): module.add(state, str(index), 'answer')
        self.assertEqual(len(module.entries(state)), 50)
        self.assertEqual(module.entries(state)[0]['query'], '10')

    def test_streamlit_sessions_do_not_share_or_persist_history(self):
        from streamlit.testing.v1 import AppTest
        path = ROOT / 'Main' / 'front end' / 'streamlit' / 'app.py'
        sys.path.insert(0, str(path.parent))
        response = MagicMock(status_code=200)
        response.json.return_value = {'answer': 'private-answer-sentinel'}
        session = MagicMock()
        session.__enter__.return_value = session
        session.post.return_value = response
        try:
            with patch('requests.Session', return_value=session):
                first = AppTest.from_file(str(path)).run()
                second = AppTest.from_file(str(path)).run()
                first.text_input[0].set_value('private-query-sentinel')
                first.button[0].click().run()
                self.assertEqual(len(first.session_state['history']), 1)
                self.assertEqual(second.session_state['history'], [])
                self.assertFalse(session.trust_env)
                first.button[1].click().run()
                self.assertEqual(first.session_state['history'], [])
                self.assertNotIn('latest_answer', first.session_state)
                self.assertEqual(first.text_input[0].value, '')
                self.assertEqual(second.session_state['history'], [])
        finally:
            sys.path.remove(str(path.parent))
