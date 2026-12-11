from flask import Flask, request, jsonify
import os
import logging
import threading
import time
from collections import deque
from werkzeug.exceptions import RequestEntityTooLarge
from werkzeug.serving import WSGIRequestHandler
import utils
from research_jobs import register_research

app = Flask(__name__)


def configured_top_k():
    """Use a bounded retrieval limit; invalid configuration uses the default."""
    try:
        return max(1, min(10, int(os.getenv("RAG_TOP_K", "3"))))
    except ValueError:
        return 3


app.config["RAG_TOP_K"] = configured_top_k()
MAX_QUERY_LENGTH = 2000
app.config['MAX_CONTENT_LENGTH'] = 8192
app.config['RATE_LIMIT'] = 10
_rate_lock = threading.Lock()
_request_times = deque()
_active_requests = threading.BoundedSemaphore(2)
logger = logging.getLogger(__name__)


class SafeRequestHandler(WSGIRequestHandler):
    """Avoid emitting request paths, query strings or headers to server logs."""
    def log_request(self, code='-', size='-'):
        logger.info('HTTP response status: %s', code)

    def log(self, kind, message, *args):
        logger.warning('HTTP server event')


@app.errorhandler(RequestEntityTooLarge)
def body_too_large(_error):
    return jsonify({'answer': 'Request too large'}), 413


@app.before_request
def reject_oversized_content_length():
    if request.content_length is not None and request.content_length > app.config['MAX_CONTENT_LENGTH']:
        return jsonify({'answer': 'Request too large'}), 413


def valid_query(text):
    return isinstance(text, str) and bool(text.strip()) and len(text) <= MAX_QUERY_LENGTH


def admit():
    with _rate_lock:
        now = time.monotonic()
        while _request_times and _request_times[0] <= now - 60:
            _request_times.popleft()
        if len(_request_times) >= app.config['RATE_LIMIT']:
            return 'Too many requests', 429
        if not _active_requests.acquire(blocking=False):
            return 'Service busy', 503
        _request_times.append(now)
    return None


def research_available():
    return (callable(app.config.get('RESEARCH_ENGINE_FACTORY')) or
            (os.getenv('RAG_ENABLE_LIVE_RESEARCH') == '1'
             and bool(os.getenv('RAG_GEMINI_MODEL', '').strip())
             and bool(getattr(utils, 'SERPER_API_KEY', None))
             and bool(getattr(utils, 'OPENAI_API_KEY', None))))


def make_engine():
    factory = app.config.get('RESEARCH_ENGINE_FACTORY')
    if callable(factory):
        return factory()
    from research_providers import make_live_engine
    return make_live_engine(utils)


register_research(app, admit, _active_requests.release, valid_query, make_engine, research_available)


@app.route('/query', methods=['POST'])
def query():
    data = request.get_json(silent=True)
    if not isinstance(data, dict) or not valid_query(data.get('query')):
        return jsonify({'answer': 'Invalid query'}), 400
    text = data['query'].strip()
    rejected = admit()
    if rejected:
        answer, code = rejected
        return jsonify({'answer': answer}), code

    try:
        articles = utils.search_articles(text)
        content, token_chunks = utils.concatenate_content(articles)
        if not content or not token_chunks:
            return jsonify({'answer': 'No usable content found'}), 404

        # Each token entry corresponds to the same-position stable source ID.
        document_ids = list(content)
        if len(document_ids) != len(token_chunks):
            raise ValueError('Document and token counts differ')
        sparse_results = utils.sparse_retrieval(text, token_chunks)
        dense_results = utils.dense_retrieval(text, token_chunks)
        ranked = utils.rerank_results(sparse_results, dense_results)
        top_k = max(1, min(10, int(app.config['RAG_TOP_K'])))
        selected = {}
        for index in ranked:
            index = int(index)
            if 0 <= index < len(document_ids):
                document_id = document_ids[index]
                selected[document_id] = content[document_id]
                if len(selected) >= top_k:
                    break
        if not selected:
            return jsonify({'answer': 'No usable content found'}), 404
        return jsonify({'answer': utils.generate_answer(selected, text)})
    except Exception:
        logger.warning('Query processing failed')
        return jsonify({'answer': 'An error occurred'}), 500
    finally:
        _active_requests.release()


if __name__ == '__main__':
    app.run(host='127.0.0.1', port=5004, debug=False, request_handler=SafeRequestHandler)
