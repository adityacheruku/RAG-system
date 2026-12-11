import os
import json
import queue
import threading
import time
from pathlib import Path
from urllib.parse import urljoin

# Disable third-party Hub telemetry/implicit token probing before importing ML libs.
os.environ['HF_HUB_DISABLE_TELEMETRY'] = '1'
os.environ['DISABLE_TELEMETRY'] = '1'
os.environ['DO_NOT_TRACK'] = '1'
os.environ['HF_HUB_DISABLE_IMPLICIT_TOKEN'] = '1'
os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')

import requests
import safe_http
from bs4 import BeautifulSoup
from sklearn.feature_extraction.text import TfidfVectorizer
from sentence_transformers import util
from model_policy import load_verified_model
import numpy as np
from dotenv import load_dotenv
import google.generativeai as genai

load_dotenv(Path(__file__).resolve().parent / ".env")

# Load API keys from environment variables
SERPER_API_KEY = os.getenv('SERPER_API_KEY')
OPENAI_API_KEY = os.getenv('GOOGLE_API_KEY')
genai.configure(api_key=OPENAI_API_KEY)

model = load_verified_model(os.getenv('RAG_MODEL_DIR', '').strip())

_provider_slots = threading.BoundedSemaphore(2)
_encoder_lock = threading.Lock()


def bounded_provider_call(operation, timeout):
    """Limit wait time and the number of abandoned provider workers."""
    if not _provider_slots.acquire(blocking=False):
        raise RuntimeError('Provider capacity exhausted')
    result = queue.Queue(maxsize=1)
    def run():
        try:
            result.put((True, operation()))
        except Exception:
            result.put((False, None))
        finally:
            _provider_slots.release()
    try:
        threading.Thread(target=run, daemon=True).start()
    except Exception:
        _provider_slots.release()
        raise
    try:
        ok, value = result.get(timeout=timeout)
    except queue.Empty as exc:
        raise TimeoutError('Provider deadline exceeded') from exc
    if not ok:
        raise RuntimeError('Provider request failed')
    return value

def search_articles(query, deadline=None):
    """
    Searches for articles related to the query using Serper API.
    Returns a list of dictionaries containing article URLs, headings, and text.
    """
    params = {
        "engine": "google",
        "q": query,
        "api_key": SERPER_API_KEY,
        "output": "json",
    }

    params['source'] = 'python'
    def retrieve():
        # The search endpoint is fixed. Disable ambient proxies and redirects;
        # never print the URL, parameters, headers or provider exception.
        with requests.Session() as session:
            session.trust_env = False
            with session.get('https://serpapi.com/search', params=params,
                             timeout=(3, 10), stream=True, allow_redirects=False,
                             headers={'Accept-Encoding': 'identity'}) as response:
                if response.status_code != 200:
                    raise ValueError('Search provider failed')
                encoding = response.headers.get('Content-Encoding', '')
                if encoding and encoding.lower().strip() != 'identity':
                    raise ValueError('Unsupported search response encoding')
                data = bytearray()
                for chunk in response.iter_content(16384):
                    data.extend(chunk)
                    if len(data) > 1_000_000:
                        raise ValueError('Search response too large')
                return json.loads(data)
    remaining = 15 if deadline is None else min(15, deadline - time.monotonic())
    if remaining <= 0:
        raise TimeoutError('Search deadline exceeded')
    results = bounded_provider_call(retrieve, remaining)
    if not isinstance(results, dict) or results.get("error"):
        raise ValueError("Search provider failed")
    articles = results.get("organic_results", [])
    return articles if isinstance(articles, list) else []

def fetch_article_content(url):
    """
    Fetches the article content, extracting headings and text.
    """
    try:
        body = safe_http.fetch(url)
        if body:
            soup = BeautifulSoup(body, 'html.parser')

            # Remove unwanted sections (ads, sponsored)
            unwanted_classes = ['ad', 'sponsored', 'promo', 'advertisement']
            for unwanted in unwanted_classes:
                for tag in soup.find_all(class_=unwanted):
                    tag.decompose()

            # Extract headings and content
            pieces = []
            size = 0
            heading = soup.find('title')
            tokenized_text = []
            for x in soup.find_all(['h1', 'h2', 'h3','p']):
                text = x.get_text(' ', strip=True)
                if text:
                    text = text[:20000 - size]
                    pieces.append(text)
                    size += len(text) + 1
                if size >= 20000:
                    break
            content = ' '.join(pieces)

            tokens = content.split()
            tokenized_text.extend(tokens)

            article = {
                "title": heading.get_text(strip=True)[:500] if heading else "",
                "content": content
            }
            return article, tokenized_text
        else:
            return None, []
    except Exception:
        return None, []

def concatenate_content(articles):
    """Return source-ID keyed articles and parallel token lists for ranking."""
    full_text = {}
    token_chunks = []
    if not isinstance(articles, list):
        return full_text, token_chunks
    for source_id, article in enumerate(articles[:10], start=1):
        if not isinstance(article, dict):
            continue
        link = article.get("link")
        redirect = article.get("redirect_link")
        article_content, tokens = None, []
        try:
            if isinstance(link, str) and link:
                article_content, tokens = fetch_article_content(link)
            if article_content is None and isinstance(redirect, str) and redirect:
                body = safe_http.fetch(redirect)
                if body:
                    anchor = BeautifulSoup(body, "html.parser").find("a", href=True)
                    if anchor:
                        article_content, tokens = fetch_article_content(urljoin(redirect, anchor["href"]))
        except Exception:
            # An individual failed source should not abort the entire query.
            continue
        if (isinstance(article_content, dict)
                and isinstance(article_content.get("content"), str)
                and article_content["content"].strip()
                and isinstance(tokens, list) and tokens):
            full_text[source_id] = article_content
            token_chunks.append(tokens)
    return full_text, token_chunks


def sparse_retrieval(query, token_chunks):
    """
    Sparse retrieval using TF-IDF.
    """
    documents = [' '.join(tokens) for tokens in token_chunks]
    vectorizer = TfidfVectorizer()
    try:
        tfidf_matrix = vectorizer.fit_transform(documents)
    except ValueError as exc:
        if "empty vocabulary" in str(exc).lower():
            return np.array([], dtype=int)
        raise
    query_vector = vectorizer.transform([query])
    cosine_similarities = np.dot(query_vector, tfidf_matrix.T).toarray().flatten()
    sparse_results = np.argsort(-cosine_similarities)  # Sort in descending order
    return sparse_results

def dense_retrieval(query, token_chunks):
    """
    Dense retrieval using SentenceTransformer embeddings.
    """
    if not token_chunks:
        return np.array([], dtype=int)
    if not _encoder_lock.acquire(timeout=15):
        raise TimeoutError('Local encoder busy')
    try:
        document_embeddings = [model.encode(' '.join(tokens), convert_to_tensor=True) for tokens in token_chunks]
        query_embedding = model.encode(query, convert_to_tensor=True)
    finally:
        _encoder_lock.release()
    similarities = [util.pytorch_cos_sim(query_embedding, doc_embedding)[0][0].item() for doc_embedding in document_embeddings]
    dense_results = np.argsort(-np.array(similarities))  # Sort in descending order
    return dense_results

def rerank_results(sparse_results, dense_results):
    """
    Combines and re-ranks sparse and dense results by summing their ranks.
    """
    combined_scores = {}
    
    # Assign scores based on ranks
    for rank, idx in enumerate(sparse_results):
        if idx not in combined_scores:
            combined_scores[idx] = 0
        combined_scores[idx] += rank
    
    for rank, idx in enumerate(dense_results):
        if idx not in combined_scores:
            combined_scores[idx] = 0
        combined_scores[idx] += rank
    
    # Sort by combined scores
    sorted_indices = sorted(combined_scores, key=combined_scores.get)
    return sorted_indices

def generate_answer(content, query):
    """
    Generates an answer from the concatenated content using GPT-4.
    The content and the user's query are used to generate a contextual answer.
    """
    fin_query = ''
    for ele in content:
        fin_query += (content[ele]['title'] + '\n' + content[ele]['content'] + '\n')
    input_query = f"Based on the following content retrieved from the web pages, answer the query with accurate and orignal content as per the retrived information '{query}': {fin_query}"
    model = genai.GenerativeModel("gemini-1.5-flash")
    response = bounded_provider_call(
        lambda: model.generate_content(input_query, request_options={"timeout": 30}), 35
    )
    # Implement OpenAI call logic and get back the response
    return response.text


