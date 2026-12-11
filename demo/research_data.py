"""Synthetic offline demo fixtures for RAG Research 2.1.

Supports Quick, Deep, Conflict, Partial, Insufficient, Slow/Cancel, and Simulated Failure
states strictly in local synthetic memory with zero network or model calls.
"""
import re
import time

from research_engine import ResearchEngine
from safe_http import FetchedPage
from sklearn.feature_extraction.text import TfidfVectorizer

RESEARCH_PAGES = {
    'https://guide.example/rag': (
        'Synthetic research guide',
        'Retrieval-augmented generation (RAG) retrieves relevant information before producing an answer. '
        'The selected evidence provides context for generation.'),
    'https://methods.example/hybrid': (
        'Synthetic retrieval methods',
        'TF-IDF retrieves passages using term frequency and inverse document frequency. '
        'Dense retrieval uses embeddings to compare semantic similarity. '
        'Hybrid retrieval combines lexical and semantic rankings.'),
    'https://evaluation.example/evidence': (
        'Synthetic evidence evaluation',
        'Citation validation checks that the cited passage exists and contains the quoted text. '
        'Human review is needed to determine whether evidence supports a generated claim.'),
    'https://lab.example/bulletin-alpha': (
        'Synthetic Lab Bulletin Alpha',
        'Lab bulletin Alpha reports Alder peak output at 420 kPa under standard load.'),
    'https://field.example/audit-beta': (
        'Synthetic Field Audit Beta',
        'Field audit Beta measures Alder peak output at 380 kPa under standard load.'),
}


def demo_words(value):
    return set(re.findall(r'\b\w+\b', value.lower())) - {
        'what', 'is', 'the', 'a', 'an', 'and', 'of', 'how', 'does', 'compare', 'to', 'in', 'under'
    }


def research_search(query, _deadline):
    qlow = query.casefold()
    if 'fail demo' in qlow or 'error demo' in qlow:
        raise RuntimeError('Simulated synthetic search failure')
    if 'slow demo' in qlow or 'cancel demo' in qlow:
        time.sleep(1.5)
        return [{'link': 'https://guide.example/rag'}, {'link': 'https://methods.example/hybrid'}]
    if 'partial demo' in qlow:
        return [{'link': 'https://guide.example/rag'}, {'link': 'https://missing.example/unavailable'}]
    if 'conflict' in qlow or 'peak output' in qlow:
        return [{'link': 'https://lab.example/bulletin-alpha'}, {'link': 'https://field.example/audit-beta'}]
    words = demo_words(query)
    hits = sorted(RESEARCH_PAGES, key=lambda url: -len(words & demo_words(' '.join(RESEARCH_PAGES[url]))))
    return [{'link': url} for url in hits if words & demo_words(' '.join(RESEARCH_PAGES[url]))]


def research_fetch(url, _deadline):
    if url.endswith('/unavailable'):
        raise TimeoutError('Simulated synthetic fetch timeout')
    if url == 'https://methods.example/hybrid':
        time.sleep(0.05)
    title, content = RESEARCH_PAGES[url]
    return FetchedPage(f'<html><title>{title}</title><article><p>{content}</p></article></html>'.encode(), url)


def research_embed(texts):
    return TfidfVectorizer().fit_transform(texts).toarray()


def research_generate(query, passages, _deadline, _correction):
    words = demo_words(query)
    claims = []
    for passage in passages:
        for sentence in re.split(r'(?<=[.!?])\s+', passage.text):
            if 12 <= len(sentence) <= 500 and (words & demo_words(sentence) or 'alder' in sentence.casefold()):
                claims.append({'text': sentence, 'citations': [{'passage_id': passage.id, 'quote': sentence}]})
                break
        if len(claims) == 4:
            break
    return {'status': 'answered' if claims else 'insufficient', 'claims': claims}


def make_demo_engine():
    return ResearchEngine(
        research_search, research_fetch, research_embed, research_generate,
        token_count=lambda text: max(1, len(re.findall(r'\w+|[^\w\s]', text))), synthetic=True)
