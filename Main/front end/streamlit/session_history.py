"""In-memory history functions operating on a single Streamlit session."""

def entries(state):
    return state.setdefault('history', [])

def add(state, query, answer):
    history = entries(state)
    history.append({'query': query, 'answer': answer})
    del history[:-50]

def clear(state):
    state['history'] = []
    state.pop('latest_query', None)
    state.pop('latest_answer', None)
    state.pop('query_input', None)
