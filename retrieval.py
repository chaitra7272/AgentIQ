"""Chunking and dense-embedding retrieval for the document scanner."""

import numpy as np
from google.genai import types

EMBED_MODEL = 'gemini-embedding-001'
CHUNK_WORDS = 220
STEP_WORDS = 180
OVERLAP_WORDS = CHUNK_WORDS - STEP_WORDS
SPLIT_SEPARATORS = ('\n\n', '\n', '. ', '? ', '! ', '; ', ', ', ' ')
EMBED_BATCH = 100     # keeps each embed_content request well under the API's per-call limit


def _recursive_split(text, max_words=STEP_WORDS, separators=SPLIT_SEPARATORS):
    """Recursively split oversized text, preferring paragraph/sentence boundaries."""
    text = text.strip()
    if not text:
        return []
    if len(text.split()) <= max_words:
        return [text]
    if not separators:
        words = text.split()
        return [' '.join(words[i:i + max_words]) for i in range(0, len(words), max_words)]

    separator, *remaining = separators
    units = text.split(separator)
    if len(units) == 1:
        return _recursive_split(text, max_words, remaining)

    # Greedily combine adjacent units while they fit, then recurse on any large unit.
    groups, current = [], ''
    for unit in units:
        candidate = f'{current}{separator if current else ""}{unit}'.strip()
        if current and len(candidate.split()) > max_words:
            groups.append(current)
            current = unit.strip()
        else:
            current = candidate
    if current:
        groups.append(current)

    result = []
    for group in groups:
        if len(group.split()) > max_words:
            result.extend(_recursive_split(group, max_words, remaining))
        elif group:
            result.append(group)
    return result


def chunk_pages(pages, chunk_words=CHUNK_WORDS, overlap_words=OVERLAP_WORDS):
    """Return page-tagged recursive chunks; overlap is configurable and bounded."""
    if chunk_words < 2 or overlap_words < 0 or overlap_words >= chunk_words:
        raise ValueError('Chunk size must be at least 2 words and overlap must be smaller than chunk size.')
    core_words = chunk_words - overlap_words
    chunks = []
    for page_no, text in pages:
        cores = _recursive_split(text, max_words=core_words)
        previous_words = []
        for core in cores:
            words = core.split()
            part = previous_words[-overlap_words:] + words if overlap_words else words
            chunks.append((page_no, ' '.join(part)))
            previous_words = words
    return chunks


def embed_texts(ai, texts, task_type):
    """Return L2-normalised vectors so a dot product equals cosine similarity."""
    vectors = []
    for i in range(0, len(texts), EMBED_BATCH):
        resp = ai.models.embed_content(
            model=EMBED_MODEL,
            contents=texts[i:i + EMBED_BATCH],
            config=types.EmbedContentConfig(task_type=task_type),
        )
        vectors += [e.values for e in resp.embeddings]
    m = np.asarray(vectors, dtype=np.float32)
    norms = np.linalg.norm(m, axis=1, keepdims=True)
    norms[norms == 0] = 1.0  # an all-zero embedding stays zero instead of dividing by zero
    return m / norms


def top_k(query_vec, doc_matrix, k=4):
    if k < 1:
        raise ValueError('k must be at least 1.')
    if doc_matrix.ndim != 2 or query_vec.ndim != 1 or doc_matrix.shape[1] != query_vec.shape[0]:
        raise ValueError('Query and document embedding dimensions do not match.')
    if doc_matrix.shape[0] == 0:
        return []
    scores = doc_matrix @ query_vec
    order = np.argsort(-scores)[:k]
    return [(int(i), float(scores[i])) for i in order]
