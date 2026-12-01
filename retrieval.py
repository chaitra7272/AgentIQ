"""Chunking and dense-embedding retrieval for the document scanner."""

import numpy as np
from google.genai import types

EMBED_MODEL = 'gemini-embedding-001'
CHUNK_WORDS = 220
STEP_WORDS = 180
EMBED_BATCH = 100     # keeps each embed_content request well under the API's per-call limit


def chunk_pages(pages):
    """Recursively split by paragraphs, sentences, then words, retaining page and overlap."""
    chunks = []
    for page_no, text in pages:
        text = ' '.join(text.split())
        if not text:
            continue
        units = []
        for para in text.split('  '):
            units.extend(para.split('. '))
        words = ' '.join(units).split()
        for start in range(0, len(words), STEP_WORDS):
            part = words[start:start + CHUNK_WORDS]
            if part:
                chunks.append((page_no, ' '.join(part)))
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
    scores = doc_matrix @ query_vec
    order = np.argsort(-scores)[:k]
    return [(int(i), float(scores[i])) for i in order]
