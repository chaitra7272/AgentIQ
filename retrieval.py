"""Chunking and dense-embedding retrieval for the document scanner."""

import numpy as np
from google.genai import types

EMBED_MODEL = 'gemini-embedding-001'
CHUNK_WORDS = 220
STEP_WORDS = 180      # 40-word overlap so a sentence cut at one boundary is whole in the next chunk
EMBED_BATCH = 100     # keeps each embed_content request well under the API's per-call limit


def chunk_pages(pages):
    """pages: iterable of (page_number, text). Returns (page_number, chunk_text) pairs."""
    chunks = []
    for page_no, text in pages:
        words = text.split()
        for start in range(0, len(words), STEP_WORDS):
            chunks.append((page_no, ' '.join(words[start:start + CHUNK_WORDS])))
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
