"""Persist document and query embeddings in one local SQLite file."""

import hashlib
import json
import os
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone

import numpy as np

DB_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'store', 'agentiq.sqlite')

SCHEMA = """
CREATE TABLE IF NOT EXISTS documents (
    doc_hash TEXT PRIMARY KEY,
    name TEXT,
    chunks TEXT,
    dim INTEGER,
    vectors BLOB
);
CREATE TABLE IF NOT EXISTS queries (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at TEXT,
    doc_hash TEXT,
    question TEXT,
    dim INTEGER,
    query_vector BLOB,
    hits TEXT
);
"""


@contextmanager
def _db():
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
    con = sqlite3.connect(DB_PATH)
    try:
        con.executescript(SCHEMA)
        yield con
        con.commit()
    finally:
        con.close()


def doc_hash(data):
    # Hashing the bytes means the same PDF is embedded once, whatever its file name.
    return hashlib.sha256(data).hexdigest()


def load_document(h):
    """Return (chunks, matrix) for a stored document, or None if it was never stored."""
    with _db() as con:
        row = con.execute('SELECT chunks, dim, vectors FROM documents WHERE doc_hash=?', (h,)).fetchone()
    if row is None:
        return None
    chunks = [tuple(c) for c in json.loads(row[0])]
    matrix = np.frombuffer(row[2], dtype=np.float32).reshape(len(chunks), row[1])
    return chunks, matrix


def save_document(h, name, chunks, matrix):
    matrix = np.ascontiguousarray(matrix, dtype=np.float32)
    with _db() as con:
        con.execute(
            'INSERT OR REPLACE INTO documents (doc_hash, name, chunks, dim, vectors) VALUES (?, ?, ?, ?, ?)',
            (h, name, json.dumps(chunks), matrix.shape[1], matrix.tobytes()),
        )


def save_query(h, question, query_vec, hits):
    """hits: list of {'page': int, 'score': float} in ranked order."""
    vec = np.ascontiguousarray(query_vec, dtype=np.float32)
    with _db() as con:
        con.execute(
            'INSERT INTO queries (created_at, doc_hash, question, dim, query_vector, hits) VALUES (?, ?, ?, ?, ?, ?)',
            (datetime.now(timezone.utc).isoformat(timespec='seconds'), h, question,
             vec.shape[0], vec.tobytes(), json.dumps(hits)),
        )
