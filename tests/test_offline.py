"""Offline checks for cleaning, chunking, retrieval maths, storage and image preparation.

Run from the AgentIQ folder: python -m unittest tests.test_offline -v
No Gemini key is needed.
"""
import io
import os
import sqlite3
import sys
import tempfile
import unittest

import numpy as np
import pandas as pd
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import store  # noqa: E402
from cleaning import clean_frame, sanitize_plan  # noqa: E402
from media import prepare_image  # noqa: E402
from retrieval import chunk_pages, top_k  # noqa: E402


class CleaningTests(unittest.TestCase):
    def test_trim_convert_dedupe(self):
        df = pd.DataFrame({'name': ['  Asha ', 'Ravi', None, 'Ravi', None],
                           'amount': ['1,200', '950', None, '950', '50000'],
                           'score': [1.0, 2.0, np.nan, 2.0, 3.0]})
        out, rep = clean_frame(df, {'trim_whitespace': True, 'drop_empty_rows': True, 'drop_duplicates': True})
        self.assertEqual(out['name'].iloc[0], 'Asha')
        self.assertIn('amount', rep['converted'])
        self.assertEqual(int(out['score'].isna().sum()), 0)

    def test_fully_blank_row_is_not_filled(self):
        df = pd.DataFrame({'id': [1.0, 2.0, np.nan], 'score': [10.0, 20.0, np.nan]})
        out, _ = clean_frame(df, {'drop_empty_rows': False})
        self.assertTrue(out.iloc[-1].isna().all())

    def test_plan_is_sanitised(self):
        self.assertTrue(sanitize_plan(['bad'])['drop_duplicates'])
        self.assertTrue(sanitize_plan({'drop_duplicates': 'yes'})['drop_duplicates'])
        self.assertFalse(sanitize_plan({})['trim_whitespace'])


class RetrievalTests(unittest.TestCase):
    def test_chunking_overlap(self):
        chunks = chunk_pages([(1, ' '.join(f'w{i}' for i in range(500))), (2, '')])
        self.assertEqual([len(t.split()) for _, t in chunks], [180, 220, 180])
        self.assertEqual(chunks[0][1].split()[-40:], chunks[1][1].split()[:40])
        self.assertTrue(all(p == 1 for p, _ in chunks))

    def test_recursive_chunking_prefers_paragraph_boundaries(self):
        paragraph = ' '.join(f'a{i}' for i in range(170))
        second = ' '.join(f'b{i}' for i in range(170))
        chunks = chunk_pages([(3, paragraph + '\n\n' + second)])
        self.assertEqual(len(chunks), 2)
        self.assertTrue(chunks[0][1].startswith('a0'))
        self.assertIn('b0', chunks[1][1])

    def test_top_k_ranks_by_cosine(self):
        m = np.eye(3, dtype=np.float32)
        self.assertEqual(top_k(np.array([0, 1, 0], dtype=np.float32), m, 2)[0][0], 1)


class StoreTests(unittest.TestCase):
    def setUp(self):
        self._old = store.DB_PATH
        store.DB_PATH = os.path.join(tempfile.mkdtemp(), 'test.sqlite')

    def tearDown(self):
        store.DB_PATH = self._old

    def test_document_and_query_round_trip(self):
        h = store.doc_hash(b'%PDF-test')
        self.assertIsNone(store.load_document(h))
        chunks = [(1, 'alpha beta'), (2, 'gamma')]
        m = np.random.default_rng(0).random((2, 3072)).astype(np.float32)
        store.save_document(h, 'a.pdf', chunks, m)
        c2, m2 = store.load_document(h)
        self.assertEqual(c2, chunks)
        self.assertTrue(np.array_equal(m, m2))
        store.save_query(h, 'what is alpha?', m[0], [{'page': 1, 'score': 0.9}])
        row = sqlite3.connect(store.DB_PATH).execute('SELECT question, dim FROM queries').fetchone()
        self.assertEqual(row, ('what is alpha?', 3072))


class ImageTests(unittest.TestCase):
    def test_resize_and_metadata_free_jpeg(self):
        buf = io.BytesIO()
        Image.new('RGB', (3000, 2000), (120, 130, 140)).save(buf, format='PNG')
        data, mime, _ = prepare_image(buf.getvalue())
        self.assertEqual(mime, 'image/jpeg')
        self.assertLessEqual(Image.open(io.BytesIO(data)).size[0], 1536)

    def test_unreadable_image_raises_value_error(self):
        with self.assertRaises(ValueError):
            prepare_image(b'not an image')


if __name__ == '__main__':
    unittest.main()
