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
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pymupdf
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import store  # noqa: E402
from cleaning import clean_frame, sanitize_plan  # noqa: E402
from media import prepare_image  # noqa: E402
from retrieval import chunk_pages, top_k  # noqa: E402
from uploads import file_route, validate_upload  # noqa: E402
from agent_services import suggest_cleaning_plan  # noqa: E402
from change_report import build_change_report_pdf  # noqa: E402


class CleaningTests(unittest.TestCase):
    def test_cleaning_demo_workbook_exercises_documented_changes(self):
        path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                            'samples', 'cleaning_demo.xlsx')
        frame = pd.read_excel(path, sheet_name=0, engine='openpyxl')
        plan = {
            'trim_whitespace': True, 'drop_empty_rows': True, 'drop_duplicates': True,
            'numeric_fill_by_column': {
                'age': 'median', 'monthly_spend_text': 'mean', 'assessment_score': 'median',
            },
            'categorical_fill_by_column': {'program': 'mode'},
        }
        cleaned, report = clean_frame(frame, plan)
        self.assertEqual((len(frame), len(cleaned)), (15, 13))
        self.assertIn('monthly_spend_text', report['converted'])
        self.assertEqual(report['imputation_methods']['monthly_spend_text']['method'], 'mean')
        self.assertEqual(report['imputation_methods']['age']['method'], 'median')
        self.assertEqual(report['imputation_methods']['program']['method'], 'mode')
        self.assertEqual(report['trimmed_by_column']['student_name'], 1)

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

    def test_mean_median_mode_and_dtype_conversion(self):
        frame = pd.DataFrame({
            'mean_text': ['10', '20', None, '30', '40'],
            'median_value': [10.0, 30.0, np.nan, 50.0, 70.0],
            'category': ['Data', 'Data', 'Data', None, 'AI'],
        })
        plan = {
            'numeric_fill_by_column': {'mean_text': 'mean', 'median_value': 'median'},
            'categorical_fill_by_column': {'category': 'mode'},
        }
        out, report = clean_frame(frame, plan)
        self.assertEqual(float(out['mean_text'].iloc[2]), 25.0)
        self.assertEqual(float(out['median_value'].iloc[2]), 40.0)
        self.assertEqual(out['category'].iloc[3], 'Data')
        self.assertIn('mean_text', report['converted'])
        self.assertEqual(report['imputation_methods']['mean_text']['method'], 'mean')
        self.assertEqual(report['imputation_methods']['median_value']['method'], 'median')
        self.assertEqual(report['imputation_methods']['category']['method'], 'mode')

    def test_change_report_is_pdf(self):
        before = pd.DataFrame({'old': ['1', None]})
        after = pd.DataFrame({'old': [1.0, 1.0]})
        details = {
            'converted_dtypes': {'old': {'before': 'object', 'after': 'float64'}},
            'imputation_methods': {'old': {'method': 'mean', 'count': 1, 'value': 1.0}},
        }
        self.assertTrue(build_change_report_pdf('demo.csv', before, after, details).startswith(b'%PDF-'))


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

    def test_top_k_rejects_bad_dimensions(self):
        with self.assertRaisesRegex(ValueError, 'dimensions do not match'):
            top_k(np.ones(2, dtype=np.float32), np.eye(3, dtype=np.float32))

    def test_chunk_settings_control_size_and_overlap(self):
        words = ' '.join(f't{i}' for i in range(240))
        chunks = chunk_pages([(1, words)], chunk_words=100, overlap_words=20)
        self.assertTrue(all(len(text.split()) <= 100 for _, text in chunks))
        self.assertEqual(chunks[0][1].split()[-20:], chunks[1][1].split()[:20])
        with self.assertRaises(ValueError):
            chunk_pages([(1, words)], chunk_words=20, overlap_words=20)


class UploadTests(unittest.TestCase):
    def test_file_router_and_valid_csv(self):
        self.assertEqual(file_route('records.CSV'), 'csv')
        self.assertEqual(validate_upload('records.csv', b'name,count\nAsha,2\n')[0], 'csv')

    def test_rejects_empty_unsupported_and_malformed_csv(self):
        for filename, data in [('a.pdf', b''), ('a.exe', b'x'), ('a.csv', b'\xff\xfe')]:
            with self.subTest(filename=filename), self.assertRaises(ValueError):
                validate_upload(filename, data)

    def test_rejects_invalid_pdf_and_media_headers(self):
        for filename, data in [('bad.pdf', b'%PDF-not really'), ('bad.mp4', b'not a video')]:
            with self.subTest(filename=filename), self.assertRaises(ValueError):
                validate_upload(filename, data)

    def test_accepts_real_pdf_and_checks_image_extension(self):
        pdf = pymupdf.open()
        pdf.new_page()
        raw_pdf = pdf.tobytes()
        pdf.close()
        self.assertEqual(validate_upload('one.pdf', raw_pdf)[0], 'pdf')
        image = io.BytesIO()
        Image.new('RGB', (4, 4)).save(image, format='PNG')
        self.assertEqual(validate_upload('one.png', image.getvalue())[2], 'image/png')
        with self.assertRaisesRegex(ValueError, 'extension is .jpg'):
            validate_upload('wrong.jpg', image.getvalue())

    def test_accepts_cleaning_demo_excel_workbook(self):
        path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'samples', 'cleaning_demo.xlsx')
        with open(path, 'rb') as source:
            route, ext, _ = validate_upload('cleaning_demo.xlsx', source.read())
        self.assertEqual((route, ext), ('csv', 'xlsx'))


class GeminiServiceTests(unittest.TestCase):
    def test_cleaning_plan_is_sanitized(self):
        ai = Mock()
        ai.models.generate_content.return_value.text = '{"drop_duplicates": false, "trim_whitespace": true, "extra": true}'
        plan = suggest_cleaning_plan(ai, 'mock-model', {'rows': 2})
        self.assertEqual(plan, {
            'trim_whitespace': True, 'drop_empty_rows': True, 'drop_duplicates': False,
            'numeric_fill': 'median', 'categorical_fill': 'mode',
            'numeric_fill_by_column': {}, 'categorical_fill_by_column': {},
        })
        ai.models.generate_content.assert_called_once()

    def test_gemini_error_propagates_for_route_ui_to_display(self):
        ai = Mock()
        ai.models.generate_content.side_effect = RuntimeError('mock API unavailable')
        with self.assertRaisesRegex(RuntimeError, 'mock API unavailable'):
            suggest_cleaning_plan(ai, 'mock-model', {'rows': 2})

    def test_invalid_gemini_json_has_actionable_error(self):
        ai = Mock()
        ai.models.generate_content.return_value.text = 'not json'
        with self.assertRaisesRegex(ValueError, 'invalid cleaning plan'):
            suggest_cleaning_plan(ai, 'mock-model', {'rows': 2})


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
