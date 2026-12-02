"""File routing and early validation for supported AgentIQ uploads."""

import io
import os

import pandas as pd
import pymupdf
from PIL import Image, UnidentifiedImageError

LIMITS = {
    'csv': 25 * 1024 * 1024,
    'xlsx': 25 * 1024 * 1024,
    'pdf': 50 * 1024 * 1024,
    'png': 10 * 1024 * 1024,
    'jpg': 10 * 1024 * 1024,
    'jpeg': 10 * 1024 * 1024,
    'webp': 10 * 1024 * 1024,
    'wav': 25 * 1024 * 1024,
    'mp3': 25 * 1024 * 1024,
    'mp4': 25 * 1024 * 1024,
}
MIME_TYPES = {
    'png': 'image/png', 'jpg': 'image/jpeg', 'jpeg': 'image/jpeg',
    'webp': 'image/webp', 'wav': 'audio/wav', 'mp3': 'audio/mpeg',
    'mp4': 'video/mp4', 'xlsx': 'application/vnd.openxmlformats-officedocument.spreadsheetml.sheet',
}


def file_route(filename):
    ext = os.path.splitext(filename)[1].lower().lstrip('.')
    if ext not in LIMITS:
        raise ValueError(f'Unsupported file type: .{ext or "(none)"}')
    if ext in ('csv', 'xlsx'):
        return 'csv'
    if ext == 'pdf':
        return 'pdf'
    return 'media'


def validate_upload(filename, data):
    """Validate size and basic format, returning (route, extension, MIME type)."""
    route = file_route(filename)
    ext = os.path.splitext(filename)[1].lower().lstrip('.')
    if not data:
        raise ValueError('The uploaded file is empty.')
    limit = LIMITS[ext]
    if len(data) > limit:
        raise ValueError(f'File exceeds the {limit // (1024 * 1024)} MB limit for .{ext} files.')

    if ext == 'csv':
        try:
            text = data.decode('utf-8-sig')
            if not text.strip():
                raise ValueError('The CSV file contains no data.')
            pd.read_csv(io.StringIO(text), nrows=5)
        except UnicodeDecodeError as exc:
            raise ValueError('CSV must be UTF-8 encoded.') from exc
        except pd.errors.EmptyDataError as exc:
            raise ValueError('The CSV file contains no tabular data.') from exc
        except pd.errors.ParserError as exc:
            raise ValueError(f'Could not parse CSV: {exc}') from exc
    elif ext == 'xlsx':
        try:
            with pd.ExcelFile(io.BytesIO(data), engine='openpyxl') as workbook:
                if not workbook.sheet_names:
                    raise ValueError('The Excel workbook has no worksheets.')
                preview = pd.read_excel(workbook, sheet_name=0, nrows=5)
                if preview.empty or len(preview.columns) == 0:
                    raise ValueError('The first worksheet has no tabular data.')
        except ValueError:
            raise
        except Exception as exc:
            raise ValueError(f'Could not read Excel workbook: {exc}') from exc
    elif ext == 'pdf':
        if not data.startswith(b'%PDF-'):
            raise ValueError('The file extension is PDF, but the file header is invalid.')
        try:
            with pymupdf.open(stream=data, filetype='pdf') as doc:
                if doc.is_encrypted:
                    raise ValueError('Encrypted PDFs are not supported.')
                if doc.page_count < 1:
                    raise ValueError('The PDF contains no pages.')
        except ValueError:
            raise
        except Exception as exc:
            raise ValueError(f'Could not open PDF: {exc}') from exc
    elif ext in ('png', 'jpg', 'jpeg', 'webp'):
        expected = {'png': 'PNG', 'jpg': 'JPEG', 'jpeg': 'JPEG', 'webp': 'WEBP'}[ext]
        try:
            with Image.open(io.BytesIO(data)) as image:
                if image.format != expected:
                    raise ValueError(f'File content is {image.format}, but the extension is .{ext}.')
                image.verify()
        except (UnidentifiedImageError, OSError) as exc:
            raise ValueError('Image data is unreadable or does not match its file extension.') from exc
    elif ext == 'wav' and not (data.startswith(b'RIFF') and data[8:12] == b'WAVE'):
        raise ValueError('The WAV file header is invalid.')
    elif ext == 'mp3' and not (data.startswith(b'ID3') or (len(data) > 1 and data[0] == 0xFF and data[1] & 0xE0 == 0xE0)):
        raise ValueError('The MP3 file header is invalid.')
    elif ext == 'mp4' and (len(data) < 12 or data[4:8] != b'ftyp'):
        raise ValueError('The MP4 file header is invalid.')
    default_mime = 'text/csv' if ext == 'csv' else 'application/pdf'
    return route, ext, MIME_TYPES.get(ext, default_mime)
