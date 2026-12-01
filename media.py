"""Image preparation before the Gemini call: bounded size, upright orientation, no EXIF metadata."""

import io

import numpy as np
from PIL import Image, ImageOps

MAX_UPLOAD_BYTES = 10 * 1024 * 1024
MAX_SIDE_PX = 1536            # Gemini downsamples larger images itself, so this only saves upload bytes
MIN_SHARPNESS = 100.0         # variance of a Laplacian response on a 0-255 scale; a heuristic cut-off
DARK_BELOW, BRIGHT_ABOVE = 40, 215  # mean grey level bounds; heuristic


def prepare_image(data):
    """Return (jpeg_bytes, mime_type, warnings). Raises ValueError for oversized or unreadable input."""
    if len(data) > MAX_UPLOAD_BYTES:
        raise ValueError('Image is larger than 10 MB. Upload a smaller file.')
    try:
        img = Image.open(io.BytesIO(data))
        img.load()
    except Exception as exc:
        raise ValueError(f'Could not read the image: {exc}') from exc

    # Applies the EXIF rotation tag; saving below without exif= drops all metadata, including GPS.
    img = ImageOps.exif_transpose(img).convert('RGB')

    gray = np.asarray(img.convert('L'), dtype=np.float32)
    warnings = []
    if gray.mean() < DARK_BELOW:
        warnings.append('The image is very dark. Answers may be less reliable.')
    elif gray.mean() > BRIGHT_ABOVE:
        warnings.append('The image is very bright. Details may be washed out.')
    lap = (4 * gray[1:-1, 1:-1] - gray[:-2, 1:-1] - gray[2:, 1:-1]
           - gray[1:-1, :-2] - gray[1:-1, 2:])
    if lap.var() < MIN_SHARPNESS:
        warnings.append('The image looks blurry. Answers may be less reliable.')

    if max(img.size) > MAX_SIDE_PX:
        img.thumbnail((MAX_SIDE_PX, MAX_SIDE_PX), Image.LANCZOS)

    out = io.BytesIO()
    img.save(out, format='JPEG', quality=90)
    return out.getvalue(), 'image/jpeg', warnings
