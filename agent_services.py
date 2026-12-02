"""Small Gemini-facing workflows kept separate for offline testing."""

import json

from google.genai import types

from cleaning import sanitize_plan


def suggest_cleaning_plan(ai, model, profile):
    prompt = (
        'Choose a conservative cleaning plan for this dataset profile. Return JSON only. '
        'Never invent values. Allowed keys: drop_duplicates (boolean), '
        'trim_whitespace (boolean), drop_empty_rows (boolean), numeric_fill (mean, median, or none), '
        'categorical_fill (mode or none). Column-specific fill choices are reviewed by the user. Profile: '
        + json.dumps(profile, default=str)
    )
    response = ai.models.generate_content(
        model=model,
        contents=prompt,
        config=types.GenerateContentConfig(response_mime_type='application/json'),
    )
    try:
        return sanitize_plan(json.loads(response.text))
    except (TypeError, json.JSONDecodeError) as exc:
        raise ValueError('Gemini returned an invalid cleaning plan. Retry the suggestion.') from exc
