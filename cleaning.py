"""Deterministic cleaning. The LLM may only switch the three options on or off; it never supplies values."""

import pandas as pd

DEFAULTS = {'trim_whitespace': False, 'drop_empty_rows': True, 'drop_duplicates': True}
NUMERIC_PARSE_SHARE = 0.9  # a text column becomes numeric only if this share of its values parses
IQR_FENCE = 1.5            # Tukey fence; outliers are reported, never removed


def sanitize_plan(raw):
    # Off-by-default for trim keeps the original behaviour when the model omits the key.
    if not isinstance(raw, dict):
        raw = {}
    return {k: raw[k] if isinstance(raw.get(k), bool) else default for k, default in DEFAULTS.items()}


def _trim(df):
    text_cols = df.select_dtypes(include=['object', 'string']).columns
    out = df.copy()
    for col in text_cols:
        out[col] = out[col].map(lambda x: x.strip() if isinstance(x, str) else x)
    out = out.replace(r'^\s*$', pd.NA, regex=True)
    return out, len(text_cols)


def _numeric_text_columns(df):
    out, converted = df.copy(), []
    for col in df.select_dtypes(include=['object', 'string']).columns:
        s = df[col].dropna().astype('string').str.replace(',', '', regex=False)
        if s.empty:
            continue
        parsed = pd.to_numeric(s, errors='coerce')
        if parsed.notna().mean() >= NUMERIC_PARSE_SHARE:
            out[col] = pd.to_numeric(df[col].astype('string').str.replace(',', '', regex=False), errors='coerce')
            converted.append(col)
    return out, converted


def _impute_numeric(df):
    # A fully blank row is kept only if the plan says so; filling it would invent a whole record.
    has_any_value = df.notna().any(axis=1)
    out, filled = df.copy(), {}
    for col in df.select_dtypes(include='number').columns:
        target = out[col].isna() & has_any_value
        missing = int(target.sum())
        if missing and out[col].notna().any():
            out.loc[target, col] = out[col].median()
            filled[col] = missing
    return out, filled


def _iqr_outliers(df):
    counts = {}
    for col in df.select_dtypes(include='number').columns:
        s = df[col].dropna()
        if len(s) < 4:
            continue
        q1, q3 = s.quantile(0.25), s.quantile(0.75)
        spread = q3 - q1
        n = int(((s < q1 - IQR_FENCE * spread) | (s > q3 + IQR_FENCE * spread)).sum())
        if n:
            counts[col] = n
    return counts


def clean_frame(df, raw_plan):
    plan = sanitize_plan(raw_plan)
    steps = []
    out = df.copy()

    if plan['trim_whitespace']:
        out, n_text = _trim(out)
        steps.append(f'Trimmed spaces in {n_text} text column(s)')

    before = len(out)
    if plan['drop_empty_rows']:
        out = out.dropna(how='all')
        steps.append(f'Removed {before - len(out)} empty row(s)')

    before = len(out)
    if plan['drop_duplicates']:
        out = out.drop_duplicates()
        steps.append(f'Removed {before - len(out)} duplicate row(s)')

    out, converted = _numeric_text_columns(out)
    if converted:
        steps.append('Converted text to numbers in: ' + ', '.join(converted))

    out, imputed = _impute_numeric(out)
    if imputed:
        steps.append('Filled missing numbers with the column median: ' +
                     ', '.join(f'{c} ({n})' for c, n in imputed.items()))

    outliers = _iqr_outliers(out)
    return out, {'plan': plan, 'steps': steps, 'converted': converted,
                 'imputed': imputed, 'outliers': outliers}
