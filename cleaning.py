"""Deterministic cleaning with bounded per-column imputation choices."""

import pandas as pd

DEFAULTS = {'trim_whitespace': False, 'drop_empty_rows': True, 'drop_duplicates': True}
NUMERIC_FILL_METHODS = {'mean', 'median', 'none'}
CATEGORICAL_FILL_METHODS = {'mode', 'none'}
NUMERIC_PARSE_SHARE = 0.9  # a text column becomes numeric only if this share of its values parses
IQR_FENCE = 1.5            # Tukey fence; outliers are reported, never removed


def sanitize_plan(raw):
    if not isinstance(raw, dict):
        raw = {}
    plan = {k: raw[k] if isinstance(raw.get(k), bool) else default for k, default in DEFAULTS.items()}
    numeric_default = raw.get('numeric_fill')
    plan['numeric_fill'] = numeric_default if isinstance(numeric_default, str) and numeric_default in NUMERIC_FILL_METHODS else 'median'
    categorical_default = raw.get('categorical_fill')
    plan['categorical_fill'] = categorical_default if isinstance(categorical_default, str) and categorical_default in CATEGORICAL_FILL_METHODS else 'mode'
    plan['numeric_fill_by_column'] = _sanitize_method_map(raw.get('numeric_fill_by_column'), NUMERIC_FILL_METHODS)
    plan['categorical_fill_by_column'] = _sanitize_method_map(raw.get('categorical_fill_by_column'), CATEGORICAL_FILL_METHODS)
    return plan


def _sanitize_method_map(raw, allowed):
    if not isinstance(raw, dict):
        return {}
    return {col: method for col, method in raw.items()
            if isinstance(col, str) and isinstance(method, str) and method in allowed}


def _trim(df):
    text_cols = df.select_dtypes(include=['object', 'string']).columns
    out = df.copy()
    changed_by_column = {}
    for col in text_cols:
        changed = int(out[col].map(lambda x: isinstance(x, str) and x != x.strip()).sum())
        if changed:
            changed_by_column[col] = changed
        out[col] = out[col].map(lambda x: x.strip() if isinstance(x, str) else x)
    out = out.replace(r'^\s*$', pd.NA, regex=True)
    return out, changed_by_column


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


def _impute_numeric(df, default_method='median', method_by_column=None):
    # A fully blank row is never populated with invented record values.
    has_any_value = df.notna().any(axis=1)
    out, filled, methods = df.copy(), {}, {}
    method_by_column = method_by_column or {}
    for col in df.select_dtypes(include='number').columns:
        method = method_by_column.get(col, default_method)
        if method == 'none':
            continue
        target = out[col].isna() & has_any_value
        missing = int(target.sum())
        if missing and out[col].notna().any():
            fill_value = out[col].mean() if method == 'mean' else out[col].median()
            if pd.api.types.is_integer_dtype(out[col].dtype) and float(fill_value) % 1 != 0:
                out[col] = out[col].astype('float64')
            out.loc[target, col] = fill_value
            filled[col] = missing
            methods[col] = {'method': method, 'count': missing, 'value': float(fill_value)}
    return out, filled, methods


def _impute_categorical(df, default_method='mode', method_by_column=None):
    has_any_value = df.notna().any(axis=1)
    out, filled, methods = df.copy(), {}, {}
    method_by_column = method_by_column or {}
    for col in df.select_dtypes(include=['object', 'string', 'category', 'bool']).columns:
        method = method_by_column.get(col, default_method)
        if method == 'none':
            continue
        target = out[col].isna() & has_any_value
        missing = int(target.sum())
        modes = out[col].dropna().mode()
        if missing and not modes.empty:
            fill_value = modes.iloc[0]
            out.loc[target, col] = fill_value
            filled[col] = missing
            methods[col] = {'method': 'mode', 'count': missing, 'value': str(fill_value)}
    return out, filled, methods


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
    before_dtypes = df.dtypes.astype(str).to_dict()

    trimmed_by_column = {}
    if plan['trim_whitespace']:
        out, trimmed_by_column = _trim(out)
    trimmed_values = sum(trimmed_by_column.values())
    trim_columns = list(trimmed_by_column)
    if plan['trim_whitespace']:
        steps.append(f'Trimmed {trimmed_values} value(s) across {len(trim_columns)} affected text column(s)')

    before = len(out)
    if plan['drop_empty_rows']:
        out = out.dropna(how='all')
    empty_rows_removed = before - len(out)
    if plan['drop_empty_rows']:
        steps.append(f'Removed {empty_rows_removed} fully empty row(s)')

    before = len(out)
    if plan['drop_duplicates']:
        out = out.drop_duplicates()
    duplicates_removed = before - len(out)
    if plan['drop_duplicates']:
        steps.append(f'Removed {duplicates_removed} duplicate row(s)')

    out, converted = _numeric_text_columns(out)
    if converted:
        steps.append('Converted text to numbers in: ' + ', '.join(converted))

    out, numeric_imputed, numeric_methods = _impute_numeric(
        out, plan['numeric_fill'], plan['numeric_fill_by_column'])
    out, categorical_imputed, categorical_methods = _impute_categorical(
        out, plan['categorical_fill'], plan['categorical_fill_by_column'])
    imputed = {**numeric_imputed, **categorical_imputed}
    imputation_methods = {**numeric_methods, **categorical_methods}
    if imputed:
        steps.append('Filled missing values: ' + ', '.join(
            f"{column} with {detail['method']} ({detail['count']} cell(s))"
            for column, detail in imputation_methods.items()))

    outliers = _iqr_outliers(out)
    return out, {
        'plan': plan, 'steps': steps, 'converted': converted,
        'converted_dtypes': {column: {'before': before_dtypes[column], 'after': str(out[column].dtype)}
                             for column in df.columns if before_dtypes[column] != str(out[column].dtype)},
        'trimmed_columns': trim_columns, 'trimmed_values': trimmed_values,
        'trimmed_by_column': trimmed_by_column,
        'empty_rows_removed': empty_rows_removed, 'duplicates_removed': duplicates_removed,
        'imputed': imputed, 'imputation_methods': imputation_methods,
        'numeric_columns': list(out.select_dtypes(include='number').columns),
        'categorical_columns': list(out.select_dtypes(include=['object', 'string', 'category', 'bool']).columns),
        'outliers': outliers,
    }
