"""Core data-analysis logic. All numbers in the app come from here (pandas),
never from the AI model."""
import csv
import io
import re
import warnings

import numpy as np
import pandas as pd

DATE_RE = re.compile(r"^\s*\d{1,4}[-/.]\d{1,2}[-/.]\d{1,4}([ T]\d{1,2}:\d{2}(:\d{2})?)?\s*$")

CLEANING_ORDER = [
    "strip_whitespace",
    "to_numeric",
    "to_datetime",
    "drop_empty_columns",
    "drop_duplicates",
    "fill_numeric_median",
    "fill_categorical_unknown",
]


# ---------------------------------------------------------------- loading
def load_file(file, name):
    """Read an uploaded CSV / Excel file into a DataFrame."""
    name = name.lower()
    if name.endswith((".xlsx", ".xls")):
        return pd.read_excel(file)
    raw = file.read() if hasattr(file, "read") else file
    last_error = None
    for enc in ("utf-8-sig", "latin-1"):
        try:
            return pd.read_csv(io.BytesIO(raw), encoding=enc, sep=None, engine="python")
        except UnicodeDecodeError as e:
            last_error = e
        except (pd.errors.ParserError, pd.errors.EmptyDataError, csv.Error) as e:
            raise ValueError(f"Could not read this file as a table: {e}")
    raise ValueError(f"Could not decode this file: {last_error}")


# ---------------------------------------------------------------- helpers
def text_columns(df):
    return [
        c for c in df.columns
        if pd.api.types.is_object_dtype(df[c]) or pd.api.types.is_string_dtype(df[c])
    ]


def numeric_columns(df):
    return [c for c in df.columns
            if pd.api.types.is_numeric_dtype(df[c]) and not pd.api.types.is_bool_dtype(df[c])]


def datetime_columns(df):
    return [c for c in df.columns if pd.api.types.is_datetime64_any_dtype(df[c])]


def categorical_columns(df):
    out = []
    for c in df.columns:
        if c in numeric_columns(df) or c in datetime_columns(df):
            continue
        out.append(c)
    return out


def is_id_like(df, col):
    """Whole-number column whose values are all different (e.g. order_id): not a real measurement."""
    s = df[col]
    return (len(df) > 20 and pd.api.types.is_integer_dtype(s) and s.nunique() == len(df)) \
        or (len(df) > 20 and pd.api.types.is_float_dtype(s) and s.notna().all()
            and s.nunique() == len(df) and (s % 1 == 0).all())


def _try_numeric(series):
    """Convert text like '1,234' or '$5.50' to numbers. Returns (converted, ratio_ok)."""
    s = series.astype("string").str.strip()
    cleaned = s.str.replace(r"[\s$€£₹%]", "", regex=True)
    # commas are removed only when they are real thousands separators (1,234,567.89).
    # Values like "1,5" (decimal comma) are left alone instead of being silently misread as 15.
    thousands = cleaned.str.match(r"^-?\d{1,3}(,\d{3})+(\.\d+)?$").fillna(False)
    cleaned = cleaned.where(~thousands, cleaned.str.replace(",", "", regex=False))
    converted = pd.to_numeric(cleaned, errors="coerce").astype("float64")
    non_null = series.notna() & (s != "")
    if non_null.sum() == 0:
        return converted, 0.0
    ratio = converted[non_null].notna().mean()
    return converted, float(ratio)


def _looks_like_dates(series):
    sample = series.dropna().astype("string").head(200)
    if len(sample) == 0:
        return False
    return sample.str.match(DATE_RE).mean() >= 0.9


# ---------------------------------------------------------------- profiling
def profile(df):
    n_rows, n_cols = df.shape
    num_cols = numeric_columns(df)
    missing = df.isna().sum()

    columns = []
    for c in df.columns:
        columns.append({
            "column": c,
            "type": str(df[c].dtype),
            "missing": int(missing[c]),
            "missing_%": round(100 * missing[c] / n_rows, 1) if n_rows else 0.0,
            "unique": int(df[c].nunique(dropna=True)),
        })

    outliers = {}
    for c in num_cols:
        s = df[c].dropna()
        if len(s) < 8:
            continue
        q1, q3 = s.quantile(0.25), s.quantile(0.75)
        iqr = q3 - q1
        if iqr == 0:
            continue
        n_out = int(((s < q1 - 1.5 * iqr) | (s > q3 + 1.5 * iqr)).sum())
        if n_out:
            outliers[c] = n_out

    corr_pairs = []
    measure_cols = [c for c in num_cols if not is_id_like(df, c)]
    if len(measure_cols) >= 2:
        corr = df[measure_cols].corr(numeric_only=True)
        for i, a in enumerate(corr.columns):
            for b in corr.columns[i + 1:]:
                v = corr.loc[a, b]
                if pd.notna(v) and abs(v) >= 0.5:
                    corr_pairs.append((a, b, round(float(v), 2)))
        corr_pairs.sort(key=lambda t: -abs(t[2]))

    top_values = {}
    for c in categorical_columns(df):
        vc = df[c].value_counts(dropna=True).head(5)
        if len(vc):
            top_values[c] = {str(k): int(v) for k, v in vc.items()}

    numeric_stats = df[num_cols].describe().T.round(3) if num_cols else pd.DataFrame()
    if num_cols:
        numeric_stats["skew"] = df[num_cols].skew().round(2)

    return {
        "rows": n_rows,
        "cols": n_cols,
        "missing_cells": int(missing.sum()),
        "missing_pct": round(100 * missing.sum() / (n_rows * n_cols), 2) if n_rows and n_cols else 0.0,
        "duplicates": int(df.duplicated().sum()),
        "columns": pd.DataFrame(columns),
        "numeric_stats": numeric_stats,
        "outliers": outliers,
        "correlations": corr_pairs,
        "top_values": top_values,
        "numeric_cols": num_cols,
        "datetime_cols": datetime_columns(df),
        "categorical_cols": categorical_columns(df),
    }


# ---------------------------------------------------------------- cleaning
def suggest_cleaning(df):
    """Return a list of {id, label, detail} cleaning actions that would change the data."""
    out = []
    text_cols = text_columns(df)

    ws = []
    for c in text_cols:
        s = df[c].dropna().astype("string")
        if len(s) and ((s != s.str.strip()).any() or (s.str.strip() == "").any()):
            ws.append(c)
    if ws:
        out.append({"id": "strip_whitespace", "label": "Trim extra spaces and turn blank text into missing values",
                    "detail": f"Columns: {', '.join(map(str, ws))}"})

    nums = [c for c in text_cols if _try_numeric(df[c])[1] >= 0.9 and df[c].nunique() > 1]
    if nums:
        out.append({"id": "to_numeric", "label": "Convert number-like text columns to numbers",
                    "detail": f"Columns: {', '.join(map(str, nums))}"})

    dates = [c for c in text_cols if c not in nums and _looks_like_dates(df[c])]
    if dates:
        out.append({"id": "to_datetime", "label": "Convert date-like text columns to dates",
                    "detail": f"Columns: {', '.join(map(str, dates))}"})

    empty = [c for c in df.columns if df[c].isna().all()]
    if empty:
        out.append({"id": "drop_empty_columns", "label": "Drop columns that are completely empty",
                    "detail": f"Columns: {', '.join(map(str, empty))}"})

    dups = int(df.duplicated().sum())
    if dups:
        out.append({"id": "drop_duplicates", "label": "Remove duplicate rows",
                    "detail": f"{dups} duplicate row(s)"})

    nmiss = [c for c in numeric_columns(df) if df[c].isna().any()]
    if nmiss:
        out.append({"id": "fill_numeric_median", "label": "Fill missing numbers with the column median",
                    "detail": f"Columns: {', '.join(map(str, nmiss))}"})

    cmiss = [c for c in text_cols if df[c].isna().any() and not df[c].isna().all()]
    if cmiss:
        out.append({"id": "fill_categorical_unknown", "label": "Fill missing text values with 'Unknown'",
                    "detail": f"Columns: {', '.join(map(str, cmiss))}"})
    return out


def apply_cleaning(df, action_ids):
    """Apply chosen actions to a COPY of df. Returns (new_df, log_lines)."""
    df = df.copy()
    log = []
    chosen = [a for a in CLEANING_ORDER if a in action_ids]

    for action in chosen:
        if action == "strip_whitespace":
            changed = []
            for c in text_columns(df):
                orig = df[c].astype("string")
                s = orig.str.strip()
                s = s.mask(s == "", pd.NA)
                diff = (orig.notna() & s.isna()) | (orig.notna() & s.notna() & (orig != s))
                if diff.fillna(False).any():
                    df[c] = s.astype(object).where(s.notna(), np.nan)
                    changed.append(c)
            log.append(f"Trimmed spaces / blanks in {len(changed)} column(s): {', '.join(map(str, changed)) or 'none'}")

        elif action == "to_numeric":
            done = []
            for c in text_columns(df):
                conv, ratio = _try_numeric(df[c])
                if ratio >= 0.9 and df[c].nunique() > 1:
                    bad = int((conv.isna() & df[c].notna()).sum())
                    df[c] = conv
                    done.append(f"{c}" + (f" ({bad} unreadable value(s) became missing)" if bad else ""))
            log.append("Converted to numbers: " + (", ".join(done) or "none"))

        elif action == "to_datetime":
            done = []
            for c in text_columns(df):
                if _looks_like_dates(df[c]):
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore")
                        df[c] = pd.to_datetime(df[c], errors="coerce")
                    done.append(str(c))
            log.append("Converted to dates: " + (", ".join(done) or "none"))

        elif action == "drop_empty_columns":
            empty = [c for c in df.columns if df[c].isna().all()]
            df = df.drop(columns=empty)
            log.append(f"Dropped {len(empty)} empty column(s): {', '.join(map(str, empty)) or 'none'}")

        elif action == "drop_duplicates":
            n = int(df.duplicated().sum())
            df = df.drop_duplicates().reset_index(drop=True)
            log.append(f"Removed {n} duplicate row(s)")

        elif action == "fill_numeric_median":
            done = []
            for c in numeric_columns(df):
                if df[c].isna().any():
                    n = int(df[c].isna().sum())
                    med = df[c].median()
                    df[c] = df[c].fillna(med)
                    done.append(f"{c} ({n} filled with {round(float(med), 3)})")
            log.append("Filled numeric gaps with median: " + (", ".join(done) or "none"))

        elif action == "fill_categorical_unknown":
            done = []
            for c in text_columns(df):
                if df[c].isna().any():
                    n = int(df[c].isna().sum())
                    df[c] = df[c].fillna("Unknown")
                    done.append(f"{c} ({n})")
            log.append("Filled text gaps with 'Unknown': " + (", ".join(done) or "none"))
    return df, log


# ---------------------------------------------------------------- insights
def rule_based_insights(df, prof):
    """Plain-English findings computed directly from the data."""
    out = [f"The dataset has {prof['rows']:,} rows and {prof['cols']} columns "
           f"({len(prof['numeric_cols'])} numeric, {len(prof['categorical_cols'])} text/categorical, "
           f"{len(prof['datetime_cols'])} date)."]

    if prof["missing_cells"]:
        worst = prof["columns"].sort_values("missing_%", ascending=False).head(3)
        worst = worst[worst["missing"] > 0]
        txt = ", ".join(f"{r['column']} ({r['missing_%']}%)" for _, r in worst.iterrows())
        out.append(f"{prof['missing_pct']}% of all cells are missing. Most affected: {txt}.")
    else:
        out.append("No missing values.")

    if prof["duplicates"]:
        out.append(f"{prof['duplicates']} fully duplicated row(s) found.")

    for c, n in sorted(prof["outliers"].items(), key=lambda t: -t[1])[:3]:
        out.append(f"'{c}' has {n} outlier value(s) by the IQR rule (check if they are errors or real extremes).")

    stats = prof["numeric_stats"]
    if len(stats):
        stats = stats.loc[[c for c in stats.index if not is_id_like(df, c)]]
        skewed = stats[stats["skew"].abs() > 1].sort_values("skew", key=abs, ascending=False).head(3)
        for c, r in skewed.iterrows():
            side = "high" if r["skew"] > 0 else "low"
            out.append(f"'{c}' is strongly skewed (skew {r['skew']}); a few very {side} values pull the average "
                       f"(mean {r['mean']}, median {r['50%']}).")

    for a, b, v in prof["correlations"][:3]:
        kind = "positive" if v > 0 else "negative"
        out.append(f"'{a}' and '{b}' have a {kind} correlation of {v}. Correlation is not proof of cause.")

    for c, vc in list(prof["top_values"].items())[:20]:
        total = int(df[c].notna().sum())
        if total == 0:
            continue
        top_k, top_n = next(iter(vc.items()))
        if top_n / total >= 0.8 and df[c].nunique() > 1:
            out.append(f"'{c}' is dominated by '{top_k}' ({round(100 * top_n / total)}% of rows).")

    n = len(df)
    for c in df.columns:
        if df[c].nunique(dropna=True) == 1:
            out.append(f"'{c}' has the same value in every row, so it adds no information.")
        elif n > 20 and df[c].nunique(dropna=True) == n and c not in prof["numeric_cols"]:
            out.append(f"'{c}' is unique in every row, so it is probably an ID column.")
    return out


def summary_for_ai(df, prof, max_cols=40):
    """Compact text description sent to the AI (no raw rows)."""
    lines = [f"Rows: {prof['rows']}, Columns: {prof['cols']}",
             f"Missing cells: {prof['missing_cells']} ({prof['missing_pct']}%), duplicate rows: {prof['duplicates']}",
             "", "COLUMNS (name | type | missing% | unique):"]
    for _, r in prof["columns"].head(max_cols).iterrows():
        lines.append(f"- {r['column']} | {r['type']} | {r['missing_%']}% | {r['unique']}")
    if len(prof["numeric_stats"]):
        lines += ["", "NUMERIC STATS (count, mean, std, min, 50%, max, skew):"]
        for c, r in prof["numeric_stats"].head(max_cols).iterrows():
            lines.append(f"- {c}: n={int(r['count'])}, mean={r['mean']}, std={r['std']}, "
                         f"min={r['min']}, median={r['50%']}, max={r['max']}, skew={r['skew']}")
    if prof["top_values"]:
        lines += ["", "TOP CATEGORY VALUES:"]
        for c, vc in list(prof["top_values"].items())[:max_cols]:
            lines.append(f"- {c}: {vc}")
    if prof["correlations"]:
        lines += ["", "STRONG CORRELATIONS: " + "; ".join(f"{a}~{b}={v}" for a, b, v in prof["correlations"][:10])]
    if prof["outliers"]:
        lines += ["OUTLIER COUNTS (IQR): " + "; ".join(f"{c}={n}" for c, n in prof["outliers"].items())]
    return "\n".join(lines)
