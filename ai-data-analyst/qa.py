"""Ask-your-data feature.

The AI never runs code and never calculates. It only returns a small JSON "query plan".
We validate that plan against a whitelist and run it with pandas, so every number shown
is computed from the real data."""
import json
import re

import pandas as pd

from ai_helper import SYSTEM_RULES

AGGS = {"sum", "mean", "median", "min", "max", "count", "nunique"}
OPS = {"==", "!=", ">", ">=", "<", "<=", "contains"}


class PlanError(Exception):
    pass


def plan_prompt(question, df, include_values=False):
    lines = []
    for c in df.columns[:60]:
        s = df[c]
        desc = f"- {c} ({s.dtype})"
        if include_values and not pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_datetime64_any_dtype(s):
            vals = s.dropna().unique()
            if 0 < len(vals) <= 15:
                desc += " values: " + ", ".join(map(str, vals))
        lines.append(desc)
    schema = "\n".join(lines)
    return (
        f"{SYSTEM_RULES}\n\nYou translate a question into a JSON query plan for a pandas table.\n"
        f"COLUMNS:\n{schema}\n\n"
        "Return ONLY JSON (no prose, no code fences) in exactly this shape:\n"
        '{"filters": [{"column": "...", "op": "==|!=|>|>=|<|<=|contains", "value": "..."}],\n'
        ' "group_by": ["column", ...],\n'
        ' "metric": {"column": "column name or *", "agg": "sum|mean|median|min|max|count|nunique"},\n'
        ' "sort": "desc|asc", "limit": 10}\n'
        "Rules: use only the column names listed; use column \"*\" only with agg \"count\"; "
        "filters and group_by may be empty lists; if the question cannot be answered with this plan, "
        'return {"error": "short reason"}.\n\n'
        f"QUESTION: {question}"
    )


def parse_plan(text):
    text = re.sub(r"^```(?:json)?|```$", "", text.strip(), flags=re.MULTILINE).strip()
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end == -1:
        raise PlanError("The AI did not return a usable plan. Try rephrasing the question.")
    try:
        return json.loads(text[start:end + 1])
    except json.JSONDecodeError:
        raise PlanError("The AI returned a plan that could not be read. Try rephrasing the question.")


def _coerce(series, value):
    if pd.api.types.is_numeric_dtype(series):
        try:
            return float(value)
        except (TypeError, ValueError):
            raise PlanError(f"'{value}' is not a number, but the column is numeric.")
    if pd.api.types.is_datetime64_any_dtype(series):
        try:
            return pd.to_datetime(value)
        except (TypeError, ValueError):
            raise PlanError(f"'{value}' is not a valid date.")
    return str(value)


def execute_plan(df, plan):
    """Validate and run a plan. Returns (result_df, human_readable_description)."""
    if not isinstance(plan, dict):
        raise PlanError("Invalid plan.")
    if plan.get("error"):
        raise PlanError(f"This question can't be answered with the available operations: {plan['error']}")

    cols = set(df.columns.astype(str))
    work = df.copy()
    work.columns = work.columns.astype(str)
    steps = []

    for f in plan.get("filters") or []:
        c, op, v = f.get("column"), f.get("op"), f.get("value")
        if c not in cols:
            raise PlanError(f"Unknown column in filter: {c}")
        if op not in OPS:
            raise PlanError(f"Unsupported filter operation: {op}")
        s = work[c]
        if op == "contains":
            mask = s.astype("string").str.contains(str(v), case=False, na=False, regex=False)
        else:
            val = _coerce(s, v)
            mask = {"==": s == val, "!=": s != val, ">": s > val, ">=": s >= val,
                    "<": s < val, "<=": s <= val}[op]
        work = work[mask]
        steps.append(f"keep rows where {c} {op} {v}")

    group_by = plan.get("group_by") or []
    if len(group_by) > 3:
        raise PlanError("Grouping by more than 3 columns is not supported.")
    for g in group_by:
        if g not in cols:
            raise PlanError(f"Unknown column in group_by: {g}")

    metric = plan.get("metric") or {"column": "*", "agg": "count"}
    mc, agg = metric.get("column", "*"), metric.get("agg", "count")
    if agg not in AGGS:
        raise PlanError(f"Unsupported calculation: {agg}")
    if mc != "*" and mc not in cols:
        raise PlanError(f"Unknown column in metric: {mc}")
    if mc == "*" and agg != "count":
        raise PlanError("Only 'count' can be used without a specific column.")
    if mc != "*" and agg in {"sum", "mean", "median"} and not pd.api.types.is_numeric_dtype(work[mc]):
        raise PlanError(f"Cannot calculate {agg} of '{mc}' because it is not a numeric column.")

    out_name = "rows" if mc == "*" else f"{agg}_of_{mc}"
    if group_by:
        grouped = work.groupby(group_by, dropna=True)
        res = grouped.size().rename(out_name).reset_index() if mc == "*" \
            else grouped[mc].agg(agg).rename(out_name).reset_index()
        steps.append(f"group by {', '.join(group_by)}")
        steps.append(f"calculate {agg}" + ("" if mc == "*" else f" of {mc}"))
        res = res.sort_values(out_name, ascending=(plan.get("sort") == "asc"))
        try:
            limit = max(1, min(int(plan.get("limit") or 20), 100))
        except (TypeError, ValueError):
            limit = 20
        res = res.head(limit).reset_index(drop=True)
    else:
        value = len(work) if mc == "*" else getattr(work[mc], agg)()
        res = pd.DataFrame({out_name: [value]})
        steps.append(f"calculate {agg}" + ("" if mc == "*" else f" of {mc}"))

    return res, "; ".join(steps) + f"  (rows used: {len(work):,})"


def explain_prompt(question, result_df, description):
    return (f"{SYSTEM_RULES}\n\nQUESTION: {question}\nCALCULATION DONE: {description}\n"
            f"RESULT TABLE:\n{result_df.head(30).to_csv(index=False)}\n"
            "Answer the question in 1-3 plain sentences using only the numbers in the result table.")
