"""Automatic chart builders (Plotly)."""
import pandas as pd
import plotly.express as px

from analyzer import categorical_columns, datetime_columns, is_id_like, numeric_columns

MAX_POINTS = 50_000


def _sample(df):
    return df.sample(MAX_POINTS, random_state=0) if len(df) > MAX_POINTS else df


def auto_charts(df, max_each=6):
    """Return a list of (title, plotly_figure)."""
    out = []
    d = _sample(df)
    nums = [c for c in numeric_columns(d) if not is_id_like(d, c)]
    dates = datetime_columns(d)

    miss = d.isna().sum()
    miss = miss[miss > 0].sort_values(ascending=False)
    if len(miss):
        fig = px.bar(x=miss.index.astype(str), y=miss.values, labels={"x": "Column", "y": "Missing values"},
                     title="Missing values per column")
        out.append(("Missing values", fig))

    for c in nums[:max_each]:
        out.append((f"Distribution of {c}", px.histogram(d, x=c, nbins=30, title=f"Distribution of {c}")))

    for c in categorical_columns(d):
        n = d[c].nunique(dropna=True)
        if 1 < n <= 30 and len([t for t in out if t[0].startswith("Count of")]) < max_each:
            vc = d[c].value_counts().head(10)
            fig = px.bar(x=vc.index.astype(str), y=vc.values, labels={"x": str(c), "y": "Count"},
                         title=f"Count of {c} (top 10)")
            out.append((f"Count of {c}", fig))

    if len(nums) >= 2:
        corr = d[nums].corr(numeric_only=True).round(2)
        fig = px.imshow(corr, text_auto=True, color_continuous_scale="RdBu_r", zmin=-1, zmax=1,
                        title="Correlation heatmap")
        out.append(("Correlation heatmap", fig))

    if dates and nums:
        dc = dates[0]
        for nc in nums[:2]:
            ts = d[[dc, nc]].dropna().sort_values(dc)
            if len(ts) > 1:
                span_days = (ts[dc].max() - ts[dc].min()).days
                rule = "D" if span_days <= 90 else ("W" if span_days <= 730 else "MS")
                agg = ts.set_index(dc)[nc].resample(rule).mean().reset_index()
                fig = px.line(agg, x=dc, y=nc, title=f"Average {nc} over time")
                out.append((f"{nc} over time", fig))
    return out


def custom_chart(df, kind, x, y=None, color=None):
    d = _sample(df)
    color = color or None
    if kind == "Histogram":
        return px.histogram(d, x=x, color=color)
    if kind == "Box plot":
        return px.box(d, x=color, y=x) if color else px.box(d, y=x)
    if kind == "Scatter":
        return px.scatter(d, x=x, y=y, color=color)
    if kind == "Line":
        return px.line(d.sort_values(x), x=x, y=y, color=color)
    if kind == "Bar (average)":
        g = d.groupby(x, dropna=True)[y].mean().reset_index().sort_values(y, ascending=False).head(30)
        return px.bar(g, x=x, y=y, title=f"Average {y} by {x}")
    raise ValueError(f"Unknown chart type: {kind}")
