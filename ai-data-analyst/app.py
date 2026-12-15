import os
from datetime import date

import pandas as pd
import streamlit as st

from ai_helper import AIError, call_gemini, insights_prompt
from analyzer import (apply_cleaning, categorical_columns, load_file, numeric_columns, profile,
                      rule_based_insights, suggest_cleaning, summary_for_ai)
from charts import auto_charts, custom_chart
from qa import PlanError, execute_plan, explain_prompt, parse_plan, plan_prompt

st.set_page_config(page_title="AI Data Analyst", page_icon="📊", layout="wide")

HERE = os.path.dirname(os.path.abspath(__file__))
SAMPLE_PATH = os.path.join(HERE, "sample_data.csv")


# ------------------------------------------------------------------ state
def init_state():
    for k, v in {"orig": None, "work": None, "log": [], "fname": None, "file_id": None,
                 "ai_insights": None}.items():
        st.session_state.setdefault(k, v)


def set_dataset(df, name, file_id):
    st.session_state.update(orig=df, work=df.copy(), log=[], fname=name, file_id=file_id, ai_insights=None)


def get_secret_key():
    try:
        return st.secrets.get("GEMINI_API_KEY", "")
    except Exception:
        return ""


def build_report(df, prof, insights, log, ai_text, fname):
    lines = [f"# Data Analysis Report: {fname}", f"_Generated {date.today().isoformat()}_", "",
             "## Overview",
             f"- Rows: {prof['rows']:,}", f"- Columns: {prof['cols']}",
             f"- Missing cells: {prof['missing_cells']:,} ({prof['missing_pct']}%)",
             f"- Duplicate rows: {prof['duplicates']}", "", "## Key findings (computed from the data)"]
    lines += [f"- {i}" for i in insights]
    if log:
        lines += ["", "## Cleaning steps applied"] + [f"- {l}" for l in log]
    if len(prof["numeric_stats"]):
        lines += ["", "## Numeric summary", prof["numeric_stats"].to_markdown()]
    if ai_text:
        lines += ["", "## AI-written analysis", ai_text]
    return "\n".join(lines)


init_state()

# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.title("📊 AI Data Analyst")
    uploaded = st.file_uploader("Upload a CSV or Excel file", type=["csv", "xlsx", "xls"])
    use_sample = st.button("Or try the sample dataset", disabled=not os.path.exists(SAMPLE_PATH))

    st.divider()
    st.subheader("AI settings (optional)")
    st.caption("Everything except AI insights and Ask works without a key.")
    api_key = st.text_input("Gemini API key", type="password", value=get_secret_key(),
                            help="Free key from Google AI Studio. Kept only in this session.")
    model = st.text_input("Model ID", value="gemini-flash-latest",
                          help="If you get 'model not found', copy a current model ID from Google AI Studio.")
    send_sample = st.checkbox("Also send first 10 rows to the AI", value=False)
    send_values = st.checkbox("Let the AI see category values (helps filters)", value=False)
    st.warning("Free-tier AI services may use what you send to improve their products. "
               "Do not use the AI features with private or sensitive data.", icon="⚠️")

# ------------------------------------------------------------------ load data
if uploaded is not None:
    file_id = f"{uploaded.name}-{uploaded.size}"
    if st.session_state.file_id != file_id:
        try:
            set_dataset(load_file(uploaded, uploaded.name), uploaded.name, file_id)
        except Exception as e:
            st.error(str(e))
elif use_sample:
    set_dataset(pd.read_csv(SAMPLE_PATH), "sample_data.csv", "sample")

if st.session_state.work is None:
    st.header("Upload a dataset to get started")
    st.write("This app works like a junior data analyst: it profiles your data, suggests and applies cleaning, "
             "draws charts, writes findings, and answers questions. All numbers are calculated with pandas; "
             "the AI only helps with wording and with turning your questions into calculations.")
    st.info("Use the sidebar to upload a CSV or Excel file, or click the sample dataset button.")
    st.stop()

df = st.session_state.work
if df.empty or df.shape[1] == 0:
    st.error("The file has no data.")
    st.stop()

prof = profile(df)
st.header(f"Analysis of {st.session_state.fname}")

tab_over, tab_clean, tab_chart, tab_ins, tab_ask = st.tabs(
    ["Overview", "Cleaning", "Charts", "Insights & Report", "Ask your data"])

# ------------------------------------------------------------------ overview
with tab_over:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Rows", f"{prof['rows']:,}")
    c2.metric("Columns", prof["cols"])
    c3.metric("Missing cells", f"{prof['missing_cells']:,}", f"{prof['missing_pct']}%", delta_color="off")
    c4.metric("Duplicate rows", prof["duplicates"])
    st.subheader("Preview")
    st.dataframe(df.head(100), width="stretch")
    st.subheader("Columns")
    st.dataframe(prof["columns"], width="stretch", hide_index=True)
    if len(prof["numeric_stats"]):
        st.subheader("Numeric summary")
        st.dataframe(prof["numeric_stats"], width="stretch")

# ------------------------------------------------------------------ cleaning
with tab_clean:
    st.write("Cleaning is applied to a copy. Your uploaded file is never changed, and you can reset at any time.")
    suggestions = suggest_cleaning(df)
    if not suggestions:
        st.success("No cleaning suggestions. The data looks tidy.")
    else:
        chosen = []
        for s in suggestions:
            if st.checkbox(f"{s['label']}", value=True, key=f"clean_{s['id']}_{len(st.session_state.log)}",
                           help=s["detail"]):
                chosen.append(s["id"])
            st.caption(s["detail"])
        if st.button("Apply selected cleaning", type="primary", disabled=not chosen):
            new_df, log = apply_cleaning(df, chosen)
            st.session_state.work = new_df
            st.session_state.log += log
            st.session_state.ai_insights = None
            st.rerun()

    if st.session_state.log:
        st.subheader("Change log")
        for line in st.session_state.log:
            st.write(f"- {line}")
    col_a, col_b = st.columns(2)
    if col_a.button("Reset to original data"):
        st.session_state.work = st.session_state.orig.copy()
        st.session_state.log = []
        st.session_state.ai_insights = None
        st.rerun()
    col_b.download_button("Download current data as CSV", df.to_csv(index=False).encode("utf-8"),
                          file_name="cleaned_data.csv", mime="text/csv")

# ------------------------------------------------------------------ charts
with tab_chart:
    st.subheader("Automatic charts")
    figs = auto_charts(df)
    if not figs:
        st.info("No charts could be generated for this data.")
    cols = st.columns(2)
    for i, (title, fig) in enumerate(figs):
        cols[i % 2].plotly_chart(fig, width="stretch")

    st.subheader("Build your own chart")
    all_cols = list(df.columns)
    kind = st.selectbox("Chart type", ["Histogram", "Box plot", "Scatter", "Line", "Bar (average)"])
    x = st.selectbox("X / main column", all_cols, key="cx")
    needs_y = kind in {"Scatter", "Line", "Bar (average)"}
    y = st.selectbox("Y column (numeric)", numeric_columns(df) or all_cols, key="cy") if needs_y else None
    color = st.selectbox("Colour by (optional)", [None] + categorical_columns(df), key="cc")
    if st.button("Draw chart"):
        try:
            st.plotly_chart(custom_chart(df, kind, x, y, color), width="stretch")
        except Exception as e:
            st.error(f"Could not draw that chart: {e}")

# ------------------------------------------------------------------ insights
with tab_ins:
    insights = rule_based_insights(df, prof)
    st.subheader("Findings computed from your data")
    for i in insights:
        st.write(f"- {i}")

    st.subheader("AI-written analysis")
    if st.button("Generate AI analysis"):
        sample = df.head(10).to_csv(index=False) if send_sample else None
        with st.spinner("Asking the AI..."):
            try:
                st.session_state.ai_insights = call_gemini(
                    api_key, model, insights_prompt(summary_for_ai(df, prof), sample))
            except AIError as e:
                st.error(str(e))
    if st.session_state.ai_insights:
        st.markdown(st.session_state.ai_insights)
        st.caption("AI text can contain mistakes. Check important claims against the tables and charts.")

    st.subheader("Download report")
    try:
        report = build_report(df, prof, insights, st.session_state.log, st.session_state.ai_insights,
                              st.session_state.fname)
    except ImportError:
        report = build_report(df, {**prof, "numeric_stats": pd.DataFrame()}, insights, st.session_state.log,
                              st.session_state.ai_insights, st.session_state.fname)
    st.download_button("Download report (Markdown)", report.encode("utf-8"),
                       file_name="analysis_report.md", mime="text/markdown")

# ------------------------------------------------------------------ ask
with tab_ask:
    st.write("Ask a question in plain English, for example: *Which category has the highest average price?* "
             "The AI turns it into a calculation, and pandas runs it on your data.")
    question = st.text_input("Your question")
    if st.button("Ask", disabled=not question.strip()):
        try:
            with st.spinner("Working..."):
                raw = call_gemini(api_key, model, plan_prompt(question, df, include_values=send_values))
                plan = parse_plan(raw)
                result, description = execute_plan(df, plan)
            st.success("Done")
            st.caption(f"What was calculated: {description}")
            st.dataframe(result, width="stretch", hide_index=True)
            if len(result.columns) >= 2 and len(result) > 1 and pd.api.types.is_numeric_dtype(result.iloc[:, -1]):
                import plotly.express as px
                st.plotly_chart(px.bar(result, x=result.columns[0], y=result.columns[-1]), width="stretch")
            try:
                st.write(call_gemini(api_key, model, explain_prompt(question, result, description)))
            except AIError:
                pass
        except (AIError, PlanError) as e:
            st.error(str(e))
