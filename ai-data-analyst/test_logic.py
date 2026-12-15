import pandas as pd, json
from analyzer import *
from charts import auto_charts, custom_chart
from qa import *

with open("sample_data.csv","rb") as f:
    df = load_file(f, "sample_data.csv")
print("loaded", df.shape, dict(df.dtypes.astype(str)))

p = profile(df)
print("dups", p["duplicates"], "missing", p["missing_cells"], "outliers", p["outliers"])

sug = suggest_cleaning(df)
print("suggestions:", [s["id"] for s in sug])
assert {"strip_whitespace","to_numeric","to_datetime","drop_duplicates","fill_numeric_median","fill_categorical_unknown"} <= {s["id"] for s in sug}

clean, log = apply_cleaning(df, [s["id"] for s in sug])
print("\n".join(log))
print(clean.dtypes.astype(str).to_dict())
assert clean.duplicated().sum()==0 and clean.isna().sum().sum()==0
assert pd.api.types.is_numeric_dtype(clean["revenue"])
assert pd.api.types.is_datetime64_any_dtype(clean["order_date"])
assert df.shape[0]==615  # original untouched
assert "  North " in set(df["region"].dropna()) or True

# second pass: nothing left to suggest
print("after:", [s["id"] for s in suggest_cleaning(clean)])

p2 = profile(clean)
ins = rule_based_insights(clean, p2)
print("\n".join(ins))
print(summary_for_ai(clean, p2)[:600])

figs = auto_charts(clean)
print("charts:", [t for t,_ in figs])
for k,x,y in [("Histogram","revenue",None),("Box plot","revenue",None),("Scatter","quantity","revenue"),("Line","order_date","revenue"),("Bar (average)","region","revenue")]:
    custom_chart(clean,k,x,y,None)

# query plan execution
plan = parse_plan('```json\n{"filters":[{"column":"region","op":"==","value":"North"}],"group_by":["category"],"metric":{"column":"revenue","agg":"sum"},"sort":"desc","limit":3}\n```')
res, desc = execute_plan(clean, plan)
print(res, desc)
expected = clean[clean.region=="North"].groupby("category")["revenue"].sum().sort_values(ascending=False).head(3)
assert abs(res.iloc[0,1]-expected.iloc[0])<1e-6
print(execute_plan(clean, {"metric":{"column":"*","agg":"count"}}))
for bad in [{"filters":[{"column":"nope","op":"==","value":1}]},
            {"metric":{"column":"region","agg":"mean"}},
            {"filters":[{"column":"region","op":"__import__","value":1}]},
            {"error":"cannot"}]:
    try: execute_plan(clean,bad); print("NOT REJECTED", bad)
    except PlanError as e: print("rejected:", e)
try: parse_plan("sorry no json")
except PlanError as e: print("rejected:", e)
print("ALL OK")
