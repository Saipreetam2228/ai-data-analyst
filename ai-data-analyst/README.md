# AI Data Analyst

Upload a CSV or Excel file and get an automatic analysis: data profile, guided cleaning with a change log,
charts, written findings, a downloadable report, and plain-English questions answered from your data.

**Design rule:** every number is calculated by pandas. The AI (optional) only writes wording and turns
your questions into a small, validated calculation plan. It never runs code and never invents figures.

## Run locally
```
pip install -r requirements.txt
streamlit run app.py
```

## Files
| File | Purpose |
|---|---|
| `app.py` | Streamlit interface (tabs: Overview, Cleaning, Charts, Insights, Ask) |
| `analyzer.py` | Loading, profiling, cleaning, rule-based insights |
| `charts.py` | Automatic and custom Plotly charts |
| `ai_helper.py` | Gemini API call and prompts |
| `qa.py` | Safe question answering (AI plan -> validated -> pandas) |
| `make_sample_data.py`, `sample_data.csv` | Messy demo dataset |
| `test_logic.py`, `test_app.py` | Tests (`python test_logic.py`, `python test_app.py`) |

## AI features (optional)
Get a free key from Google AI Studio and paste it in the sidebar. Copy a current model ID from AI Studio
if the default fails. Never commit your key to GitHub: for deployment put it in the host's secrets as
`GEMINI_API_KEY`. Free-tier AI services may use prompts to improve their products, so avoid sensitive data.
