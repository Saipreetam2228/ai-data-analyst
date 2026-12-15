import json
from streamlit.testing.v1 import AppTest
import ai_helper

def fake_gemini(api_key, model, prompt, timeout=60):
    if "JSON query plan" in prompt:
        return '```json\n{"filters":[],"group_by":["category"],"metric":{"column":"revenue","agg":"mean"},"sort":"desc","limit":5}\n```'
    if "RESULT TABLE" in prompt:
        return "Electronics has the highest average revenue."
    return "- Fake AI analysis"
ai_helper.call_gemini = fake_gemini

at = AppTest.from_file("app.py", default_timeout=60).run()
assert not at.exception, at.exception
print("start screen ok:", [h.value for h in at.header])

# click the sample dataset button
[b for b in at.sidebar.button if "sample" in b.label][0].click().run()
assert not at.exception, at.exception
print("loaded:", [h.value for h in at.header], "| tabs:", len(at.tabs), "| metrics:", [(m.label, m.value) for m in at.metric])

# apply cleaning
[b for b in at.button if b.label == "Apply selected cleaning"][0].click().run()
assert not at.exception, at.exception
print("after cleaning metrics:", [(m.label, m.value) for m in at.metric])

# AI analysis
[b for b in at.button if b.label == "Generate AI analysis"][0].click().run()
assert not at.exception, at.exception
print("ai text shown:", any("Fake AI analysis" in m.value for m in at.markdown))

# Ask
at.text_input[0].set_value("Which category has the highest average revenue?").run()
[b for b in at.button if b.label == "Ask"][0].click().run()
assert not at.exception, at.exception
print("ask result:", [e.value for e in at.error], [s.value for s in at.success])

# reset
[b for b in at.button if b.label == "Reset to original data"][0].click().run()
assert not at.exception, at.exception
print("reset metrics:", [(m.label, m.value) for m in at.metric])
print("UI TEST OK")
