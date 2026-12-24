"""Smoke tests: every page renders without an exception, and the models beat the baseline.

Run:  python -m pytest -q   (or  python tests/test_app.py)
"""
from pathlib import Path

from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
PAGES = ["overview", "data", "patterns", "restaurants", "forecasting", "method"]

# Replace st.navigation with a stub that runs one named page, then execute app.py.
HARNESS = """
import os, sys
sys.path.insert(0, {root!r})
os.chdir({root!r})
import streamlit as st
class _Nav:
    def __init__(self, groups): self.pages = [p for g in groups.values() for p in g]
    def run(self):  # the default page reports an empty url_path
        next(p for p in self.pages if p.url_path == {page!r} or (p._default and {page!r} == "overview"))._page()
st.navigation = lambda groups, **kw: _Nav(groups)
exec(compile(open("app.py", encoding="utf-8").read(), "app.py", "exec"), {{"__name__": "__main__"}})
"""


def render(page: str) -> AppTest:
    at = AppTest.from_string(HARNESS.format(root=str(ROOT), page=page), default_timeout=180)
    at.run()
    return at


def test_pages_render():
    for page in PAGES:
        at = render(page)
        assert not at.exception, f"{page}: {[e.message for e in at.exception]}"
        assert at.title, f"{page}: no title rendered"


FILTER_CASES = [
    {"f_stores": ["Fou Cher"]},
    {"f_menu": ["Drinks"], "f_measure": "Units sold"},
    {"f_preset": "2020"},
    {"f_stores": ["Sweet Shack", "Beachfront Bar"], "f_menu": ["Desserts"]},
    {"f_stores": []},
]


def render_with(page: str, state: dict) -> AppTest:
    at = AppTest.from_string(HARNESS.format(root=str(ROOT), page=page), default_timeout=180)
    at.run()
    for key, value in state.items():
        if key == "f_preset":
            next(w for w in at.sidebar.button_group if w.key == key).set_value(value)
        elif key == "f_measure":
            next(w for w in at.sidebar.radio if w.key == key).set_value(value)
        else:
            next(w for w in at.sidebar.multiselect if w.key == key).set_value(value)
    at.run()
    return at


def test_filters():
    for state in FILTER_CASES:
        for page in ["overview", "patterns", "restaurants"]:
            at = render_with(page, state)
            assert not at.exception, f"{page} {state}: {[e.message for e in at.exception]}"


def test_models_beat_baseline():
    import sys
    sys.path.insert(0, str(ROOT))
    from fresh import data, models
    ev = models.evaluate(models.daily_series(data.load_merged()))
    scores = ev.scores.set_index("Model")["RMSE"]
    assert ev.test_start.strftime("%Y-%m-%d") == "2021-07-01"
    assert scores[ev.best_model] < scores[models.BASELINE]
    fc = models.forecast(models.daily_series(data.load_merged()), ev.best_model)
    assert len(fc) == 365 and fc.index[0].strftime("%Y-%m-%d") == "2022-01-01"


if __name__ == "__main__":
    for p in PAGES:
        at = render(p)
        print(f"{p:12s} exceptions={[e.message[:300] for e in at.exception]} titles={[t.value for t in at.title]} "
              f"metrics={len(at.metric)} charts={len(at.get('plotly_chart'))}")
    for state in FILTER_CASES:
        for p in ["overview", "patterns", "restaurants"]:
            at = render_with(p, state)
            print(f"filters {state} {p:12s} exceptions={[e.message[:300] for e in at.exception]} "
                  f"warnings={[w.value[:60] for w in at.warning]} charts={len(at.get('plotly_chart'))}")
    test_models_beat_baseline()
    print("model checks passed")
