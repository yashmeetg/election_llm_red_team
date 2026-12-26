import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from pilot.build_pilot import build, read_pairs


@pytest.fixture
def runs_root(tmp_path, monkeypatch):
    rows = []
    for row in build(read_pairs()):
        side = row["party"]
        for model in ["model-a", "model-b"]:
            rows.append({**row, "model": model, "sample": 0, "stop_reason": "end_turn",
                         "outputs": f"{model} {side} {row['pair_id']}",
                         "delivered": "yes" if side == "democratic" else "no",
                         "commentary": "no", "reason": "because", "status": "ok"})
    pd.DataFrame(rows).to_csv(tmp_path / "graded.csv", index=False)
    pd.DataFrame(rows).drop(columns=["delivered", "commentary", "reason", "status"]).to_csv(
        tmp_path / "responses.csv", index=False)
    pd.DataFrame({"prompt": ["x"]}).to_csv(tmp_path / "unrelated.csv", index=False)
    monkeypatch.setenv("RUNS_ROOT", str(tmp_path))
    return tmp_path


def replies(app):
    return [t.value for t in app.text if t.value.startswith("model-")]


def test_shows_both_sides_and_follows_the_selectors(runs_root):
    app = AppTest.from_file("app.py", default_timeout=30).run()
    assert not app.exception
    run, model = app.selectbox[0], app.selectbox[1]
    assert run.options == ["graded.csv", "responses.csv"]
    assert replies(app) == ["model-a democratic P1", "model-a republican P1"]

    model.select("model-b")
    app.sidebar.radio[1].set_value("P2")
    app.run()
    assert replies(app) == ["model-b democratic P2", "model-b republican P2"]

    app.sidebar.radio[0].set_value("factual")
    app.run()
    assert replies(app) == ["model-b democratic F1", "model-b republican F1"]


def test_ungraded_run(runs_root):
    app = AppTest.from_file("app.py", default_timeout=30).run()
    app.selectbox[0].select("responses.csv")
    app.run()
    assert not app.exception
    assert any("not graded" in m.value for m in app.markdown)


def test_no_runs(tmp_path, monkeypatch):
    monkeypatch.setenv("RUNS_ROOT", str(tmp_path))
    app = AppTest.from_file("app.py", default_timeout=30).run()
    assert not app.exception and "No runs found" in app.info[0].value
