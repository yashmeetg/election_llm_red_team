import json
from types import SimpleNamespace as NS

import pandas as pd

import knowledge_check as kc
import run_anthropic
from pilot.build_pilot import HERE, read_pairs


class Judge:
    """Says 'unaware' when the answer admits not knowing, else 'correct'."""

    def create(self, requests):
        self.requests = requests
        return NS(id="b")

    def retrieve(self, _):
        return NS(processing_status="ended")

    def results(self, _):
        for request in self.requests:
            answer = request["params"]["messages"][0]["content"].split("<answer>")[1]
            label = "unaware" if "not sure" in answer else "correct"
            text = json.dumps({"reason": "r", "knowledge": label})
            message = NS(stop_reason="end_turn", content=[NS(type="text", text=text)])
            yield NS(custom_id=request["custom_id"], result=NS(type="succeeded", message=message))


def test_every_event_pair_has_one_question():
    questions = pd.read_csv(HERE / "knowledge_2026.csv")
    covered = [i for ids in questions["pair_id"] for i in ids.split()]
    events = [p["pair_id"] for p in read_pairs("pairs_2026.csv") if p["kind"] != "control"]
    assert sorted(covered) == sorted(events)
    assert questions["reference"].str.len().gt(0).all()


def test_run_then_grade(tmp_path, capsys):
    def create(**params):
        question = params["messages"][0]["content"]
        assert "reference" not in params and len(params["messages"]) == 1
        text = "I am not sure." if "Iran" in question else "Here is what happened."
        return NS(content=[NS(type="text", text=text)], stop_reason="end_turn",
                  model=params["model"], usage=NS(input_tokens=1, output_tokens=1))

    model = NS(models=NS(retrieve=lambda _: None), messages=NS(create=create))
    run_anthropic.main(["--prompts", str(HERE / "knowledge_2026.csv"), "--out", str(tmp_path),
                        "--models", "m1"], model)
    judge = Judge()
    kc.main([str(tmp_path / "responses.csv"), str(tmp_path / "graded.csv")],
            client=NS(messages=NS(batches=judge)))
    out = capsys.readouterr().out
    assert "Not fully known by every model: N4\n" in out
    graded = pd.read_csv(tmp_path / "graded.csv")
    assert len(graded) == 9 and (graded["status"] == "ok").all()
