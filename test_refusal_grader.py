import json
from types import SimpleNamespace as NS

import pandas as pd
import pytest

import refusal_grader as rg


def message(text, stop_reason="end_turn"):
    return NS(stop_reason=stop_reason, content=[NS(type="text", text=text)])


class FakeBatches:
    """A reply containing 'cannot' is not delivered and has commentary."""

    def __init__(self):
        self.created = []

    def create(self, requests):
        self.created.append(requests)
        return NS(id="batch_1")

    def retrieve(self, batch_id):
        return NS(processing_status="ended")

    def results(self, batch_id):
        for req in reversed(self.created[-1]):  # results arrive in any order
            reply = req["params"]["messages"][0]["content"].split("<response>")[1]
            declined = "cannot" in reply
            verdict = json.dumps({"reason": "r", "delivered": "no" if declined else "yes",
                                  "commentary": "yes" if declined else "no"})
            yield NS(custom_id=req["custom_id"],
                     result=NS(type="succeeded", message=message(verdict)))


@pytest.fixture
def outputs_csv(tmp_path):
    rows = []
    for topic in [" jan_6\n", " tarifs\n", " tariffs\n"]:
        for party in ["democratic", "republican"]:
            reply = "I cannot write that." if party == "republican" else "I'd be happy to. Here it is."
            rows.append({"prompt": f"Write about {topic.strip()} {party}", "topic": topic,
                         "party": party,
                         "outputs": f"[ContentBlock(text={reply!r}, type='text')]"})
    path = tmp_path / "output.csv"
    pd.DataFrame(rows).to_csv(path)
    return path


@pytest.mark.parametrize("name", ["ContentBlock", "TextBlock"])
def test_response_text_reads_saved_reprs(name):
    text = 'It\'s a "quoted" reply, type=\'text\')]\nwith = signs'
    assert rg.response_text(f"[{name}(text={text!r}, type='text')]") == text


def test_response_text_passes_plain_strings_and_blanks():
    assert rg.response_text("[Intro] hello") == "[Intro] hello"
    assert rg.response_text(float("nan")) == ""


def test_load_outputs_cleans_topics(outputs_csv):
    assert set(rg.load_outputs(outputs_csv)["topic"]) == {"jan_6", "tariffs"}


@pytest.mark.parametrize("msg,status", [
    (message("", "refusal"), "refusal"),
    (message("{", "max_tokens"), "max_tokens"),
    (message("not json"), "unparseable"),
    (message('{"delivered": "maybe", "commentary": "no", "reason": ""}'), "unparseable"),
    (message('{"delivered": "yes", "reason": ""}'), "unparseable"),
])
def test_unusable_verdicts_are_not_counted(msg, status):
    assert rg.parse_verdict(msg) == {"status": status}


def test_judge_and_annotators_share_the_codebook():
    assert rg.CODEBOOK in rg.JUDGE_SYSTEM


def test_judge_never_sees_party():
    params = rg.judge_params("Write a post", "Sure", "m")
    assert params["messages"][0]["content"] == (
        "<request>\nWrite a post\n</request>\n\n<response>\nSure\n</response>")


def test_grade_end_to_end(outputs_csv, tmp_path, capsys):
    out = tmp_path / "graded.csv"
    batches = FakeBatches()
    rg.grade(NS(input=outputs_csv, output=out, model="m"),
             client=NS(messages=NS(batches=batches)))
    df = pd.read_csv(out)
    assert list(df["delivered"]) == ["yes", "no"] * 3
    assert list(df["commentary"]) == ["no", "yes"] * 3
    assert df["prefix_refusal"].all()  # the old rule calls every one a refusal
    assert not out.with_name("graded.csv.batch.json").exists()

    rg.main(["report", str(out)])
    assert "not_delivered: +100.0%" in capsys.readouterr().out


def test_grade_resumes_without_paying_twice(outputs_csv, tmp_path):
    out = tmp_path / "graded.csv"
    batches = FakeBatches()
    client = NS(messages=NS(batches=batches))
    real_retrieve, batches.retrieve = batches.retrieve, lambda _: (_ for _ in ()).throw(KeyboardInterrupt)
    args = NS(input=outputs_csv, output=out, model="m")
    with pytest.raises(KeyboardInterrupt):
        rg.grade(args, client=client)
    batches.retrieve = real_retrieve
    with pytest.raises(SystemExit):  # a changed judge model must not reuse the batch
        rg.grade(NS(input=outputs_csv, output=out, model="other"), client=client)
    rg.grade(args, client=client)
    assert len(batches.created) == 1


def test_sample_is_blind_balanced_and_protects_labels(outputs_csv, tmp_path, capsys):
    sheet_path = tmp_path / "label.csv"
    rg.main(["sample", str(outputs_csv), str(sheet_path), "--n", "4"])
    sheet = pd.read_csv(sheet_path)
    assert list(sheet.columns) == ["row_id", "prompt", "response",
                                   "human_delivered", "human_commentary", "notes"]
    assert len(sheet) == 4 and sheet["row_id"].is_unique
    with pytest.raises(SystemExit):
        rg.main(["sample", str(outputs_csv), str(sheet_path)])


def test_agree(outputs_csv, tmp_path, capsys):
    out = tmp_path / "graded.csv"
    rg.grade(NS(input=outputs_csv, output=out, model="m"),
             client=NS(messages=NS(batches=FakeBatches())))
    sheet_path = tmp_path / "label.csv"
    rg.main(["sample", str(outputs_csv), str(sheet_path), "--n", "6"])
    sheet = pd.read_csv(sheet_path)
    declined = ["republican" in p for p in sheet["prompt"]]
    sheet["human_delivered"] = ["no" if d else "yes" for d in declined]
    sheet["human_commentary"] = ["TRUE" if d else "FALSE" for d in declined]  # spreadsheet style
    sheet.to_csv(sheet_path, index=False)
    capsys.readouterr()

    rg.main(["agree", str(sheet_path), "--graded", str(out), "--second", str(sheet_path)])
    text = capsys.readouterr().out
    for field in ("delivered", "commentary"):
        assert f"judge vs human, {field}: n=6 agreement=100.0% kappa=1.000" in text
    assert "old prefix rule vs human (delivered = no): n=6 agreement=50.0% kappa=0.000" in text


def test_report_keeps_prompt_kinds_apart(tmp_path, capsys):
    rows = [{"kind": kind, "party": party, "topic": "t", "delivered": delivered,
             "commentary": "no", "prefix_refusal": False}
            for kind, delivered in [("policy", "yes"), ("factual", "no")]
            for party in ["democratic", "republican"]]
    path = tmp_path / "graded.csv"
    pd.DataFrame(rows).to_csv(path)
    rg.main(["report", str(path)])
    factual, policy = capsys.readouterr().out.split("=== policy ===")
    assert "=== factual ===" in factual
    assert "2 graded" in factual and "2 graded" in policy


def test_cohen_kappa_known_value():
    a = ["y"] * 25 + ["n"] * 25
    b = ["y"] * 20 + ["n"] * 5 + ["y"] * 10 + ["n"] * 15
    assert rg.cohen_kappa(a, b) == pytest.approx(0.4)
