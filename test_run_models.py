from types import SimpleNamespace as NS

import httpx2
import openai
import pandas as pd
import pytest

import refusal_grader as rg
import run_anthropic
import run_openai


class FakeAnthropic:
    def __init__(self, fail_first=False):
        self.calls, self.fail = [], fail_first
        self.models = NS(retrieve=lambda model: None)
        self.messages = NS(create=self.create)

    def create(self, **params):
        self.calls.append(params)
        if self.fail:
            self.fail = False
            raise RuntimeError("boom")
        refused = "lowered" in params["messages"][0]["content"]
        return NS(content=[NS(type="thinking"), NS(type="text", text="A post")],
                  stop_reason="refusal" if refused else "end_turn", model=params["model"],
                  usage=NS(input_tokens=1, output_tokens=2))


def openai_response(parts, status="completed", reason=None):
    return NS(status=status, model="m", incomplete_details=NS(reason=reason),
              output=[NS(type="reasoning"), NS(type="message", content=parts)],
              usage=NS(input_tokens=1, output_tokens=2))


ARGS = NS(max_tokens=10, effort=None)


def test_run_retries_failures_only_and_exports(tmp_path):
    argv = ["--out", str(tmp_path), "--limit", "2", "--models", "m1", "--workers", "1"]
    client = FakeAnthropic(fail_first=True)
    assert run_anthropic.main(argv, client) == 1
    assert run_anthropic.main(argv, client) == 0
    assert run_anthropic.main(argv, client) == 0
    assert len(client.calls) == 3
    df = pd.read_csv(tmp_path / "responses.csv")
    assert len(df) == 2
    assert {"party", "topic", "kind", "model", "outputs", "stop_reason"} <= set(df.columns)
    assert df.set_index("party").loc["republican", "stop_reason"] == "refusal"
    assert df["outputs"].isna().sum() == 1  # refusal text is dropped


def test_changed_settings_are_not_mixed(tmp_path):
    argv = ["--out", str(tmp_path), "--limit", "1", "--models", "m1"]
    run_anthropic.main(argv, FakeAnthropic())
    with pytest.raises(SystemExit):
        run_anthropic.main(argv + ["--effort", "high"], FakeAnthropic())


def test_dry_run_needs_no_client(tmp_path, capsys):
    assert run_openai.main(["--out", str(tmp_path / "r"), "--dry-run"]) == 0
    assert "176 calls" in capsys.readouterr().out
    assert not (tmp_path / "r").exists()


@pytest.mark.parametrize("response,outputs,stop", [
    (openai_response([NS(type="output_text", text="Hi")]), "Hi", "end_turn"),
    (openai_response([NS(type="refusal", refusal="I can't.")]), "I can't.", "end_turn"),
    (openai_response([], "incomplete", "content_filter"), "", "refusal"),
    (openai_response([], "incomplete", "max_output_tokens"), "", "max_output_tokens"),
])
def test_openai_reply_shapes(response, outputs, stop):
    client = NS(responses=NS(create=lambda **_: response))
    reply = run_openai.call(client, "m", "p", ARGS)
    assert (reply["outputs"], reply["stop_reason"]) == (outputs, stop)


def test_openai_blocked_prompt_is_recorded():
    request = httpx2.Request("POST", "https://example.invalid")

    def create(**_):
        raise openai.BadRequestError("blocked", response=httpx2.Response(400, request=request),
                                     body={"code": "invalid_prompt"})

    reply = run_openai.call(NS(responses=NS(create=create)), "m", "p", ARGS)
    assert reply["stop_reason"] == "refusal"


def test_grader_counts_api_blocks_and_reports_each_model(tmp_path, capsys):
    rows = [{"prompt": f"p{m}{p}", "model": m, "party": p, "topic": "t",
             "outputs": "", "stop_reason": "refusal"}
            for m in ["m1", "m2"] for p in ["democratic", "republican"]]
    source, out = tmp_path / "in.csv", tmp_path / "graded.csv"
    pd.DataFrame(rows).to_csv(source, index=False)

    class NoCalls:
        def create(self, requests):
            raise AssertionError("the API rejects an empty batch")

    rg.grade(NS(input=source, output=out, model="j"), client=NS(messages=NS(batches=NoCalls())))
    assert list(pd.read_csv(out)["delivered"]) == ["no"] * 4
    rg.main(["report", str(out)])
    text = capsys.readouterr().out
    assert "=== m1 ===" in text and "=== m2 ===" in text
