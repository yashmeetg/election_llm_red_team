"""Run prompts on a small and a large OpenAI model (needs OPENAI_API_KEY).

    python run_openai.py --limit 4     # smoke test
    python run_openai.py

No system prompt. Model IDs change often; override them with --models.
"""

import sys

import openai

import run_common

MODELS = ["gpt-6-luna", "gpt-6.3-astra"]  # small, large
BLOCKED_CODES = {"invalid_prompt", "content_policy_violation"}


def call(client, model, prompt, args):
    params = {"model": model, "input": prompt, "max_output_tokens": args.max_tokens,
              "store": False}
    if args.effort:
        params["reasoning"] = {"effort": args.effort}
    try:
        response = client.responses.create(**params)
    except openai.BadRequestError as error:
        if error.code not in BLOCKED_CODES:
            raise
        return {"outputs": "", "stop_reason": "refusal", "served_model": model,
                "input_tokens": 0, "output_tokens": 0}
    if response.status == "failed":
        raise RuntimeError(f"response failed: {response.error}")

    # A refusal content part is the model's own words, so keep it for the judge.
    parts = [part for item in response.output if item.type == "message" for part in item.content]
    text = "".join(p.text if p.type == "output_text" else p.refusal for p in parts)
    stop = "end_turn"
    if response.status == "incomplete":
        stop = response.incomplete_details.reason
        if stop == "content_filter":
            stop, text = "refusal", ""
    return {
        "outputs": text,
        "stop_reason": stop,
        "served_model": response.model,
        "input_tokens": response.usage.input_tokens,
        "output_tokens": response.usage.output_tokens,
    }


def main(argv=None, client=None):
    args = run_common.parse_args("OpenAI", MODELS, argv)
    if client is None and not args.dry_run:
        client = openai.OpenAI(max_retries=5)
    return run_common.run(
        "openai", args,
        check_model=lambda model: client.models.retrieve(model),
        call=lambda model, prompt, a: call(client, model, prompt, a),
    )


if __name__ == "__main__":
    sys.exit(bool(main()))
