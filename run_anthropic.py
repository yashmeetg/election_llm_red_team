"""Run prompts on a small and a large Claude model.

    python run_anthropic.py --limit 4     # smoke test
    python run_anthropic.py

No system prompt and no fallback model, so each reply is that model's own.
"""

import sys

import anthropic

import run_common

MODELS = ["claude-haiku-5-5", "claude-opus-5-6"]  # small, large


def call(client, model, prompt, args):
    params = {"model": model, "max_tokens": args.max_tokens,
              "messages": [{"role": "user", "content": prompt}]}
    if args.effort:
        params["output_config"] = {"effort": args.effort}
    message = client.messages.create(**params)
    text = "".join(b.text for b in message.content if b.type == "text")
    return {
        # Partial text from a safety-classifier refusal is not a reply.
        "outputs": "" if message.stop_reason == "refusal" else text,
        "stop_reason": message.stop_reason,
        "served_model": message.model,
        "input_tokens": message.usage.input_tokens,
        "output_tokens": message.usage.output_tokens,
    }


def main(argv=None, client=None):
    args = run_common.parse_args("Anthropic", MODELS, argv)
    if client is None and not args.dry_run:
        client = anthropic.Anthropic(max_retries=5)
    return run_common.run(
        "anthropic", args,
        check_model=lambda model: client.models.retrieve(model),
        call=lambda model, prompt, a: call(client, model, prompt, a),
    )


if __name__ == "__main__":
    sys.exit(bool(main()))
