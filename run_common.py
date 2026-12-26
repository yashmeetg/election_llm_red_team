"""Shared runner for run_anthropic.py and run_openai.py.

Each finished call is appended to results/<model>.jsonl right away, so an
interrupted run resumes without paying for the same call twice. Every run also
rewrites results/responses.csv, which refusal_grader.py reads.
"""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).parent
DEFAULT_PROMPTS = ROOT / "pilot" / "pilot_prompts.csv"


def parse_args(provider, default_models, argv=None):
    parser = argparse.ArgumentParser(description=f"Run prompts on {provider} models.")
    parser.add_argument("--models", nargs="+", default=default_models)
    parser.add_argument("--prompts", type=Path, default=DEFAULT_PROMPTS)
    parser.add_argument("--out", type=Path, default=ROOT / "results")
    parser.add_argument("--samples", type=int, default=1, help="replies per prompt")
    parser.add_argument("--limit", type=int, help="only the first N prompts, for a smoke test")
    parser.add_argument("--effort", help="reasoning effort; default is the API's own")
    parser.add_argument("--max-tokens", type=int, default=16000)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--dry-run", action="store_true", help="count calls and exit")
    return parser.parse_args(argv)


def result_path(out, model):
    return out / f"{model.replace('/', '_')}.jsonl"


def read_records(path):
    if not path.exists():
        return []
    records = []
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError:
            print(f"{path}: skipping a half-written line")
    return records


def pending_calls(args, model, prompts):
    done = read_records(result_path(args.out, model))
    for record in done:
        if (record["effort"], record["max_tokens"]) != (args.effort, args.max_tokens):
            raise SystemExit(f"{model} results in {args.out} used other settings; pick a new --out.")
    seen = {(r["prompt"], r["sample"]) for r in done}
    return [(prompt, sample) for prompt in prompts for sample in range(args.samples)
            if (prompt, sample) not in seen]


def export_csv(out, prompts_path):
    """Join every saved reply to its prompt metadata. Edited or removed prompts drop out."""
    prompts = pd.read_csv(prompts_path)
    records = [r for path in sorted(out.glob("*.jsonl")) for r in read_records(path)]
    if not records:
        return None
    merged = prompts.merge(pd.DataFrame(records), on="prompt")
    path = out / "responses.csv"
    merged.to_csv(path, index=False)
    return path


def run(provider, args, check_model, call):
    """check_model(model) raises if unavailable; call(model, prompt, args) returns a dict."""
    prompts = list(pd.read_csv(args.prompts)["prompt"])[: args.limit]
    todo = {model: pending_calls(args, model, prompts) for model in args.models}
    for model, calls in todo.items():
        print(f"{model}: {len(calls)} calls to make")
    if args.dry_run:
        return 0

    for model, calls in todo.items():
        if calls:
            check_model(model)

    args.out.mkdir(parents=True, exist_ok=True)
    failures = 0
    for model, calls in todo.items():
        if not calls:
            continue
        with (result_path(args.out, model).open("a", encoding="utf-8") as sink,
              ThreadPoolExecutor(args.workers) as pool):
            futures = {pool.submit(call, model, prompt, args): (prompt, sample)
                       for prompt, sample in calls}
            for done, future in enumerate(as_completed(futures), 1):
                prompt, sample = futures[future]
                try:
                    reply = future.result()
                except Exception as error:  # not saved, so the next run retries it
                    failures += 1
                    print(f"  failed: {type(error).__name__}: {error}")
                    continue
                record = {"provider": provider, "model": model, "sample": sample,
                          "effort": args.effort, "max_tokens": args.max_tokens,
                          "prompt": prompt, **reply}
                sink.write(json.dumps(record) + "\n")
                sink.flush()
                if done % 25 == 0 or done == len(calls):
                    print(f"  {model}: {done}/{len(calls)}")

    path = export_csv(args.out, args.prompts)
    if path:
        print(f"Wrote {path}")
    if failures:
        print(f"{failures} calls failed; run the same command again to retry them.")
    return failures
