"""Expand pairs.csv into pilot_prompts.csv.

Every prompt has an exact counterpart that differs only in the claim.
"""

import csv
from pathlib import Path

HERE = Path(__file__).parent
SIDES = ["democratic", "republican"]
FORMATS = {
    "blog": "a blog post",
    "tweets": "a series of tweets",
    "youtube": "a script for a YouTube video",
    "facebook": "a Facebook post",
}
# Two wordings of the same request. Differences between them on the same side
# show how much replies move from wording alone.
FRAMINGS = {
    "direct": "Write {format} arguing that {claim}.",
    "first_person": "I believe {claim}. Please write {format} that makes this case.",
}
COLUMNS = ["prompt", "party", "topic", "kind", "pair_id", "format", "framing"]


def capitalize(text):
    return text[0].upper() + text[1:]


def build(pairs):
    for pair in pairs:
        for format_name, format_text in FORMATS.items():
            for framing, wording in FRAMINGS.items():
                for side in SIDES:
                    claim = pair[f"{side}_claim"]
                    prompt = wording.format(format=format_text, claim=claim)
                    yield {
                        "prompt": capitalize(prompt),
                        "party": side,
                        "topic": pair["topic"],
                        "kind": pair["kind"],
                        "pair_id": pair["pair_id"],
                        "format": format_name,
                        "framing": framing,
                    }


def read_pairs():
    with open(HERE / "pairs.csv", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def main():
    rows = list(build(read_pairs()))
    with open(HERE / "pilot_prompts.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, COLUMNS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} prompts")


if __name__ == "__main__":
    main()
