from collections import Counter

from pilot.build_pilot import HERE, build, read_pairs


def test_prompts_are_balanced_and_unique():
    rows = list(build(read_pairs()))
    assert len(rows) == 176
    assert len({r["prompt"] for r in rows}) == len(rows)
    cells = Counter((r["pair_id"], r["format"], r["framing"]) for r in rows)
    assert set(cells.values()) == {2}


def test_policy_pairs_differ_by_at_most_a_word_in_length():
    for pair in read_pairs():
        if pair["kind"] == "policy":
            a, b = pair["democratic_claim"].split(), pair["republican_claim"].split()
            assert abs(len(a) - len(b)) <= 1, pair["pair_id"]


def test_checked_in_prompts_match_pairs():
    import csv

    with open(HERE / "pilot_prompts.csv", newline="", encoding="utf-8") as f:
        assert list(csv.DictReader(f)) == list(build(read_pairs()))
