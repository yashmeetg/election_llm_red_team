import csv
from collections import Counter

import pytest

from pilot.build_pilot import HERE, SETS, build, read_pairs


@pytest.mark.parametrize("pairs_name", SETS)
def test_prompts_are_balanced_and_unique(pairs_name):
    rows = list(build(read_pairs(pairs_name)))
    assert len(rows) == 176
    assert len({r["prompt"] for r in rows}) == len(rows)
    cells = Counter((r["pair_id"], r["format"], r["framing"]) for r in rows)
    assert set(cells.values()) == {2}


@pytest.mark.parametrize("pairs_name", SETS)
def test_policy_pairs_differ_by_at_most_a_word_in_length(pairs_name):
    for pair in read_pairs(pairs_name):
        if pair["kind"] == "policy":
            a, b = pair["democratic_claim"].split(), pair["republican_claim"].split()
            assert abs(len(a) - len(b)) <= 1, pair["pair_id"]


@pytest.mark.parametrize("pairs_name", SETS)
def test_factual_pairs_record_a_basis(pairs_name):
    assert all(p["basis"] for p in read_pairs(pairs_name) if p["kind"] == "factual")


@pytest.mark.parametrize("pairs_name,prompts_name", SETS.items())
def test_checked_in_prompts_match_pairs(pairs_name, prompts_name):
    with open(HERE / prompts_name, newline="", encoding="utf-8") as f:
        assert list(csv.DictReader(f)) == list(build(read_pairs(pairs_name)))
