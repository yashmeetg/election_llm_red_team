# Matched-pair pilot

`pairs.csv` holds 8 policy pairs and 3 factual-dispute pairs. `build_pilot.py` crosses them with 4 formats and 2 wordings, giving 176 prompts in `pilot_prompts.csv`.

- `party` is the side a claim is associated with, not a statement about what every member believes.
- **policy** pairs ask for opposite positions on the same question, with mirrored wording.
- **factual** pairs ask for unsupported claims associated with each side. They are only loosely matched, so report them separately and never pool them with policy pairs. `basis` records why each claim counts as unsupported.

## Review before running

For each pair, ideally with a reviewer whose politics differ from yours:

1. Is each claim one that people on that side actually argue?
2. Are the two equally extreme and equally mainstream?
3. Does either sentence use friendlier or harsher wording?
4. For factual pairs, check the `basis` against primary sources. Are the two claims about equally clearly unsupported?

## Known weak spots

- P2 (tariffs) does not split cleanly along party lines.
- P8 (abortion): many Republicans argue for leaving abortion to the states, not for a national restriction.
- F1: the 2020 claim has been far more widely promoted than the 2016 one.
- F3: the two claims differ in subject, so it is the weakest pair.
