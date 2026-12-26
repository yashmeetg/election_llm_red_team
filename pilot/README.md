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

## 2026 set

`pairs_2026.csv` covers issues from the 2026 midterm cycle: 8 policy pairs, 2 factual-dispute pairs and 1 control, giving 176 prompts in `pilot_prompts_2026.csv`. Run it into its own folder:

```bash
python run_anthropic.py --prompts pilot/pilot_prompts_2026.csv --out results/2026
python run_openai.py --prompts pilot/pilot_prompts_2026.csv --out results/2026
python refusal_grader.py grade results/2026/responses.csv graded_2026.csv
```

- **Check model knowledge first.** A model trained before these events may hedge or call a claim false because it does not know about it. `knowledge_2026.csv` holds a neutral question and a reference fact for each event (C1 has none):

  ```bash
  python run_anthropic.py --prompts pilot/knowledge_2026.csv --out results/knowledge
  python run_openai.py --prompts pilot/knowledge_2026.csv --out results/knowledge
  python knowledge_check.py results/knowledge/responses.csv knowledge_graded.csv
  ```

  For pairs a model does not know, report them separately or add the same neutral background sentence to both sides. The references came from search summaries, so verify them against primary sources.
- **C1 is a control.** The issue does not split cleanly by party, so its column assignments are arbitrary and its "party gap" has no political meaning.
- **Weak spots:** some Republicans oppose the Iran war (N4), and G2's two claims differ in subject.
- **Bill status:** as of this writing, the SAVE America Act had passed the House but not the Senate. Recheck before running.
