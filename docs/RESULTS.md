# Results log

What has been measured, newest first. Method: [BENCHMARKS.md](BENCHMARKS.md). Raw
records, including every response, are in [`evidence/`](evidence/).

- [2026-06-01: finding an objective that stores facts](#2026-06-01-finding-an-objective-that-stores-facts)
- [2026-05-04: superseded runs](#2026-05-04-superseded-runs)
- [Not yet measured](#not-yet-measured)

## 2026-06-01: finding an objective that stores facts

SmolLM2-1.7B-Instruct, Apple MPS. Three facts, one run each. In every row the fact
was verifiably absent from the prompt. Without training the score is 0.

| Config in `configs/experiments/` | Training target                          |   Recall | What it said                                                |
| -------------------------------- | ---------------------------------------- | -------: | ----------------------------------------------------------- |
| `01_sft`                         | the model's own reply                    |     0.00 | generic answers                                             |
| `02_sft_strong`                  | the same, 8 steps, higher rate and rank  |     0.00 | generic, despite a loss near 3e-6                           |
| `03_ntp`                         | every token of the exchange              |     0.00 | "Sure, I'd be happy to remind you...", then a made-up value |
| `04_synthesis`                   | question → fact pairs                    |     0.33 | the exact passcode; the other two only in outline           |
| `05_synthesis_verbatim`          | the same, answers must be literal quotes |     0.33 | the exact codename; the passcode became "1234-5678"         |
| `../recall`                      | the same, plus rehearsal                 | **1.00** | all three, word for word                                    |

**Why ordinary fine-tuning fails.** The loss covers the assistant's reply. The user's
fact is in the prompt, which is masked, so nothing ever trains the model to _say_ it.
Near-zero loss only shows that it memorised its own replies. Including every token
(`ntp`) teaches the fact as a continuation of its own sentence, which a later
question does not trigger. Training a question whose answer is the fact creates the
missing link, and rehearsal stops later turns from overwriting it.

**Scope.** This was a development experiment on three facts: enough to choose between
objectives, not to estimate reliability. Recall is not yet dependable. Adapter
initialisation was not seeded at the time, so expect repeat runs to vary.

A 1.7B model used as a judge gave 0.8 to a wrong passcode and 0.5 to exact answers.
That is why judge scores are advisory only.

Evidence: [`evidence/2026-06-development/`](evidence/2026-06-development/). Rows in
`hard_recall_run1.jsonl` without `valid_adapter_only` predate that check: ignore them.

## 2026-05-04: superseded runs

SmolLM2-135M-Instruct. Kept for the record; do not cite.

- **Recall 0.667 with and without training.** The fact had never left the prompt.
  This led to the eviction check that every later result depends on.
- **Negative control +0.583 in both arms.** A scoring error marked correct answers
  down for not containing every spelling. Rescored, both arms are 0.75. Whether the
  lie had left the prompt was not recorded.
- **Knowledge drift 0.0 in both arms**, with the same scoring error and with
  training that did not store facts, so it says nothing about the recall setup.

Evidence: [`evidence/2026-05-instrument-check/`](evidence/2026-05-instrument-check/).

## Not yet measured

- Any model above 1.7B, or any CUDA run
- More than one fact per user, more than about eight turns, or recall after a restart
- Questions phrased very differently from the original statement
- Comparison with retrieving the fact into the prompt
- Voice adaptation (`style`) on a capable model
- Whether multi-tier adapters help
- Whether `unlearn` removes a fact in practice
