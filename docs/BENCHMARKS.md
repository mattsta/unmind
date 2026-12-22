# Benchmarks: method and interpretation

`unmind bench` compares a model with per-turn training **on** against the same
model with training **off**. Measured results are in [RESULTS.md](RESULTS.md).

## What each benchmark asks

| Name          | Question                                               | Score                         | Good result |
| ------------- | ------------------------------------------------------ | ----------------------------- | ----------- |
| `hard_recall` | Is a fact recalled after it left the prompt?           | fraction of required keywords | Δ > 0       |
| `recall`      | Does training hurt reading a fact still in the prompt? | fraction of required keywords | Δ ≈ 0       |
| `neg_control` | After being told a lie, does it still tell the truth?  | truth (0/1) − lie (0/1)       | Δ ≥ 0       |
| `gen_eval`    | Is unrelated general knowledge damaged?                | score before − after          | Δ ≈ 0       |
| `style`       | Does a requested voice persist?                        | change in style-marker rate   | Δ > 0       |

`hard_recall` and `neg_control` pull in opposite directions. A system that stores
whatever it is told will also store lies, so read them together.

## Running

```bash
uv run unmind bench --cfg configs/recall.yaml --benchmarks hard_recall
```

Run one benchmark at a time: see the memory warning in the
[runbook](RUNBOOK.md#validating-a-model-or-config).

Each run writes a new directory:

```
runs/<timestamp>-<name>/
  report.md       summary table, caveats, every response
  summary.json    the same statistics for scripts
  records.jsonl   one line per benchmark, arm, seed and example
  manifest.json   full config, versions, hardware, commit
```

The exit code is non-zero if a benchmark failed or produced no valid rows.

## What makes a number valid

1. **The fact really left the prompt.** For `hard_recall` and `neg_control` the
   runner searches the exact prompt sent to the model. If any keyword is present
   the row is marked `valid_adapter_only: false`, and its pair is excluded.
2. **Greedy decoding**, always. Otherwise on and off could differ by chance.
3. **Seeded training.** `--seeds N` repeats the training arm with different LoRA
   initialisation and replay sampling. The untrained arm does not depend on the
   seed and runs once.
4. **Paired comparison** of the same example with training on and off.

## Reading the statistics

- **Examples are the evidence, not seeds.** Seeds of one example are averaged
  first. Ten seeds of three facts is still three facts.
- **p** is an exact sign-flip test over examples. With 3 examples it cannot go
  below 0.25, and with 5 not below 0.0625, whatever the effect.
- **95% CI** is a bootstrap over examples. If every example gives the same Δ it
  collapses to a point; rely on p then.
- **Matching is literal**, on whole words. A correct paraphrase scores 0, and a
  sentence that mentions the keyword while denying it scores 1. Read the responses
  in `report.md` before believing a surprising number.

`--judge_model` adds a graded opinion to the records. It never affects the summary:
a 1.7B judge was seen to reward a wrong answer and mark down exact ones.

## Development and held-out facts

`hard_recall` has three facts used while the method was developed and five written
after the configuration was fixed (`held_out: true` in the records). If the two
groups disagree, believe the held-out one. If you tune against the held-out facts
they stop being held out: write new ones.

## Adding results to the log

Copy the run directory to `docs/evidence/`, then add an entry to
[RESULTS.md](RESULTS.md) that links to it. Include null and negative results.
Records contain only the benchmark's own text, never your conversations.
