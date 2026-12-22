# Roadmap

## Status

| Area                                                      | State                                                                           |
| --------------------------------------------------------- | ------------------------------------------------------------------------------- |
| Turn loop, persistence, streaming, cancellation           | Works, tested                                                                   |
| Fact memory (synthesis + rehearsal)                       | Works in development tests, not yet dependable; see [RESULTS.md](RESULTS.md) |
| Multi-tier adapters, consolidation, snapshots, graduation | Work, tested; benefit over one adapter not measured                             |
| `hf` backend                                              | CUDA, Apple Silicon, CPU. Developed on Apple Silicon                            |
| `unsloth` backend, 4-bit, QLoRA                           | Implemented; not covered by the automated tests                                 |
| `AdapterPool`                                             | Works on its own; not integrated with `Runtime`                                 |
| Unlearning                                                | Raises the loss on the target; whether content is really gone is not measured   |
| `hypernet`, `fast_weights`                                | Research components, untrained                                                  |
| MLX backend                                               | Not implemented                                                                 |

## Open questions

In rough order of importance:

0. **Reliability.** Measure recall and its side effects over many facts and seeds.
1. **Scale.** Does recall hold on 7B+ models, with many facts, over hundreds of
   turns and across sessions? How many facts fit in a rank-r adapter?
2. **Truth.** The mechanism that stores facts stores lies equally well. What should
   decide whether a statement is worth learning?
3. **Cost to everything else.** How does general ability change over thousands of
   updates, and what replay schedule prevents loss?
4. **Phrasing.** Is recall robust to questions unlike the synthesized ones? Would
   several paraphrases per fact help?
5. **Tiers.** Do they beat one adapter with the same number of parameters?
6. **Baselines.** How does this compare with simply retrieving notes into the prompt
   (`generate.memory_top_k`) for the same facts?

## Possible work

- Skip fact synthesis for messages that state no fact. Questions are currently
  distilled too, and their text then competes with real facts in rehearsal. In
  failed recalls the model often recites an earlier question.
- Semantic scoring that can be trusted more than keyword matching.
- `AdapterPool` inside `Runtime`, so switching users does not touch the disk.
- `unlearn` that also removes the question/answer pairs derived from an exchange.
- Limits on stored conversation length.
- A trained hypernetwork as an alternative to per-turn gradient steps.
