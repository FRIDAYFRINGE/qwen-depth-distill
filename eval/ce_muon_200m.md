# Evaluation — `ce_muon_200M` (241M, 7L) vs `Qwen2.5-0.5B` (494M, 24L)

## Perplexity (lower is better)

| corpus | metric | student | teacher |
|---|---|---|---|
| wikitext_lm | token ppl | 47.40 | 13.85 |
| wikitext_lm | word ppl | 94.75 | 22.20 |
| wikitext_lm | byte ppl | 2.34 | 1.79 |
| wikitext_lm | bits/byte | 1.2279 | 0.8364 |
| pile_10k | token ppl | 71.42 | 10.22 |
| pile_10k | word ppl | 1347.95 | 50.58 |
| pile_10k | byte ppl | 2.93 | 1.80 |
| pile_10k | bits/byte | 1.5521 | 0.8450 |

Scored over: wikitext_lm 284,651 tok / 62 docs; pile_10k 15,392,600 tok / 10,000 docs.

## Benchmarks (0-shot)

| task | n | metric | student | teacher | chance | retention |
|---|---|---|---|---|---|---|
| arc_easy | 2,376 | acc | 43.2% | 64.6% | 25.0% | 46.1% |
| piqa | 1,838 | acc | 58.9% | 70.2% | 50.0% | 43.8% |
| lambada_openai | 5,153 | acc | 13.2% | 52.5% | 0.0% | 25.1% |
| **mean** | | | | | | **38.3%** |

`retention` = (student - chance) / (teacher - chance). Raw ratios overstate retention badly on a task sitting near its chance floor: most of the score is floor, not capability.

LAMBADA perplexity (per target word): student 1055.52, teacher 10.57.
