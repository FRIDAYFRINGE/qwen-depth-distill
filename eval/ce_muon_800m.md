# Evaluation — `ce_muon_800m` (241M, 7L) vs `Qwen2.5-0.5B` (494M, 24L)

## Perplexity (lower is better)

| corpus | metric | student | teacher |
|---|---|---|---|
| wikitext_lm | token ppl | 28.20 | 13.85 |
| wikitext_lm | word ppl | 51.35 | 22.20 |
| wikitext_lm | byte ppl | 2.09 | 1.79 |
| wikitext_lm | bits/byte | 1.0626 | 0.8364 |
| pile_10k | token ppl | 38.26 | 10.22 |
| pile_10k | word ppl | 469.99 | 50.58 |
| pile_10k | byte ppl | 2.51 | 1.80 |
| pile_10k | bits/byte | 1.3251 | 0.8450 |

Scored over: wikitext_lm 284,651 tok / 62 docs; pile_10k 15,392,600 tok / 10,000 docs.

## Benchmarks (0-shot)

| task | n | metric | student | teacher | chance | retention |
|---|---|---|---|---|---|---|
| arc_easy | 2,376 | acc | 50.7% | 64.6% | 25.0% | 64.9% |
| piqa | 1,838 | acc | 61.5% | 70.2% | 50.0% | 57.0% |
| lambada_openai | 5,153 | acc | 23.3% | 52.5% | 0.0% | 44.4% |
| **mean** | | | | | | **55.4%** |

`retention` = (student - chance) / (teacher - chance). Raw ratios overstate retention badly on a task sitting near its chance floor: most of the score is floor, not capability.

LAMBADA perplexity (per target word): student 133.94, teacher 10.57.
