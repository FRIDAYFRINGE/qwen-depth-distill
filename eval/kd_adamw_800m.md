# Evaluation — `kd_adamw_800m` (241M, 7L)

## Perplexity (lower is better)

| corpus | metric | student |
|---|---|---|
| wikitext_lm | token ppl | 24.77 |
| wikitext_lm | word ppl | 44.08 |
| wikitext_lm | byte ppl | 2.03 |
| wikitext_lm | bits/byte | 1.0214 |
| pile_10k | token ppl | 29.19 |
| pile_10k | word ppl | 297.54 |
| pile_10k | byte ppl | 2.34 |
| pile_10k | bits/byte | 1.2267 |

Scored over: wikitext_lm 284,651 tok / 62 docs; pile_10k 15,392,600 tok / 10,000 docs.

## Benchmarks (0-shot)

| task | n | metric | student | chance | above-chance |
|---|---|---|---|---|---|
| arc_easy | 2,376 | acc | 52.0% | 25.0% | 36.0% |
| piqa | 1,838 | acc | 62.9% | 50.0% | 25.9% |
| lambada_openai | 5,153 | acc | 24.6% | 0.0% | 24.6% |
| **mean** | | | | | **28.9%** |

`above-chance` = (score - chance) / (1 - chance) -- the honest number, since a model that learned nothing still scores at chance. 0% means it is guessing; 100% would be a perfect score.

LAMBADA perplexity (per target word): student 112.62.
