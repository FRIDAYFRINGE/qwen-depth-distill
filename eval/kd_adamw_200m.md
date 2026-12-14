# Evaluation — `kd_adamw_200m` (241M, 7L)

## Perplexity (lower is better)

| corpus | metric | student |
|---|---|---|
| wikitext_lm | token ppl | 30.18 |
| wikitext_lm | word ppl | 55.62 |
| wikitext_lm | byte ppl | 2.12 |
| wikitext_lm | bits/byte | 1.0842 |
| pile_10k | token ppl | 35.19 |
| pile_10k | word ppl | 408.02 |
| pile_10k | byte ppl | 2.45 |
| pile_10k | bits/byte | 1.2947 |

Scored over: wikitext_lm 284,651 tok / 62 docs; pile_10k 15,392,600 tok / 10,000 docs.

## Benchmarks (0-shot)

| task | n | metric | student | chance | above-chance |
|---|---|---|---|---|---|
| arc_easy | 2,376 | acc | 48.1% | 25.0% | 30.9% |
| piqa | 1,838 | acc | 61.4% | 50.0% | 22.9% |
| lambada_openai | 5,153 | acc | 20.2% | 0.0% | 20.2% |
| **mean** | | | | | **24.7%** |

`above-chance` = (score - chance) / (1 - chance) -- the honest number, since a model that learned nothing still scores at chance. 0% means it is guessing; 100% would be a perfect score.

LAMBADA perplexity (per target word): student 231.10.
