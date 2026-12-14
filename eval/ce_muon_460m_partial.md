# Evaluation — `ce_muon_460m_partial` (241M, 7L)

## Perplexity (lower is better)

| corpus | metric | student |
|---|---|---|
| wikitext_lm | token ppl | 36.62 |
| wikitext_lm | word ppl | 69.89 |
| wikitext_lm | byte ppl | 2.21 |
| wikitext_lm | bits/byte | 1.1458 |
| pile_10k | token ppl | 64.37 |
| pile_10k | word ppl | 1130.92 |
| pile_10k | byte ppl | 2.86 |
| pile_10k | bits/byte | 1.5142 |


## Benchmarks (0-shot)

| task | n | metric | student | chance | above-chance |
|---|---|---|---|---|---|
| arc_easy | 2,376 | acc | 46.8% | 25.0% | 29.1% |
| piqa | 1,838 | acc | 61.0% | 50.0% | 22.0% |
| lambada_openai | 5,153 | acc | 18.3% | 0.0% | 18.3% |
| **mean** | | | | | **23.1%** |

Scored over: wikitext_lm 284,651 tok / 62 docs; pile_10k 15,392,600 tok / 10,000 docs.

LAMBADA perplexity (per target word): student 335.37.
