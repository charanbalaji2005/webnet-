# AMRA — Adaptive Multi-Signal Ranking Architecture

## Formulation

For query *q* and candidate *d* with signals sᵢ(q,d) ∈ [0,1] and availability aᵢ(d) ∈ {0,1}:

* gate input  z(q) = [φ(q); ā(q)] where φ(q) is a 16-d query descriptor (8 intent probabilities, 4 temporal probabilities, ambiguity, length, has-digits, keyword count) produced by WebNet-Query, and ā(q) is the availability of each signal for the query.
* weights     w(q) = softmax over available signals of MLP(z(q))   (2 layers, 32 hidden units, dropout 0.1, last layer zero-initialised ⇒ uniform at start)
* per-candidate renormalisation when a candidate lacks a signal: w̃ᵢ(q,d) = wᵢ(q)aᵢ(d) / Σⱼ wⱼ(q)aⱼ(d)
* score       RankingScore(q,d) = Σᵢ w̃ᵢ(q,d) · sᵢ(q,d)
* probability p(q,d) = σ(α·score + β)   (α, β learned ⇒ calibration)
* uncertainty u(q,d) = 0.7·sqrt(Σᵢ w̃ᵢ (sᵢ − score)²) + 0.3·H(w(q))/log S

Training: listwise softmax cross-entropy over each query's candidates (temperature 0.1) + 0.5·BCE on p. Trained on validation-split queries only, with the neural models frozen.

## Signals

| signal | source | cost |
|---|---|---|
| semantic | WebNet-Embed cosine (min-max per query) | cheap |
| keyword | BM25 (min-max per query) | cheap |
| quality | WebNet-Trust quality | cheap (precomputed at indexing) |
| temporal | freshness = 2^(−age/365 d) (inverted for historical intent); unavailable without a date | cheap |
| completeness | passage length / 150 words, clipped | cheap |
| intent | answer-type compatibility (dates for *time*, numbers for *quantity*, names for *person*, …) | cheap |
| evidence | WebNet-Extract best-span confidence | expensive |
| rerank | WebNet-Rank calibrated probability (extension beyond the original seven) | expensive |

## Adaptive inference

1. Score all candidates with cheap signals only.
2. **Early exit**: if the normalised top-1/top-2 margin ≥ 0.25 and p(top-1) ≥ 0.8, return.
3. **Learned candidate selection**: keep candidates with p ≥ 0.05, at least 5 and at most 50.
4. Compute expensive signals for the kept candidates, rescore with all signals, place them above the rest (cascade).

## Evaluation protocol and claims

`webnet evaluate --dataset squad` compares, on identical top-20 candidate sets: RRF order, BM25 only, dense only, fixed 0.5/0.5 hybrid, cross-encoder reranking, uniform fixed weights over all signals, learned *query-independent* weights, AMRA, AMRA without each signal (leave-one-out), and AMRA with cheap signals only — 3 seeds per learned variant, paired permutation test and bootstrap CI against the best baseline and against query-independent weights. Results live in `benchmarks/amra_experiments.json`. A claim that query conditioning helps is only warranted when that comparison is significant; with the small CPU-trained checkpoints in this repository it should be read as a pipeline validation, not as evidence of research novelty.
