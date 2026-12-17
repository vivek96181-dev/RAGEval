# Scoring contract

Each question has one or more positive reference spans. Unspecified grade is 1 (range 1–5). Unannotated passages receive no credit. Dataset import rejects duplicate coordinates. Evaluate the top K in returned order. A hit must cover at least half the reference's characters in the same document. Assign at most one unmatched reference per hit, highest grade first, breaking ties in annotation order. Repeated identical passages consume a rank and earn no additional credit. This conservative rule can penalize long chunks covering multiple facts.

- Precision@K divides credited hits by K, counting missing ranks as misses.
- Recall@K divides credited hits by unique references.
- MRR averages reciprocal first credited rank, zero for a miss.
- nDCG@K uses gain 2^grade − 1 divided by log2(rank + 1), normalized by the best K reference grades in descending order.
- Exact match compares casefolded Unicode word token sequences, ignoring punctuation and whitespace. Token F1 is twice multiset intersection size divided by total token count. Empty sequences compare equal for exact match. Zero denominators score zero.
- Arithmetic means weight questions equally and exclude nulls. Generation disabled means null answer metrics. Failed jobs cannot enter comparisons. Insufficient-context responses are scored as returned.
- Milliseconds use a monotonic clock. Index time includes cache lookup, splitting and vector build on miss. Retrieval includes query embedding and ranking. Generation includes Ollama wait and citation validation. Total covers indexing through answer verification, excluding storage, scoring, optional judge and HTTP transport to the client.
- A citation proves substring presence only. Optional model judgments are subjective, uncalibrated and kept outside aggregates. Missing judgments are unavailable.

## Nexus benchmark and abstention

The field corpus v1 contains two different Orion opening times. The first pilot asked for an unspecified day and expected the weekday answer. Its [pilot output](nexus/ambiguous-v1.json) is preserved. In annotation v1.1 the question explicitly asks for weekdays. The corpus and run settings stayed fixed. The prompt was revised after replaying the separate legacy Orion case so these synthetic examples are development checks, not a held-out evaluation.

In the 22-item annotation set, retrieval quality uses 19 answerable questions. Three unanswerable questions have zero spans. For an unanswerable item a deliberate model abstention scores 1, an answer or rejected citation scores 0. Missing inference remains unavailable. Report abstention separately from retrieval and answer scores. Latency includes all attempted questions for which the timing exists. In the seven-item generation subset, five have answer references and two test abstention.

Citation matching tests verbatim containment, ignoring case. It cannot establish correctness, resolve similar entities or join two passages. A rejected response exposes the original output for inspection. Generation unavailable means no scored answer. The optional model opinion stays separate.
