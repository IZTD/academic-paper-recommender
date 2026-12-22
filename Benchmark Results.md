# Improved Academic Paper Recommender Results

Tested on 30 October 2026. The final, untouched evaluation measured **81.32% shared-subject agreement among the top five recommendations**, exceeding the requested 80% point-estimate target. This is a supervised subject-aware retrieval system and a category-agreement proxy, not human-rated relevance accuracy. The original project remains preserved separately.

## Final comparison

All methods used the same 1,000 final queries and all 36,163 candidate papers. Missing candidate labels count as no match. Results were independently recomputed directly from the CSV and saved recommendation indices.

| Method | Matching recommendations out of 5,000 | Subject agreement among top five |
|---|---:|---:|
| Upgraded supervised model | 4,066 | 81.32% |
| Original unsupervised TF-IDF model | 2,771 | 55.42% |
| Title-only TF-IDF baseline | 2,554 | 51.08% |

The improvement over the original is **25.90 percentage points**, or **46.73% relative**. The query-bootstrap 95% interval for the upgraded score is **79.12%–83.58%**; the paired gain interval is **23.90–27.86 percentage points**. The point estimate clears 80%; this interval does not establish that the population score is at least 80% with 95% confidence. The baseline differs from the earlier 56.58% because this is a new, separate query set; both versions were rerun on precisely these same queries.

At least one result shared a subject for **89.7%** of upgraded queries, versus **91.0%** for the original. Optimizing agreement across all five results can trade off this query-level hit measure. This result does not establish improved human relevance, user satisfaction, or superiority on every metric. Missing-label candidates among the 5,000 results: upgraded **1**, original **761**, title-only **920**. Candidate training metadata is explicitly used by the upgrade, unlike the original unsupervised system.

Median core score-calculation plus ranking time was **19.12 ms**, with **20.66 ms p95** over 1,000 queries. This includes on-demand sparse cosine scores. It excludes model fitting, screen rendering, Streamlit rerun time, and network delay. The earlier 0.009-second cached-row timing has a different scope and is not a fair speed comparator. Timing was measured on the same Apple M4 / 16 GB machine with one native numerical thread.

## What changed

1. `recommender.py:62`: titles and keywords receive more weight; word bigrams, sublinear TF-IDF, and accent normalization improve the text representation. Vocabulary fitting uses training records only.
2. `recommender.py:66`: a one-vs-rest linear SVM learns subject patterns using only labeled training papers. Every query subject is predicted from text, even when the CSV contains its true category.
3. `recommender.py:80`: labeled training candidates use observed metadata; withheld and unlabeled candidates use predicted profiles. This is additional supervision, disclosed rather than presented as an unsupervised gain.
4. `recommender.py:90`: sparse, on-demand cosine scoring replaces the original 10.46 GB dense pairwise matrix.
5. `recommender.py:92`: subject-aware reranking combines lexical scores with the predicted query topic; development selected C=2.0, topic weight=2.0, title weight=3, keyword weight=2.
6. `recommender.py:95`: self-exclusion uses the actual query ID; keyword filters match literal text globally before top-five truncation, fixing the original first-49-candidates and regex behavior.
7. `recommender.py:20`: metadata aliases restore publication-name and author-count handling in the original app.
8. `app.py:33`: cache signatures include the selected configuration and model content so replacements invalidate the in-memory index. Matching integrity hashes are checked before loading the locally produced frozen model.
9. `partitions.py:7` and `evaluate.py`: grouped, deterministic splits isolate development and final query groups. One final duplicate sibling is also withheld from fitting and development judgments.

`docs/app-changes.diff` contains the original-versus-upgraded application diff. The new core engine is in `recommender.py`; the original supplied app is preserved at `../academic-paper-benchmark/source/app.py`.

## Evaluation controls

The split seed is 20261031. There are 34,662 training rows, 500 development queries, and 1,000 final queries. A normalized-title/full-text duplicate sibling adds one more withheld record. The development/final query groups do not overlap training; previous benchmark query groups were excluded from new query selection. All candidates stay available at retrieval time.

Training candidate metadata is allowed as indexed supervision. No development or final query labels or their duplicate-sibling labels enter model fitting or ranking. Development judgments mask all final-group labels, so development results are a masked selection proxy. The final evaluation restores complete candidate judgments and uses exactly the original shared-subject metric. Test query subjects are compared only after predictions are produced.

Two classifier strengths and six topic weights were compared on development queries. Initial diagnostic passes were superseded by stricter final-group masking after independent review. All final-group masking was fixed and development selection rerun before viewing any final outcome. The selected settings scored 81.8% on the masked development proxy. The model, core source, evaluation source, split source, and partition manifest were hashed before the single final evaluation. The code refuses development reruns after a final result exists. Do not alter/remove this evidence to retune on the final set.

The independent code review found two important issues before the final test: final duplicate-sibling labels in development judgments and selected-model cache invalidation. Both received failing regression tests and fixes before final delivery. Eleven unit/regression tests pass. App integration checks cover the complete corpus and all three Streamlit pages. Replacement datasets should have labels validated before evaluation; tolerant engine label parsing and strict evaluation label parsing differ, but this CSV was checked and contains valid list-valued labels.

## Evidence

- `results/test_results.json`: final score, confidence intervals, timing, frozen hashes, and method disclosure.
- `results/test_recommendations.jsonl`: every final query and all three methods' five recommendations.
- `results/independent_audit.json`: independently recalculated totals and isolation/hash checks.
- `results/split.json`: complete split and duplicate-group memberships.
- `results/selected_config.json`: development experiments and frozen configuration/hashes.
- `results/app_tests.json`: full-corpus Streamlit integration results.
- `tests/`: behavioral, leakage, split, and cache tests.

The 81.32% figure belongs to this improved version created now. It must not be attributed to the original project's historical implementation or described as 81.32% human-assessed recommendation accuracy.
