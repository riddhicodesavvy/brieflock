# Evaluation evidence

This release preserves existing results and adds an offline verifier and plots. No new model benchmark was run. **The specialist diagnostic, adaptive sample and contextual feedback pilot are separate experiments.**

| Directory | Experiment | Sample | Verification level |
|---|---|---|---|
| [evaluation_v2](evaluation_v2/) | Original base prompt, strong base prompt and LoRA + same strong prompt | 47 cases / 243 requirements | Fully recomputed from archived raw outputs; synthetic labels unreviewed; holdout unverified. |
| [adaptive_benchmark](adaptive_benchmark/README.md) | Hosted Adaptive sample | 5 cases / 26 requirements | Saved summaries and historical log; raw provider outputs unavailable. |
| [feedback_improvement](feedback_improvement/README.md) | Zero-shot versus four contextual corrections | 3 cases / 15 requirements | Saved summaries, historical log and runner; raw provider outputs unavailable. |

## Specialist artifacts

All 19 files from `evaluation_v2_20261216_144408_762025.zip` are retained unchanged in [evaluation_v2](evaluation_v2/):

- `benchmark_results.json` and `.csv`: aggregate metrics, strong prompt, decoding settings and immutable revisions.
- `EVALUATION_V2.md`: original diagnostic report.
- `base_original_*`, `base_prompted_*`, `brieflock_prompted_*`: raw predictions (`.jsonl`), per-requirement scores, per-class precision/recall/F1 and confusion matrices (`.csv`).
- `evaluated_test.jsonl` and `candidate_cleaned.jsonl`: evaluated and structurally accepted reference cases.
- `dataset_review.csv` and `excluded_candidates.jsonl`: structural exclusions and remaining annotation flags.

The adapter has **0/47 raw strict JSON** and **46/47 recoverable JSON**, **125/243 correct classifications**, **238/243 requirement coverage**, and **665/672 verbatim grounded quotations**. The strong base has **89/243 correct classifications**. End-to-end scores penalize unmatched requirements; conditional scores have different denominators. Quote presence does not establish semantic relevance.

## Adaptive evidence caveats

The adaptive runner scores `json.dumps(res.combined_outcome.recovered_payload)` after shared validation and bounded repair/retry. Its strict JSON figures are therefore pipeline-output statistics; first-attempt raw JSON statistics are unavailable. Grounding is also measured downstream of validation.

The feedback before-condition matrix maps failed/unmatched items into `NOT_ENOUGH_INFO` while counting them as false negatives. Its diagonal must not be treated as the count of correct predictions. The original result is retained without alteration.

## Reproduce without model inference

```bash
python evaluation/verify_saved_results.py
python -m pip install matplotlib
python evaluation/plot_results.py
```

[verify_saved_results.py](verify_saved_results.py) recomputes every specialist aggregate metric, class metric, matrix cell and requirement score from saved predictions. It checks adaptive summary arithmetic only. The executed result is [verification_report.json](verification_report.json); this is a new offline analysis report, not a new benchmark.

[plot_results.py](plot_results.py) produces separate [specialist](charts/specialist_diagnostic.svg), [contextual feedback](charts/feedback_context.svg) and [dataset](charts/dataset_expansion.svg) charts, with SVG and PNG copies. It reads the saved JSON evidence directly.

The [original reproduction notebook](../notebooks/reproduce_evaluation.ipynb) includes GPU generation and downloads. It was archived, not executed for this publication. [Source hashes](../docs/provenance/original_artifact_hashes.json) establish the integrity of the extracted specialist files. [Historical application tests](../docs/tests/README.md) establish a different kind of evidence and are not model evaluations.
