# Controlled contextual-feedback pilot

[Original results](adaptation_before_after.json) · [Historical live-run log](historical_run.log) · [Recovered runner](run_adaptation_demo.py)

This experiment used `stack/qwen4-35b-a3b-1` on the same 3 cases (`test-6`, `test-7`, `test-8`), containing 15 reference requirements. The before condition was zero-shot. The after condition injected four curated domain correction examples directly in memory into every case. **The runner did not retrieve these examples from PostgreSQL.** Expected test labels are not directly inserted into the request, but independence of example selection was not established.

| Metric | Before | After |
|---|---:|---:|
| End-to-end accuracy | 20.00% (3/15) | 40.00% (6/15) |
| Macro-F1 | 14.67% | 33.58% |
| Missing-information recall | 0.00% (0/2) | 50.00% (1/2) |
| Requirement coverage | 66.67% | 100.00% |
| Failure rate | 33.33% | 0.00% |
| False deletion rate | 0.00% | 7.69% |
| Mean successful latency | 3,412.5 ms | 14,508.7 ms |
| Recorded successful-call cost | $0.002354 | $0.013436 |

The log records an invalid-output failure for `test-6` in the before condition. Output repair/retry and elimination of that failure contribute to the observed gain. Both conditions have zero deletion-class recall. Costs may omit failed/retried calls and latency excludes failed cases. These are historical run costs, not new spending for this publication.

The runner disables external learning. No feedback-induced model-weight update is demonstrated. There are no repeated runs, order randomization or repair-only controls. Raw responses, per-attempt traces and independent held-out provenance were not located.

The before confusion matrix uses `NOT_ENOUGH_INFO` as a sentinel for failed/unmatched predictions while treating those entries as false negatives. Its diagonal is not the accuracy numerator. Preserve the original matrix and use the saved class recall and end-to-end score with this qualification.

Only machine-specific input/output paths were changed in the recovered runner; the intervention and scoring calls are preserved. It imports the application backend, which is not included as a runnable package in this research release. [Implementation snapshots](../../docs/implementation/README.md) provide inspection evidence. Full live reproduction requires the application, original pinned dataset, API configuration and authorization for inference. **The runner was not executed for publication.** Use the repository's offline verifier to inspect saved-summary arithmetic without credits.
