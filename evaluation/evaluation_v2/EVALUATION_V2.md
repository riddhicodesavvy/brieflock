# BriefLock-4B evaluation v2

Smoke-only case limit: None.

Gold labels reviewed: False. Verified held-out split: False.

Diagnostic only unless both statements above are true. The prior 0% semantic scores were affected by format failures and should not be read as proof of zero reasoning ability.

| Metric | Base original | Base prompted | BriefLock prompted |
|---|---:|---:|---:|
| cases | 47 | 47 | 47 |
| requirements | 243 | 243 | 243 |
| strict_json_pct | 0.0 | 70.21 | 0.0 |
| recoverable_json_pct | 0.0 | 72.34 | 97.87 |
| generation_cap_pct | 0.0 | 0.0 | 0.0 |
| requirement_coverage_pct | 0.0 | 71.19 | 97.94 |
| valid_status_coverage_pct | 0.0 | 71.19 | 97.94 |
| end_to_end_status_accuracy_pct | 0.0 | 36.63 | 51.44 |
| conditional_matched_status_accuracy_pct | N/A | 51.45 | 52.52 |
| macro_f1_pct | 0.0 | 34.64 | 44.82 |
| abstention_recall_pct | 0.0 | 7.69 | 12.82 |
| quote_grounding_pct | N/A | 82.8 | 98.96 |
| grounded_evidence_slot_coverage_pct | 0.0 | 59.08 | 94.85 |
| emitted_quotes | 0 | 500 | 672 |
| expected_evidence_slots | 699 | 699 | 699 |
| duplicate_predictions | 0 | 4 | 0 |
| extra_predictions | 0 | 6 | 0 |

Semantic end-to-end scores count unparseable/unmatched requirements as incorrect. Conditional scores apply only to uniquely matched items. Arbitrary prose not semantically scored. Exact quote presence is not proof of relevance. Macro F1 averages only labels present in gold.

