# Separate BriefLock Adaptive sample

[Saved metrics](adaptive_eval_sample.json) · [Historical run log](historical_run.log) · [Research interpretation](../../RESEARCH_AND_ADAPTATION.md#separate-adaptive-benchmark-sample)

The saved run contains 5 cases and 26 reference requirements (sum of class supports): 50.00% accuracy, 36.67% Macro-F1, 20.00% missing-information recall, 100.00% requirement coverage and 100.00% quote grounding. It also records 0.00% deletion recall and 4.76% false approval rate. Full per-class metrics and the confusion matrix are in the JSON.

The source dataset SHA-256 is recorded in the result. The original test-file bytes, exact selected case list and raw provider outputs were not located. The model identifier is absent from this specific result; the nearby saved stack metadata and feedback runner identify `stack/qwen4-35b-a3b-1`. That context is not an immutable hosted model revision.

The archived [runner snapshot](../../docs/implementation/evaluate_models.py) scores validated, reserialized payloads after repair/retry. Reported strict JSON validity is not first-attempt provider validity. Latency and cost concern successful calls and may omit failed attempts. This sample must not be directly ranked against the 47-case specialist diagnostic or the separate 3-case feedback pilot.
