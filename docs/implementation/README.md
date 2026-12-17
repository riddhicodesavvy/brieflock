# Implementation evidence snapshots

These files are selected snapshots of the existing application's source, retained for research inspection. They are **not a standalone runnable backend package**, and the research publication does not change or deploy the local application.

| Snapshot | Mechanism documented |
|---|---|
| [feedback_memory.py](feedback_memory.py) | Project/owner-scoped retrieval; exact decision reuse requires matching source fingerprints. |
| [self_learning.py](self_learning.py) | Human authority, consent/quality filters, warm-start candidates, model version records, promotion and rollback. |
| [adaption_provider.py](adaption_provider.py) | Hosted inference calls, consent-gated external learning and honest provider errors. |
| [prompt_builder.py](prompt_builder.py) | Five-label instructions and contextual correction prompt construction. |
| [output_validator.py](output_validator.py) | Shared schema, coverage, grounding and incomplete-schedule checks. |
| [evaluation_gates.py](evaluation_gates.py) | Metric definitions and quality gates; note the failed-output confusion-matrix sentinel. |
| [evaluate_models.py](evaluate_models.py) | Adaptive runner, scoring of validated payloads and explicit specialist GPU benchmark guard. |
| [train_warm_start_lora.py](train_warm_start_lora.py) | Candidate warm-start training/export implementation. |

Docstrings that describe a split as held out express the implementation's intended protocol. The located artifacts **do not independently verify** training exclusion. A configured external learning flag or seeded incumbent metric is not evidence of a completed training/promotion experiment. No scripts here were run to generate model outputs for this release.
