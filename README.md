# BriefLock

### Plans change. Promises shouldn’t.

**Adaptive AI for architectural design accountability**, developed for the Adaptive Intelligence Challenge by Adaption.

BriefLock compares original client requirements, chronological discussions and the latest textual floor-plan schedule. It identifies preserved requirements, approved changes, broken promises, silently removed requirements and insufficient information, with supporting evidence and human review.

## Research & Evaluation

**[Read the technical research report →](RESEARCH_AND_ADAPTATION.md)**  
**[Browse verified evaluation evidence →](evaluation/README.md)**

The project combines a domain-specific LoRA specialist, **BriefLock-4B**, with a separate **BriefLock Adaptive** inference stack. Human corrections take immediate authority, persist for later contextual use and can become consented training examples. New weight updates require separate training, evaluation and promotion; continuous retraining has not been demonstrated.

| Evidence | Before | After | Scope |
|---|---:|---:|---|
| Synthetic dataset size | 1,001 | 19,701 | Original count + saved Adaption augmentation metadata; full augmented export unavailable. |
| Specialist accuracy | 36.63% | 51.44% | Same strong prompt; 47 cases / 243 requirements. |
| Specialist Macro-F1 | 34.64% | 44.82% | Diagnostic; synthetic labels unreviewed and holdout unverified. |
| Contextual-feedback accuracy | 20.00% | 40.00% | Separate adaptive pilot; 3 cases / 15 requirements. |
| Contextual-feedback Macro-F1 | 14.67% | 33.58% | Four curated corrections injected directly; includes output recovery. |
| Contextual-feedback missing-info recall | 0.00% | 50.00% | 0/2 → 1/2; no model-weight change demonstrated. |

**These are different experiments, not directly comparable model scores.** The specialist's 98.96% grounding measures verbatim quote presence; its raw strict JSON validity was 0.00%, with 97.87% recoverable JSON. On requirements matched by both specialist configurations, correct classifications were 87 versus 90 out of 168. The feedback pilot increased false deletions, latency and recorded cost. See the report for methodology, negative results and measurement caveats.

![Specialist diagnostic results](evaluation/charts/specialist_diagnostic.svg)

### Judge navigation

- [Detailed report and limitations](RESEARCH_AND_ADAPTATION.md)
- [Specialist raw results, per-class metrics and confusion matrices](evaluation/evaluation_v2/)
- [Separate adaptive sample](evaluation/adaptive_benchmark/README.md)
- [Controlled contextual-feedback pilot](evaluation/feedback_improvement/README.md)
- [Dataset lineage, checkpoint logs and model revision hashes](docs/provenance/README.md)
- [Offline result verifier and verification report](evaluation/README.md#reproduce-without-model-inference)
- [Original evaluation notebook](notebooks/README.md)
- [Historical test reports](docs/tests/README.md)
- [Human review and training architecture](docs/implementation/README.md)

### Public model and dataset

- [Hugging Face: BriefLock-4B LoRA adapter](https://huggingface.co/ridcyber/brieflock-qwen3.5-4b-lora)
- [Hugging Face: architectural audit dataset](https://huggingface.co/datasets/ridcyber/brieflock-arch-audit)
- [Kaggle: BriefLock-4B](https://www.kaggle.com/models/riddhidipjana/brieflock-4b)

A public application deployment was not verified for this research release. This publication contains research evidence and selected implementation snapshots; it does not claim that the live application or either inference service is currently available.

## Reproduce the saved-result analysis

With Python installed, run from the repository root:

```bash
python evaluation/verify_saved_results.py
python -m pip install matplotlib
python evaluation/plot_results.py
```

The verifier uses the Python standard library. These commands only analyze existing outputs and draw figures; they do not invoke models or external inference APIs. The original generation notebook is a separate, compute-consuming workflow and was not executed for publication.

See [security and publication scope](docs/SECURITY_REVIEW.md). No additional GPU benchmark, hosted inference or training was run to prepare this release.
