# BriefLock: Research, Adaptation and Evaluation

**Plans change. Promises shouldn’t.**  
Adaptive AI for architectural design accountability · Adaptive Intelligence Challenge by Adaption  
Research evidence reviewed: 17 December 2026

**Judge navigation:** [Results and raw evidence](evaluation/README.md) · [Offline verification](evaluation/verification_report.json) · [Dataset provenance](docs/provenance/README.md) · [Reproduction notebooks](notebooks/README.md) · [Actual historical tests](docs/tests/README.md)

## Abstract

Architectural revisions can erase the connection between a client's original requirements, subsequent approvals and the delivered design. BriefLock treats this as a longitudinal, evidence-grounded requirement classification task. It combines a domain-specific LoRA specialist, BriefLock-4B, with a separate Adaption hosted inference stack, BriefLock Adaptive, and a persistent human review workflow.

Saved Adaption metadata records dataset expansion from **1,001 to 19,701 examples**. In a synthetic specialist diagnostic, the fine-tuned adapter improved end-to-end requirement accuracy from **36.63% to 51.44%** and Macro-F1 from **34.64% to 44.82%**, relative to the same strongly prompted base model. In a **separate**, small contextual feedback experiment, accuracy rose from **20.00% to 40.00%** across three cases containing fifteen requirements. These findings support further investigation, with substantial qualifications: unreviewed synthetic labels, unverified split independence, output-format effects and incomplete adaptive raw-response retention. They do not establish real-world architectural reliability or continuous model-weight learning.

## 1. The accountability problem

A client requests a closed kitchen, a dedicated home office and a private balcony. Several meetings later, the kitchen is open, the office has disappeared and the records do not clearly establish which changes the client approved. Design change itself is normal; the missing link is an auditable account of what changed, who approved it and what evidence supports that conclusion.

BriefLock compares three textual sources: the original client wishlist, chronological discussions and the latest floor-plan schedule or description. Each original requirement receives a classification, supporting excerpts and a short explanation.

| Label | Interpretation |
|---|---|
| `KEPT_SAFE` | The latest schedule confirms the required features. |
| `CHANGED_WITH_PERMISSION` | A change or removal has explicit client approval. Suggestions and silence are insufficient. |
| `BROKEN_PROMISE` | An unapproved design feature explicitly contradicts the requirement. |
| `QUIETLY_DELETED` | An unapproved feature is absent from a complete schedule. |
| `NOT_ENOUGH_INFO` | Available records lack the information needed to confirm or contradict compliance. |

The evaluated task uses textual schedules. It does not demonstrate drawing-image understanding, geometric verification, building-code compliance or professional adjudication of a contract.

## 2. Dataset development using Adaption

The project used Adaption's Invent a Dataset and augmentation workflow to construct synthetic architectural audit scenarios. They include numeric constraints, tentative and conditional permissions, withdrawn approvals, omitted specifications and unapproved design changes.

| Stage | Examples | Verification |
|---|---:|---|
| Original `arch_brief` | 1,001 | Independently counted in the original local JSON and confirmed by saved Adaption metadata. |
| `arch_brief (augmented)` | 19,701 | Saved Adaption API listing reports `succeeded`, `kind='augmented'` and the original source dataset ID. |

This represents **18,700 additional examples**, approximately **19.68×** the original corpus size. The complete augmented row export was not located, so 19,701 is a verified platform-reported count rather than an independent recount. Corpus size alone establishes neither diversity nor annotation quality. The original platform quality summary stayed at grade B, score 8 before and after its recorded assessment; it is not a downstream accuracy measure.

![Dataset expansion](evaluation/charts/dataset_expansion.svg)

The [provenance manifest](docs/provenance/dataset_provenance.json) records dataset IDs, source relationship, file hashes and pinned evaluation revisions. The public [Hugging Face dataset](https://huggingface.co/datasets/ridcyber/brieflock-arch-audit) must not be assumed to contain the entire augmented corpus. A full initial training configuration linking every augmented row to the evaluated adapter was not located.

For evaluation v2, the archived review contains **50 candidate cases**: **47** structurally accepted and **3** excluded. **10** accepted cases still carry review flags, including ambiguous permission or non-verbatim reference evidence. Structural acceptance is not expert annotation validation, and the saved run explicitly sets `reviewed_labels=false` and `verified_holdout=false`.

## 3. BriefLock-4B: specialist fine-tuning

BriefLock-4B was developed using Adaption AutoScientist and parameter-efficient LoRA fine-tuning. The evaluated adapter declares `Qwen/Qwen3.5-4B` as its base. Its saved configuration specifies **rank 64**, **alpha 128**, dropout approximately **0.05**, and the attention and MLP projection targets listed in [adapter_config.json](docs/provenance/adapter_config.json).

The recovered checkpoint [trainer state](docs/provenance/trainer_state.json) records completion at epoch **3.0**, global step **573**. This is training-process evidence; it is not an independent test result or proof of training/evaluation disjointness. The complete original AutoScientist run manifest was unavailable, so undocumented settings and corpus lineage are not inferred from these logs.

The original checkpoint package names `togethercomputer/Qwen3.5-4B` as its base, while the evaluated published adapter names `Qwen/Qwen3.5-4B`. Both [original](docs/provenance/original_checkpoint_adapter_config.json) and [evaluated](docs/provenance/adapter_config.json) configurations are retained. This provenance difference requires clarification before claiming fully reconstructed training lineage; the reported diagnostic scores refer specifically to the pinned evaluated base and adapter.

The public artifact is a LoRA adapter requiring the compatible base model, rather than a standalone merged model: [Hugging Face model](https://huggingface.co/ridcyber/brieflock-qwen3.5-4b-lora) · [Kaggle model](https://www.kaggle.com/models/riddhidipjana/brieflock-4b).

### Specialist evaluation methodology

The archived run compares the original base prompt, a strongly prompted base, and the adapter using **the same strong prompt**. Decoding is greedy, thinking is disabled, and the maximum generation allowance is **3,072 new tokens**. The comparison covers **47 synthetic cases and 243 reference requirements**. Models share the prompt, but the test set is diagnostic because labels and training exclusion are unverified.

Requirements are matched by normalized text, with duplicates rejected as unique matches. Missing, invalid or unparseable predictions count as incorrect in end-to-end accuracy. Macro-F1 averages the reference-supported classes. Conditional accuracy considers only uniquely matched requirements and therefore uses a different denominator. Quote grounding checks verbatim presence in the corresponding input section, not semantic relevance or correctness of the classification.

### Specialist results

| Metric (%) | Strongly prompted base | BriefLock-4B + same prompt | Change (pp) |
|---|---:|---:|---:|
| End-to-end accuracy | 36.63 | 51.44 | +14.81 |
| Macro-F1 | 34.64 | 44.82 | +10.18 |
| Requirement coverage | 71.19 | 97.94 | +26.75 |
| Conditional matched accuracy | 51.45 | 52.52 | +1.07 |
| Missing-information recall | 7.69 | 12.82 | +5.13 |
| Verbatim quote grounding | 82.80 | 98.96 | +16.16 |
| Grounded reference evidence-slot coverage | 59.08 | 94.85 | +35.77 |
| Raw strict JSON validity | 70.21 | 0.00 | −70.21 |
| Recoverable JSON | 72.34 | 97.87 | +25.53 |

![Specialist diagnostic comparison](evaluation/charts/specialist_diagnostic.svg)

**The headline baseline is the strongly prompted base, not the original prompt configuration.** The original base prompt scored zero under the structured evaluator because its prose responses did not yield recoverable audit JSON. This is not evidence of zero reasoning ability. All three configurations remain in the [original results](evaluation/evaluation_v2/benchmark_results.json).

The adapter classified **125/243** requirements correctly versus **89/243** for the prompted base, covering **238/243** versus **173/243** requirements. All **47** adapter raw outputs failed direct JSON parsing; **46/47** yielded recoverable JSON. Its **665/672** emitted evidence quotations were verbatim grounded. These high grounding and recovery rates must not be described as raw JSON validity or semantic evidence accuracy.

On the **168 requirements matched by both models**, the base classified **87** correctly and the adapter **90** correctly. The end-to-end gain is therefore substantially associated with output coverage and recoverability; these artifacts do not isolate a large improvement in reasoning on an identical matched subset.

| Class | Support | Base precision / recall / F1 (%) | Specialist precision / recall / F1 (%) |
|---|---:|---:|---:|
| `KEPT_SAFE` | 71 | 50.98 / 73.24 / 60.12 | 50.79 / 90.14 / 64.97 |
| `CHANGED_WITH_PERMISSION` | 54 | 61.54 / 29.63 / 40.00 | 69.05 / 53.70 / 60.42 |
| `BROKEN_PROMISE` | 41 | 44.00 / 26.83 / 33.33 | 53.85 / 34.15 / 41.79 |
| `QUIETLY_DELETED` | 38 | 41.18 / 18.42 / 25.45 | 41.94 / 34.21 / 37.68 |
| `NOT_ENOUGH_INFO` | 39 | 100.00 / 7.69 / 14.29 | 38.46 / 12.82 / 19.23 |

Source: original [base per-class CSV](evaluation/evaluation_v2/base_prompted_per_class.csv) and [specialist per-class CSV](evaluation/evaluation_v2/brieflock_prompted_per_class.csv). Confusion matrices retain an `UNMATCHED` column. Missing-information recall remains only **5/39**, and many violations are missed. High `KEPT_SAFE` recall accompanies low precision and should not be interpreted as assurance that a design is compliant.

## 4. BriefLock Adaptive and differences between the systems

BriefLock Adaptive uses the Adaption hosted stack **`stack/qwen4-35b-a3b-1`**, whose saved metadata resolves to **`qwen4-35b-a3b`**. This identifier is a provider-reported model name; no hosted weight revision hash or independent architecture audit was available. Both systems use the same five-label application contract, evidence checks and human review mechanism.

| Dimension | BriefLock-4B | BriefLock Adaptive |
|---|---|---|
| Adaptation mechanism | Domain-specific LoRA parameter updates | Hosted inference with task instructions and contextual corrections |
| Evaluated model identifier | `Qwen/Qwen3.5-4B` + pinned adapter | `stack/qwen4-35b-a3b-1` |
| Persistence of learning | Adapter weights persist until a new version is trained | App-stored feedback can be retrieved into later prompts |
| Immediate human correction | Authoritative reviewed decision | Authoritative reviewed decision |
| Weight-update evidence | Existing trained specialist checkpoint | No feedback-induced hosted weight update demonstrated |
| Evaluation scope here | 47-case diagnostic | Separate 5-case sample and 3-case feedback pilot |

The application supports dual-model disagreement review. The published experiments do not constitute a matched, controlled head-to-head benchmark between these two systems.

### Separate adaptive benchmark sample

The saved [adaptive sample](evaluation/adaptive_benchmark/adaptive_eval_sample.json) covers **5 cases and 26 requirements**, inferred from its class supports. It records **50.00% accuracy**, **36.67% Macro-F1**, **20.00% missing-information recall**, **100.00% requirement coverage**, **100.00% quote grounding** and **0.00% failure rate**. Its per-class scores and confusion matrix are retained. It had **0.00% deletion-class recall** and **4.76% false approval rate**. These are small-sample diagnostic outcomes, not production guarantees.

Its runner scores validated, reserialized output after bounded repair/retry. Consequently its **100.00% strict/recoverable JSON figures describe pipeline outputs**, rather than first-attempt provider JSON. Original provider responses and per-attempt traces were not saved with this summary, preventing independent raw-response rescoring.

## 5. Controlled feedback-informed improvement experiment

The [saved experiment](evaluation/feedback_improvement/adaptation_before_after.json) compares zero-shot and contextual-feedback configurations on the same **3 cases**, identified as `test-6`, `test-7` and `test-8`, containing **15 reference requirements**. The stored source dataset hash is recorded in the JSON and provenance manifest. The runner calls these scenarios unseen; there is no independent proof of freedom from all training, prompt-development or feedback overlap.

The recovered runner supplies **four curated domain corrections directly in memory to every evaluated case**. It does **not** retrieve those corrections from PostgreSQL. The examples concern missing acoustic specifications, unauthorized pantry replacement, deletion from a complete schedule, and conditional or withdrawn approval. The code does not directly insert the test reference answers into the inference prompt, but selection independence and absence of indirect leakage have not been established. This distinction corrects the stronger PostgreSQL retrieval claim in the supplied narrative; database retrieval is an application capability, not the intervention tested here.

| Metric (%) | Before: zero-shot | After: contextual corrections |
|---|---:|---:|
| End-to-end accuracy | 20.00 | 40.00 |
| Macro-F1 | 14.67 | 33.58 |
| Missing-information recall | 0.00 | 50.00 |
| Requirement coverage | 66.67 | 100.00 |
| Validated pipeline strict / recoverable JSON | 66.67 / 66.67 | 100.00 / 100.00 |
| Verbatim quote grounding | 100.00 | 100.00 |
| Failure rate | 33.33 | 0.00 |
| False deletion rate | 0.00 | 7.69 |

![Separate contextual feedback experiment](evaluation/charts/feedback_context.svg)

Correct classifications increased from **3/15 to 6/15**, a **20.00 percentage-point** accuracy increase; Macro-F1 increased **18.91 percentage points**. Missing-information recall improved from **0/2 to 1/2**, so a single requirement accounts for that recall change. Neither condition correctly detected either of the **2 deletion-class requirements**.

Trade-offs are material: recorded mean successful-request latency increased from **3,412.5 ms to 14,508.7 ms**, and recorded total successful-call cost increased from **$0.002354 to $0.013436**. Before-feedback latency excludes the failed case, and the runner can omit failed/retried-call costs; these totals are not a billing reconciliation. The [historical log](evaluation/feedback_improvement/historical_run.log) records a before-condition failure after bounded retries.

### Interpretation and measurement caveats

This is a controlled configuration comparison, but it is a pilot rather than an isolated causal estimate of feedback effectiveness. It has one recorded pass per condition, no randomized order, no repeated seeds, no uncertainty estimate and no feedback-versus-repair ablation. The gain includes recovery from one failed case and may reflect retry behavior, hosted variability, validation guards and contextual corrections together.

The runner passes `allow_external_learning=False`. It does not demonstrate provider-managed self-improvement or any model-weight change. Its strict JSON and grounding statistics apply to validated/reconstructed pipeline output; raw provider generations are unavailable for audit.

There is also a scorer-specific confusion-matrix caveat: failed or unmatched requirements are entered in the `NOT_ENOUGH_INFO` column while counted as false negatives for accuracy and class recall. The before matrix therefore contains a `NOT_ENOUGH_INFO` diagonal entry that is **not a true positive**. Do not recompute before-feedback accuracy from that matrix diagonal. The original JSON is preserved unchanged, and the [verification report](evaluation/verification_report.json) explicitly limits adaptive verification to saved-summary arithmetic.

## 6. Human-in-the-loop learning architecture

The app separates reviewed project truth, contextual adaptation and future training. [Implementation snapshots](docs/implementation/README.md) document the mechanisms; historical test evidence is distinct from current deployment verification.

```mermaid
flowchart TD
    A[Original brief + discussions + latest schedule] --> B[Specialist or Adaptive audit]
    B --> C[Schema, coverage and evidence validation]
    C --> D[Human review and authoritative correction]
    D --> E[Persistent project and owner scoped feedback]
    E --> F[Relevant corrections in later prompts]
    F --> B
    E --> G[Consented, filtered training examples]
    G --> H[Separate candidate LoRA training]
    H --> I[Evaluation and regression gates]
    I --> J[Explicit promotion or rollback]
```

**Level 1 — Human authority.** The reviewed classification takes priority while the original AI prediction and review event remain traceable. Exact automatic decision reuse requires an unchanged normalized requirement and source fingerprint; revised project evidence requires renewed evaluation.

**Level 2 — Contextual adaptation.** Feedback retrieval is scoped to project and owner, using PostgreSQL text search with a token-overlap fallback. Retrieved corrections can enter later inference prompts. External storage, agentic memory and self-improvement flags are gated by consent. A direct provider feedback delivery API is not claimed as verified. The pilot above bypassed database retrieval by injecting curated examples.

**Level 3 — Controlled model-weight updates.** The code contains warm-start LoRA and AutoScientist candidate-training paths, consent and quality filtering, candidate model version records, promotion gates and rollback support. This is implemented infrastructure, with no demonstrated post-feedback model-weight improvement in the located artifacts. Automatic continuous retraining is not established. The incumbent diagnostic baseline is seeded in the implementation; its metadata alone is not an independently executed promotion evaluation.

BriefLock's research contribution is the combination of domain dataset development, a trained specialist, structured evidence validation, dual-model review and a persistent correction loop. The strongest demonstrated effects are improved specialist output coverage and a preliminary contextual feedback signal. The future training loop remains a capability to validate experimentally.

## 7. Reproducibility and evidence integrity

The [evaluation index](evaluation/README.md) separates the experiments and lists all retained evidence. The specialist archive includes raw predictions, evaluated rows, excluded candidates, review flags, requirement-level scores, class metrics, confusion matrices, prompts and revision hashes. Original extracted files were preserved byte-for-byte and have a [SHA-256 manifest](docs/provenance/original_artifact_hashes.json).

Run `python evaluation/verify_saved_results.py` to recompute specialist metrics from the archived outputs without network access, inference or GPU use. It also checks adaptive summary arithmetic, explicitly without claiming unavailable raw-response replication. `python evaluation/plot_results.py` regenerates the figures using matplotlib. The [archived reproduction notebook](notebooks/reproduce_evaluation.ipynb) documents the original generation/scoring workflow and pinned revisions; running its generation cells would consume compute and was not done for this publication.

The historical [17-test passing report](docs/tests/pytest_17_passed.log) also contains a later Alembic executable failure. Earlier regression failures and a later database-unavailable attempt are documented in the test index. These logs are evidence of past runs, not a claim that the current full application suite or a public deployment passed today.

Only research files and selected implementation snapshots are included in this research publication. Local environment files, account credentials, private application records, model binaries and sensitive request logs are excluded. [Publication security notes](docs/SECURITY_REVIEW.md) describe the scan and redactions. No new GPU benchmark, hosted inference or training run was executed for this report.

## 8. Limitations and next research steps

- **Reference reliability:** independently adjudicate synthetic labels with architects, resolve the flagged cases, and distinguish disagreement in ground truth from model error.
- **Split independence:** recover the full augmented export and initial run manifest; deduplicate by project and scenario family before constructing an independently held-out test set.
- **Output robustness:** address the specialist's zero raw strict JSON validity; report first attempt, repaired output and exhausted retries separately.
- **Detection quality:** improve missing-information and deletion recall, approval-condition reasoning and false reassurance from overpredicting `KEPT_SAFE`.
- **Grounding quality:** evaluate quotation relevance and whether evidence entails the decision, beyond substring presence. Retain pre-validation unsupported evidence rather than measuring only sanitized outputs.
- **Feedback causality:** run larger, order-randomized paired experiments with fixed validation/retry policies, retrieval ablations, irrelevant-feedback controls and full raw traces. Report uncertainty at the project level, since requirements within a case are not independent observations.
- **Continual training:** evaluate a consented feedback-trained candidate against the same incumbent on verified independent projects, document regression gates, and demonstrate promotion and rollback before claiming sustained weight-level improvement.
- **Deployment:** no successfully deployed public application URL was verified for this research release. The report does not assert current availability of either hosted inference endpoint.

BriefLock is a research prototype for evidence-supported design review. Its existing evidence supports further development while leaving substantial work in annotation quality, causal evaluation and deployment validation.
