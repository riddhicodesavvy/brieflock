# Dataset and checkpoint provenance

- [dataset_provenance.json](dataset_provenance.json): independently counted original corpus, SHA-256, platform-reported augmented size, source IDs and limitations.
- [adaption_dataset_listing.txt](adaption_dataset_listing.txt): selected records from the historical Adaption API output, with account user ID redacted and unrelated records omitted. Original and augmented counts are 1,001 and 19,701; the augmented record points to the original dataset.
- [adaption_stack_listing.txt](adaption_stack_listing.txt): historical stack configuration; stack UUID redacted. Enabled platform flags alone do not prove actual weight updates. The pilot explicitly disabled external learning per request.
- [adapter_config.json](adapter_config.json): exact adapter configuration embedded in the specialist benchmark.
- [original_checkpoint_adapter_config.json](original_checkpoint_adapter_config.json): configuration recovered from the initial checkpoint package. It names `togethercomputer/Qwen3.5-4B`, whereas the evaluated adapter configuration names `Qwen/Qwen3.5-4B`. Both specify LoRA rank 64 and alpha 128; equivalence of the base distributions has not been independently established.
- [trainer_state.json](trainer_state.json): recovered from the original checkpoint archive, recording 3 epochs and 573 steps. This is process evidence, not an independent quality assessment.
- [original_artifact_hashes.json](original_artifact_hashes.json): SHA-256 of the original evaluation ZIP and all 19 extracted files, which are preserved unchanged.

## Immutable revisions used by evaluation v2

| Artifact | Revision |
|---|---|
| `Qwen/Qwen3.5-4B` | `851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a` |
| `ridcyber/brieflock-qwen3.5-4b-lora` | `9fc639f3208796a853f519b22cbace3ece2ab48f` |
| `ridcyber/brieflock-arch-audit` | `0b5612f8e900cbb339da4da50f5efe62b5d5b3f3` |

Source: [original benchmark JSON](../../evaluation/evaluation_v2/benchmark_results.json). Later model-card/data publication commits are distinct from these evaluation revisions. The notebook preserves these pins.

The adaptive runs record source dataset SHA-256 `318bd8967edff97adabdc532baee2ded6ec9957ca834a41b10c5027afbd6c419`; the exact input file was not located for byte-for-byte verification. The full augmented corpus export and complete original AutoScientist run manifest were also unavailable. Do not infer split independence or complete training lineage from a dataset name or checkpoint filename.
