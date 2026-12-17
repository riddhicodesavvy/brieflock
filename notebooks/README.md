# Reproduction notebooks

[reproduce_evaluation.ipynb](reproduce_evaluation.ipynb) is the recovered specialist evaluation notebook, with code outputs and execution counts cleared for publication. It pins the base, adapter and dataset revisions used in evaluation v2 and includes structural data checks, three prompt/model configurations and metric generation.

It downloads model weights and includes GPU generation cells. It was **not executed** for this release. Environment dependencies are installation ranges rather than a fully locked runtime, so a future full generation rerun is not guaranteed to be bitwise identical. The archived evaluation outputs are the evidence for the reported scores.

For a CPU-only, network-free analysis of those existing outputs, run:

```bash
python evaluation/verify_saved_results.py
```

The repository does not conflate an older three-case smoke notebook with the complete 47-case evaluation.
