"""
Level C: Reproducible Warm-Start LoRA Continual Fine-Tuning Pipeline for BriefLock-4B.

Starts from the currently approved BriefLock LoRA adapter (`PeftModel.from_pretrained(..., is_trainable=True)`),
verifies base model provenance (`Qwen/Qwen3.5-4B`), exports PII-redacted train-split feedback mixed with
baseline replay data, and trains a separate candidate adapter version without overwriting incumbent weights.

If CUDA GPU compute or the configured verified-feedback threshold (`BRIEFLOCK_FEEDBACK_THRESHOLD`, default 50)
is unavailable, pending feedback is retained in PostgreSQL and exported cleanly to JSONL for Colab/Kaggle/GPU execution.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

BACKEND_ROOT = Path(__file__).resolve().parents[1]
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from app.config import get_settings
from app.db.models import ModelVersion, TrainingJob, User
from app.db.session import SessionLocal
from app.services.self_learning import build_sft_training_examples, ensure_default_incumbent_model


def main() -> int:
    parser = argparse.ArgumentParser(description="BriefLock-4B Warm-Start LoRA Continual Trainer")
    parser.add_argument("--output-dir", type=Path, default=BACKEND_ROOT / "storage" / "lora_candidates")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--force-below-threshold", action="store_true")
    parser.add_argument("--export-only", action="store_true")
    args = parser.parse_args()

    settings = get_settings()
    db = SessionLocal()
    try:
        incumbent = ensure_default_incumbent_model(db, settings)
        examples, stats = build_sft_training_examples(db, include_baseline_replay=True)
        feedback_count = stats["approved_feedback_rows"]

        args.output_dir.mkdir(parents=True, exist_ok=True)
        dataset_path = args.output_dir / "warm_start_sft_dataset.jsonl"
        with dataset_path.open("w", encoding="utf-8") as f:
            for row in examples:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")

        print(
            f"Prepared {feedback_count} approved train-split feedback rows "
            f"+ {stats['baseline_replay_rows']} baseline replay rows -> {dataset_path}"
        )

        if feedback_count < settings.brieflock_feedback_threshold and not args.force_below_threshold:
            print(
                f"Collecting verified feedback ({feedback_count}/{settings.brieflock_feedback_threshold}). "
                "Pending feedback retained safely in PostgreSQL."
            )
            return 0

        if args.export_only:
            print("Export-only mode selected; skipping weight training.")
            return 0

        import torch
        from peft import PeftConfig, PeftModel
        from transformers import AutoModelForImageTextToText, AutoTokenizer

        if not torch.cuda.is_available():
            print(
                "No CUDA GPU detected on this host (`torch.cuda.is_available() == False`). "
                "Dataset exported; execute this script on a CUDA GPU node, Colab, or Kaggle to train weights."
            )
            return 0

        token_arg = settings.hf_token if settings.hf_token else False
        peft_cfg = PeftConfig.from_pretrained(
            incumbent.hf_repo,
            revision=incumbent.hf_revision,
            token=token_arg,
        )
        if peft_cfg.base_model_name_or_path != settings.brieflock_base_model_id:
            raise RuntimeError(
                f"Provenance mismatch: expected {settings.brieflock_base_model_id}, "
                f"got {peft_cfg.base_model_name_or_path}."
            )

        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        tokenizer = AutoTokenizer.from_pretrained(
            incumbent.hf_repo,
            revision=incumbent.hf_revision,
            token=token_arg,
        )
        base_model = AutoModelForImageTextToText.from_pretrained(
            settings.brieflock_base_model_id,
            revision=settings.brieflock_base_revision,
            token=token_arg,
            torch_dtype=dtype,
            device_map={"": 0},
        )
        trainable_model = PeftModel.from_pretrained(
            base_model,
            incumbent.hf_repo,
            revision=incumbent.hf_revision,
            token=token_arg,
            is_trainable=True,
        )
        trainable_model.print_trainable_parameters()

        # Minimal deterministic SFT loop over verified examples (keeps incumbent untouched)
        optimizer = torch.optim.AdamW(
            [p for p in trainable_model.parameters() if p.requires_grad],
            lr=args.lr,
        )
        trainable_model.train()
        for epoch in range(args.epochs):
            total_loss = 0.0
            for row in examples:
                messages = [
                    {"role": "user", "content": row["prompt"]},
                    {"role": "assistant", "content": row["completion"]},
                ]
                encoded = tokenizer.apply_chat_template(
                    messages,
                    tokenize=True,
                    return_tensors="pt",
                    truncation=True,
                    max_length=settings.brieflock_max_context_tokens,
                ).to(trainable_model.device)
                out = trainable_model(input_ids=encoded, labels=encoded)
                loss = out.loss
                loss.backward()
                optimizer.step()
                optimizer.zero_grad()
                total_loss += float(loss.item())
            print(f"Epoch {epoch + 1}/{args.epochs} avg_loss={total_loss / max(1, len(examples)):.4f}")

        candidate_dir = args.output_dir / "candidate_adapter"
        candidate_dir.mkdir(parents=True, exist_ok=True)
        trainable_model.save_pretrained(str(candidate_dir))
        tokenizer.save_pretrained(str(candidate_dir))
        print(f"Saved candidate adapter to {candidate_dir} (incumbent untouched; requires gate evaluation before promotion).")
        return 0
    finally:
        db.close()


if __name__ == "__main__":
    raise SystemExit(main())
