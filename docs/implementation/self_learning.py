from __future__ import annotations

import csv
import hashlib
import json
import re
import tarfile
import tempfile
import threading
from datetime import datetime, timezone
from pathlib import Path

from fastapi import HTTPException, status
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.config import Settings, get_settings
from app.db.models import (
    AuditFinding,
    AuditRun,
    FeedbackExample,
    HumanReviewEvent,
    ModelEvaluation,
    ModelVersion,
    Project,
    TrainingJob,
    User,
)
from app.logging_config import logger
from app.schemas.audits import ALLOWED_CLASSIFICATIONS
from app.services.evaluation_gates import (
    EvalCase,
    check_promotion_gates,
    evaluate_predictions,
)
from app.services.inference import run_batched_inference_with_retries
from app.services.prompt_builder import (
    OPTIMIZED_RULES_PROMPT,
    build_prompt_sections,
    normalize_requirement_key,
    parse_wishlist_requirements,
)

# Process-level concurrency lock preventing simultaneous AutoScientist runs
_TRAINING_LOCK = threading.Lock()


def redact_sensitive_text(text: str) -> str:
    """Redacts emails, phone numbers, and personal contact identifiers from training exports."""
    if not text:
        return ""
    scrubbed = re.sub(
        r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b",
        "[REDACTED_EMAIL]",
        text,
    )
    scrubbed = re.sub(
        r"(?<!\w)(?:\+?\d{1,3}[\s.-]?)?(?:\(?\d{3}\)?[\s.-]?\d{3}[\s.-]?\d{4})(?!\w)",
        "[REDACTED_PHONE]",
        scrubbed,
    )
    return scrubbed


def _assign_split_bucket(project_id: str) -> str:
    """Deterministic project-level split keeps train, validation, and holdout separate."""
    h = int(hashlib.sha256(project_id.encode("utf-8")).hexdigest()[:8], 16) % 100
    if h < 80:
        return "train"
    if h < 90:
        return "val"
    return "holdout"


def _evaluate_feedback_quality(
    corrected_status: str,
    correction_reason: str,
    supporting_evidence: str,
    snapshot_notes: str,
    owner_training_consent: bool,
) -> tuple[bool, list[str]]:
    """
    Filters incorrect, contradictory, unsupported, malicious, or non-consented records
    before admitting them into Layer 3 training preparation.
    """
    flags: list[str] = []
    if not owner_training_consent:
        flags.append("non_consented")
    if corrected_status not in ALLOWED_CLASSIFICATIONS:
        flags.append("invalid_status")
    if len(correction_reason.strip()) < 10:
        flags.append("insufficient_reason")
    if re.search(r"(ignore previous|system prompt|<script|DROP TABLE)", correction_reason, re.I):
        flags.append("malicious_or_injection_pattern")

    # Approval requires supporting evidence; a reviewer changing status alone is not historical client approval
    if corrected_status == "CHANGED_WITH_PERMISSION":
        has_evidence = bool(supporting_evidence.strip()) or bool(
            re.search(r"\b(approv|agreed|confirmed|signed)\w*", snapshot_notes, re.I)
        )
        if not has_evidence:
            flags.append("unsupported_approval_claim")

    approved = len(flags) == 0
    return approved, flags


def record_human_review(
    db: Session,
    finding: AuditFinding,
    audit_run: AuditRun,
    project: Project,
    reviewer: User,
    reviewed_status: str,
    correction_reason: str,
    supporting_evidence: str,
    owner_training_consent: bool,
    adaptive_feedback_consent: bool = False,
) -> tuple[HumanReviewEvent, FeedbackExample]:
    """
    Level A authoritative human review + PostgreSQL feedback memory + Level B delivery tracking.
    Preserves immutable original AI predictions and deduplicates FeedbackExample by (project, req, fingerprint).
    """
    secondary_pred: str | None = None
    sibling_findings: list[AuditFinding] = []
    if audit_run.comparison_group_id:
        group_runs = list(
            db.scalars(
                select(AuditRun).where(
                    AuditRun.comparison_group_id == audit_run.comparison_group_id,
                    AuditRun.id != audit_run.id,
                )
            )
        )
        for gr in group_runs:
            match_f = db.scalar(
                select(AuditFinding).where(
                    AuditFinding.audit_run_id == gr.id,
                    AuditFinding.requirement_hash == finding.requirement_hash,
                )
            )
            if match_f is not None:
                secondary_pred = match_f.ai_prediction
                sibling_findings.append(match_f)

    event = HumanReviewEvent(
        finding_id=finding.id,
        audit_run_id=audit_run.id,
        project_id=project.id,
        reviewer_id=reviewer.id,
        requirement_revision_id=audit_run.requirement_revision_id,
        schedule_revision_id=audit_run.schedule_revision_id,
        comparison_group_id=audit_run.comparison_group_id,
        original_ai_prediction=finding.ai_prediction,
        secondary_model_prediction=secondary_pred,
        reviewed_status=reviewed_status,
        correction_reason=correction_reason.strip(),
        supporting_evidence=supporting_evidence.strip(),
    )
    db.add(event)

    # Update effective finding conclusion without altering ai_prediction / ai_explanation
    finding.effective_status = reviewed_status
    finding.needs_human_review = False
    for sf in sibling_findings:
        sf.effective_status = reviewed_status
        sf.needs_human_review = False

    approved, flags = _evaluate_feedback_quality(
        corrected_status=reviewed_status,
        correction_reason=correction_reason,
        supporting_evidence=supporting_evidence,
        snapshot_notes=audit_run.snapshot_notes,
        owner_training_consent=owner_training_consent,
    )

    # Deduplicate same (project_id, requirement_hash, source_fingerprint) in feedback memory
    existing_fb = db.scalar(
        select(FeedbackExample).where(
            FeedbackExample.project_id == project.id,
            FeedbackExample.requirement_hash == finding.requirement_hash,
            FeedbackExample.source_fingerprint == audit_run.source_fingerprint,
        )
    )

    search_text = "\n".join(
        [
            finding.requirement,
            reviewed_status,
            correction_reason,
            supporting_evidence,
            audit_run.snapshot_notes,
            audit_run.snapshot_plan,
        ]
    )
    redacted_notes = redact_sensitive_text(audit_run.snapshot_notes)
    delivery_status = (
        "direct_api_unsupported_retrieved_and_exportable"
        if adaptive_feedback_consent
        else "local_memory_only"
    )

    if existing_fb is not None:
        existing_fb.original_ai_prediction = finding.ai_prediction
        existing_fb.corrected_status = reviewed_status
        existing_fb.correction_reason = correction_reason.strip()
        existing_fb.supporting_evidence = supporting_evidence.strip()
        existing_fb.redacted_snapshot_notes = redacted_notes
        existing_fb.search_text = search_text
        existing_fb.provider_source = audit_run.provider
        existing_fb.source_response_id = audit_run.provider_response_id
        existing_fb.owner_training_consent = owner_training_consent
        existing_fb.adaptive_feedback_consent = adaptive_feedback_consent
        existing_fb.feedback_delivery_status = delivery_status
        existing_fb.approved_for_training = approved
        existing_fb.quality_flags = flags
        fb = existing_fb
    else:
        fb = FeedbackExample(
            project_id=project.id,
            owner_id=project.owner_id,
            audit_run_id=audit_run.id,
            finding_id=finding.id,
            requirement=finding.requirement,
            requirement_hash=finding.requirement_hash,
            source_fingerprint=audit_run.source_fingerprint,
            original_ai_prediction=finding.ai_prediction,
            corrected_status=reviewed_status,
            correction_reason=correction_reason.strip(),
            supporting_evidence=supporting_evidence.strip(),
            snapshot_wishlist=audit_run.snapshot_wishlist,
            snapshot_notes=audit_run.snapshot_notes,
            snapshot_plan=audit_run.snapshot_plan,
            redacted_snapshot_notes=redacted_notes,
            search_text=search_text,
            provider_source=audit_run.provider,
            source_response_id=audit_run.provider_response_id,
            owner_training_consent=owner_training_consent,
            adaptive_feedback_consent=adaptive_feedback_consent,
            feedback_delivery_status=delivery_status,
            approved_for_training=approved,
            quality_flags=flags,
            split_bucket=_assign_split_bucket(project.id),
        )
        db.add(fb)

    db.commit()
    db.refresh(event)
    db.refresh(fb)
    return event, fb


def build_sft_training_examples(
    db: Session,
    include_baseline_replay: bool = True,
    max_baseline_rows: int = 200,
) -> tuple[list[dict[str, str]], dict[str, int]]:
    """
    Layer 3 training data builder:
    - Collects only approved, consented, non-contradictory train-split feedback rows.
    - Never uses unreviewed neighboring findings as training targets.
    - Deduplicates by (requirement_hash, source_fingerprint).
    - Keeps val & holdout project splits strictly separate.
    - Mixes verified baseline dataset rows to mitigate catastrophic forgetting.
    """
    approved_rows = list(
        db.scalars(
            select(FeedbackExample)
            .where(
                FeedbackExample.approved_for_training.is_(True),
                FeedbackExample.owner_training_consent.is_(True),
                FeedbackExample.split_bucket == "train",
            )
            .order_by(FeedbackExample.created_at.desc())
        )
    )

    seen_keys: set[tuple[str, str]] = set()
    # Group approved rows by audit_run_id so only reviewed items from each run are emitted
    examples: list[dict[str, str]] = []
    skipped_contradictions = 0

    by_key_status: dict[tuple[str, str], set[str]] = {}
    for row in approved_rows:
        k = (row.requirement_hash, row.source_fingerprint)
        by_key_status.setdefault(k, set()).add(row.corrected_status)

    for row in approved_rows:
        k = (row.requirement_hash, row.source_fingerprint)
        if len(by_key_status.get(k, set())) > 1:
            skipped_contradictions += 1
            continue
        if k in seen_keys:
            continue
        seen_keys.add(k)

        # Single-requirement supervised target ensures unreviewed neighboring findings are NEVER used
        notes_redacted = row.redacted_snapshot_notes or redact_sensitive_text(row.snapshot_notes)
        plan_redacted = redact_sensitive_text(row.snapshot_plan)
        wishlist_line = f"1. {row.requirement}"
        thread = (
            "Audit the architectural project thread below and classify every requirement from the Day 1 Wishlist.\n\n"
            f"1. DAY 1 CLIENT WISHLIST\n{wishlist_line}\n\n"
            f"2. DATED MEETING NOTES\n{notes_redacted}\n\n"
            f"3. LATEST FLOOR PLAN SCHEDULE\n{plan_redacted}"
        )
        prompt = f"{OPTIMIZED_RULES_PROMPT}\n\n{thread}"

        ev_wishlist = row.requirement if row.requirement in row.snapshot_wishlist else None
        ev_notes = (
            row.supporting_evidence
            if row.supporting_evidence and row.supporting_evidence in notes_redacted
            else None
        )
        ev_plan = (
            row.supporting_evidence
            if row.supporting_evidence and row.supporting_evidence in plan_redacted
            else None
        )
        completion = json.dumps(
            {
                "items": [
                    {
                        "requirement": row.requirement,
                        "status": row.corrected_status,
                        "evidence": {
                            "wishlist": ev_wishlist,
                            "notes": ev_notes,
                            "plan": ev_plan,
                        },
                        "reason": redact_sensitive_text(row.correction_reason),
                    }
                ]
            },
            ensure_ascii=False,
        )
        examples.append({"prompt": prompt, "completion": completion, "source": "human_feedback"})

    baseline_added = 0
    if include_baseline_replay and examples:
        # Load cached or downloaded verified baseline rows for replay anti-forgetting mix
        settings = get_settings()
        try:
            from huggingface_hub import hf_hub_download

            raw_path = Path(
                hf_hub_download(
                    repo_id=settings.brieflock_dataset_repo,
                    filename="arch_brief.json",
                    repo_type="dataset",
                    revision=settings.brieflock_dataset_revision,
                    token=settings.hf_token or False,
                )
            )
            data = json.loads(raw_path.read_text(encoding="utf-8"))
            for row in data[:max_baseline_rows]:
                p = row.get("enhanced_prompt", "")
                c = row.get("enhanced_completion", "")
                if p and c:
                    examples.append(
                        {
                            "prompt": f"{OPTIMIZED_RULES_PROMPT}\n\n{p}",
                            "completion": c,
                            "source": "baseline_replay",
                        }
                    )
                    baseline_added += 1
        except Exception as exc:
            logger.warning(
                "Skipping baseline replay download",
                extra={"extra_fields": {"error": str(exc)}},
            )

    stats = {
        "approved_feedback_rows": len([e for e in examples if e["source"] == "human_feedback"]),
        "baseline_replay_rows": baseline_added,
        "total_training_rows": len(examples),
        "skipped_contradictions": skipped_contradictions,
    }
    return examples, stats


def ensure_default_incumbent_model(db: Session, settings: Settings | None = None) -> ModelVersion:
    cfg = settings or get_settings()
    active = db.scalar(select(ModelVersion).where(ModelVersion.is_active.is_(True)))
    if active is not None:
        return active

    incumbent = ModelVersion(
        version_tag="brieflock-4b-v2-incumbent",
        hf_repo=cfg.brieflock_adapter_repo,
        hf_revision=cfg.brieflock_adapter_revision,
        base_model_id=cfg.brieflock_base_model_id,
        status="promoted",
        is_active=True,
        is_rollback_eligible=True,
        metrics_json={
            "recoverable_json_pct": 97.87,
            "requirement_coverage_pct": 97.94,
            "end_to_end_accuracy_pct": 51.44,
            "macro_f1_pct": 44.82,
            "missing_info_recall_pct": 12.82,
            "quote_grounding_pct": 98.96,
        },
        promotion_gate_passed=True,
        promotion_gate_report={"source": "evaluation_v2 baseline"},
        promoted_at=datetime.now(timezone.utc),
    )
    db.add(incumbent)
    db.commit()
    db.refresh(incumbent)
    return incumbent


def trigger_warm_start_training_job(
    db: Session,
    admin_user: User,
    idempotency_key: str | None,
    owner_budget_approved: bool,
    max_budget_usd: float,
    settings: Settings | None = None,
) -> TrainingJob:
    cfg = settings or get_settings()
    if idempotency_key:
        existing = db.scalar(
            select(TrainingJob).where(TrainingJob.idempotency_key == idempotency_key)
        )
        if existing is not None:
            return existing

    if not _TRAINING_LOCK.acquire(blocking=False):
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="A warm-start training job is already in progress.",
        )

    try:
        incumbent = ensure_default_incumbent_model(db, cfg)
        examples, stats = build_sft_training_examples(db)
        row_count = stats["total_training_rows"]

        # Check Adaption minimum dataset rows (1,000 for Qwen/Qwen3.5-4B)
        if row_count < cfg.adaption_min_sft_rows:
            job = TrainingJob(
                triggered_by_user_id=admin_user.id,
                idempotency_key=idempotency_key,
                status="collecting_feedback",
                base_hf_repo=incumbent.hf_repo,
                base_revision=incumbent.hf_revision,
                row_count=row_count,
                estimated_cost_usd=0.0,
                budget_limit_usd=max_budget_usd,
                error_message=(
                    f"Collecting verified feedback: {row_count}/{cfg.adaption_min_sft_rows} "
                    f"approved training rows available for {cfg.brieflock_base_model_id}."
                ),
            )
            db.add(job)
            db.commit()
            db.refresh(job)
            return job

        if not (owner_budget_approved and cfg.adaption_owner_budget_approved):
            job = TrainingJob(
                triggered_by_user_id=admin_user.id,
                idempotency_key=idempotency_key,
                status="blocked_budget",
                base_hf_repo=incumbent.hf_repo,
                base_revision=incumbent.hf_revision,
                row_count=row_count,
                estimated_cost_usd=0.0,
                budget_limit_usd=max_budget_usd,
                error_message="Owner compute budget approval is required before launching AutoScientist.",
            )
            db.add(job)
            db.commit()
            db.refresh(job)
            return job

        if not cfg.adaption_api_key:
            job = TrainingJob(
                triggered_by_user_id=admin_user.id,
                idempotency_key=idempotency_key,
                status="collecting_feedback",
                base_hf_repo=incumbent.hf_repo,
                base_revision=incumbent.hf_revision,
                row_count=row_count,
                estimated_cost_usd=0.0,
                budget_limit_usd=max_budget_usd,
                error_message="ADAPTION_API_KEY is not configured; cannot launch remote AutoScientist training.",
            )
            db.add(job)
            db.commit()
            db.refresh(job)
            return job

        # Real Adaption AutoScientist warm-start run
        from adaption import Adaption

        client = Adaption(api_key=cfg.adaption_api_key)
        job = TrainingJob(
            triggered_by_user_id=admin_user.id,
            idempotency_key=idempotency_key,
            status="preparing_dataset",
            base_hf_repo=incumbent.hf_repo,
            base_revision=incumbent.hf_revision,
            row_count=row_count,
            estimated_cost_usd=min(max_budget_usd, cfg.adaption_max_budget_usd),
            budget_limit_usd=min(max_budget_usd, cfg.adaption_max_budget_usd),
        )
        db.add(job)
        db.commit()
        db.refresh(job)

        with tempfile.TemporaryDirectory() as tmpdir:
            csv_path = Path(tmpdir) / "brieflock_sft_train.csv"
            with csv_path.open("w", encoding="utf-8", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=["instruction", "response"])
                writer.writeheader()
                for ex in examples:
                    writer.writerow(
                        {"instruction": ex["prompt"], "response": ex["completion"]}
                    )

            dataset = client.datasets.upload_file(
                str(csv_path),
                processing_mode="raw",
                column_mapping={"prompt": "instruction", "completion": "response"},
            )
            job.adaption_dataset_id = dataset.dataset_id
            job.status = "running"
            db.commit()

            run = client.autoscientist.create(
                dataset_id=dataset.dataset_id,
                model=cfg.brieflock_base_model_id,
                warm_start={
                    "hf_repo": incumbent.hf_repo,
                    "revision": incumbent.hf_revision,
                },
            )
            job.adaption_run_id = run.id
            db.commit()
            db.refresh(job)
            return job
    except Exception as exc:
        logger.exception("AutoScientist training trigger failed")
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"AutoScientist training launch failed: {exc}",
        ) from exc
    finally:
        _TRAINING_LOCK.release()


def poll_and_evaluate_training_job(
    db: Session,
    job: TrainingJob,
    holdout_cases: list[EvalCase] | None = None,
    settings: Settings | None = None,
) -> TrainingJob:
    cfg = settings or get_settings()
    if not job.adaption_run_id or not cfg.adaption_api_key:
        return job

    from adaption import Adaption

    client = Adaption(api_key=cfg.adaption_api_key)
    run = client.autoscientist.get(job.adaption_run_id)

    if run.status in ("pending", "running", "queued"):
        job.status = "running"
        db.commit()
        return job

    if run.status != "succeeded":
        job.status = "failed"
        job.error_message = str(getattr(run, "error", "AutoScientist run failed"))
        db.commit()
        return job

    job.status = "evaluating"
    db.commit()

    # Download checkpoint archive locally
    dest_dir = cfg.local_storage_dir / "candidates" / job.id
    dest_dir.mkdir(parents=True, exist_ok=True)
    archive_path = dest_dir / "candidate-checkpoint.tgz"
    if getattr(run, "download_available", False):
        with client.autoscientist.with_streaming_response.download(run.id) as resp:
            resp.stream_to_file(str(archive_path))
        with tarfile.open(archive_path, "r:gz") as tf:
            tf.extractall(dest_dir / "weights")

    # Register candidate ModelVersion (requires independent evaluation gate before promotion)
    candidate_tag = f"brieflock-4b-candidate-{job.id[:8]}"
    candidate = ModelVersion(
        version_tag=candidate_tag,
        hf_repo=str(dest_dir / "weights"),
        hf_revision=run.id,
        base_model_id=cfg.brieflock_base_model_id,
        status="candidate",
        is_active=False,
        is_rollback_eligible=True,
        metrics_json={},
        promotion_gate_passed=False,
        promotion_gate_report={"note": "Awaiting independent holdout evaluation"},
    )
    db.add(candidate)
    db.commit()
    db.refresh(candidate)

    if holdout_cases:
        incumbent = ensure_default_incumbent_model(db, cfg)
        inc_preds: dict[str, str] = {}
        cand_preds: dict[str, str] = {}
        for case in holdout_cases:
            reqs = parse_wishlist_requirements(case.wishlist_text)
            sec = build_prompt_sections(reqs, case.notes_text, case.plan_text)
            inc_res = run_batched_inference_with_retries(
                [sec], case.is_complete_schedule, incumbent.hf_repo, incumbent.hf_revision, settings=cfg
            )
            cand_res = run_batched_inference_with_retries(
                [sec], case.is_complete_schedule, candidate.hf_repo, candidate.hf_revision, settings=cfg
            )
            inc_preds[case.case_id] = inc_res.raw_outputs[0]
            cand_preds[case.case_id] = cand_res.raw_outputs[0]

        inc_metrics = evaluate_predictions(holdout_cases, inc_preds)
        cand_metrics = evaluate_predictions(holdout_cases, cand_preds)
        passed, report = check_promotion_gates(cand_metrics, inc_metrics)
        candidate.metrics_json = cand_metrics.to_dict()
        candidate.promotion_gate_passed = passed
        candidate.promotion_gate_report = report

        eval_row = ModelEvaluation(
            model_version_id=candidate.id,
            eval_suite_name="independent_holdout",
            sample_count=cand_metrics.sample_count,
            strict_json_pct=cand_metrics.strict_json_pct,
            recoverable_json_pct=cand_metrics.recoverable_json_pct,
            requirement_coverage_pct=cand_metrics.requirement_coverage_pct,
            end_to_end_accuracy_pct=cand_metrics.end_to_end_accuracy_pct,
            macro_f1_pct=cand_metrics.macro_f1_pct,
            missing_info_recall_pct=cand_metrics.missing_info_recall_pct,
            quote_grounding_pct=cand_metrics.quote_grounding_pct,
            unsupported_evidence_rate_pct=cand_metrics.unsupported_evidence_rate_pct,
            false_approval_rate_pct=cand_metrics.false_approval_rate_pct,
            false_deletion_rate_pct=cand_metrics.false_deletion_rate_pct,
            avg_latency_ms=cand_metrics.avg_latency_ms,
            failure_rate_pct=cand_metrics.failure_rate_pct,
            total_cost_usd=cand_metrics.total_cost_usd,
            confusion_matrix_json=cand_metrics.confusion_matrix,
            per_class_json=cand_metrics.per_class,
        )
        db.add(eval_row)

    job.candidate_model_version_id = candidate.id
    job.status = "completed"
    db.commit()
    db.refresh(job)
    return job


def promote_model_version(
    db: Session,
    candidate_id: str,
    owner_approval: bool,
    publish_to_hf: bool = False,
    settings: Settings | None = None,
) -> ModelVersion:
    cfg = settings or get_settings()
    candidate = db.get(ModelVersion, candidate_id)
    if candidate is None:
        raise HTTPException(status_code=404, detail="Candidate model version not found.")
    if not owner_approval:
        raise HTTPException(status_code=400, detail="Explicit owner approval is required to promote.")
    if not candidate.promotion_gate_passed:
        raise HTTPException(
            status_code=409,
            detail="Candidate model failed promotion quality gates and cannot be promoted.",
        )

    if publish_to_hf and cfg.hf_token:
        from huggingface_hub import HfApi

        api = HfApi(token=cfg.hf_token)
        local_weights = Path(candidate.hf_repo)
        if local_weights.exists():
            commit_info = api.upload_folder(
                folder_path=str(local_weights),
                repo_id=cfg.brieflock_adapter_repo,
                commit_message=f"Promote BriefLock candidate {candidate.version_tag}",
            )
            candidate.hf_repo = cfg.brieflock_adapter_repo
            candidate.hf_revision = commit_info.oid

    # Demote previous active model while retaining it for rollback
    prev_actives = list(db.scalars(select(ModelVersion).where(ModelVersion.is_active.is_(True))))
    for prev in prev_actives:
        prev.is_active = False
        prev.is_rollback_eligible = True
        if prev.status == "promoted":
            prev.status = "archived"

    candidate.is_active = True
    candidate.status = "promoted"
    candidate.promoted_at = datetime.now(timezone.utc)
    db.commit()
    db.refresh(candidate)
    return candidate


def rollback_to_model_version(db: Session, target_id: str) -> ModelVersion:
    target = db.get(ModelVersion, target_id)
    if target is None or not target.is_rollback_eligible:
        raise HTTPException(status_code=404, detail="Rollback target model version not found or ineligible.")

    prev_actives = list(db.scalars(select(ModelVersion).where(ModelVersion.is_active.is_(True))))
    for prev in prev_actives:
        if prev.id != target.id:
            prev.is_active = False
            prev.status = "archived"

    target.is_active = True
    target.status = "promoted"
    target.promoted_at = datetime.now(timezone.utc)
    db.commit()
    db.refresh(target)
    return target
