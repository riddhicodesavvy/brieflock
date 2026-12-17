from __future__ import annotations

from dataclasses import dataclass, field

from app.schemas.audits import ALLOWED_CLASSIFICATIONS
from app.services.output_validator import validate_model_output
from app.services.prompt_builder import normalize_requirement_key, parse_wishlist_requirements


@dataclass
class EvalCase:
    case_id: str
    wishlist_text: str
    notes_text: str
    plan_text: str
    is_complete_schedule: bool
    gold_items: list[dict]


@dataclass
class EvaluationMetrics:
    sample_count: int
    strict_json_pct: float
    recoverable_json_pct: float
    requirement_coverage_pct: float
    end_to_end_accuracy_pct: float
    macro_f1_pct: float
    missing_info_recall_pct: float
    quote_grounding_pct: float
    unsupported_evidence_rate_pct: float
    false_approval_rate_pct: float
    false_deletion_rate_pct: float
    per_class: dict[str, dict[str, float]]
    confusion_matrix: dict[str, dict[str, int]] = field(default_factory=dict)
    avg_latency_ms: float | None = None
    failure_rate_pct: float = 0.0
    total_cost_usd: float | None = None

    def to_dict(self) -> dict:
        return {
            "sample_count": self.sample_count,
            "strict_json_pct": self.strict_json_pct,
            "recoverable_json_pct": self.recoverable_json_pct,
            "requirement_coverage_pct": self.requirement_coverage_pct,
            "end_to_end_accuracy_pct": self.end_to_end_accuracy_pct,
            "macro_f1_pct": self.macro_f1_pct,
            "missing_info_recall_pct": self.missing_info_recall_pct,
            "quote_grounding_pct": self.quote_grounding_pct,
            "unsupported_evidence_rate_pct": self.unsupported_evidence_rate_pct,
            "false_approval_rate_pct": self.false_approval_rate_pct,
            "false_deletion_rate_pct": self.false_deletion_rate_pct,
            "per_class": self.per_class,
            "confusion_matrix": self.confusion_matrix,
            "avg_latency_ms": self.avg_latency_ms,
            "failure_rate_pct": self.failure_rate_pct,
            "total_cost_usd": self.total_cost_usd,
        }


def _pct(num: int, den: int) -> float:
    return round(100.0 * num / den, 2) if den > 0 else 0.0


def evaluate_predictions(
    cases: list[EvalCase],
    raw_predictions_by_case: dict[str, str],
    latencies_ms: list[int] | None = None,
    failures_count: int = 0,
    total_cost_usd: float | None = None,
) -> EvaluationMetrics:
    """
    Computes complete independent evaluation metrics:
    - accuracy, macro_f1, per-class precision/recall/f1, 5x5 confusion matrix
    - strict & recoverable JSON validity
    - requirement coverage
    - exact quote grounding & unsupported evidence rate
    - missing-info recall, false approval & false deletion rates
    - latency, failure rate & cost
    """
    strict_ok = 0
    recoverable_ok = 0
    total_reqs = 0
    matched_reqs = 0
    correct_reqs = 0
    total_quotes = 0
    grounded_quotes = 0
    unsupported_quotes = 0
    false_approvals = 0
    non_approved_total = 0
    false_deletions = 0
    non_deleted_total = 0

    tp = {c: 0 for c in ALLOWED_CLASSIFICATIONS}
    fp = {c: 0 for c in ALLOWED_CLASSIFICATIONS}
    fn = {c: 0 for c in ALLOWED_CLASSIFICATIONS}
    support = {c: 0 for c in ALLOWED_CLASSIFICATIONS}
    confusion: dict[str, dict[str, int]] = {
        gold: {pred: 0 for pred in ALLOWED_CLASSIFICATIONS}
        for gold in ALLOWED_CLASSIFICATIONS
    }

    for case in cases:
        raw = raw_predictions_by_case.get(case.case_id, "")
        expected_reqs = parse_wishlist_requirements(case.wishlist_text)
        outcome = validate_model_output(
            raw_output=raw,
            expected_requirements=expected_reqs,
            wishlist_section=case.wishlist_text,
            notes_section=case.notes_text,
            plan_section=case.plan_text,
            is_complete_schedule=case.is_complete_schedule,
        )
        if outcome.is_valid_json and not outcome.was_recovered:
            strict_ok += 1
        if outcome.is_valid_json:
            recoverable_ok += 1

        total_quotes += outcome.total_quotes
        unsupported_quotes += outcome.unsupported_quotes
        grounded_quotes += max(0, outcome.total_quotes - outcome.unsupported_quotes)

        pred_by_key = {
            normalize_requirement_key(item.requirement): item for item in outcome.items
        }
        for g in case.gold_items:
            total_reqs += 1
            gold_status = g["status"]
            support[gold_status] += 1
            if gold_status != "CHANGED_WITH_PERMISSION":
                non_approved_total += 1
            if gold_status != "QUIETLY_DELETED":
                non_deleted_total += 1

            pred_item = pred_by_key.get(normalize_requirement_key(g["requirement"]))
            if pred_item is None or pred_item.requirement in outcome.unparsed_requirements:
                fn[gold_status] += 1
                confusion[gold_status]["NOT_ENOUGH_INFO"] += 1
                continue

            matched_reqs += 1
            pred_status = pred_item.status
            if pred_status in confusion[gold_status]:
                confusion[gold_status][pred_status] += 1

            if pred_status == gold_status:
                correct_reqs += 1
                tp[gold_status] += 1
            else:
                fp[pred_status] += 1
                fn[gold_status] += 1
                if pred_status == "CHANGED_WITH_PERMISSION" and gold_status != "CHANGED_WITH_PERMISSION":
                    false_approvals += 1
                if pred_status == "QUIETLY_DELETED" and gold_status != "QUIETLY_DELETED":
                    false_deletions += 1

    per_class: dict[str, dict[str, float]] = {}
    f1s: list[float] = []
    for label in ALLOWED_CLASSIFICATIONS:
        p = (tp[label] / (tp[label] + fp[label])) if (tp[label] + fp[label]) > 0 else 0.0
        r = (tp[label] / (tp[label] + fn[label])) if (tp[label] + fn[label]) > 0 else 0.0
        f1 = (2 * p * r / (p + r)) if (p + r) > 0 else 0.0
        per_class[label] = {
            "precision_pct": round(p * 100.0, 2),
            "recall_pct": round(r * 100.0, 2),
            "f1_pct": round(f1 * 100.0, 2),
            "support": support[label],
        }
        if support[label] > 0:
            f1s.append(f1 * 100.0)

    macro_f1 = round(sum(f1s) / len(f1s), 2) if f1s else 0.0
    avg_latency = (
        round(sum(latencies_ms) / len(latencies_ms), 1)
        if latencies_ms
        else None
    )
    failure_rate = _pct(failures_count, len(cases))

    return EvaluationMetrics(
        sample_count=len(cases),
        strict_json_pct=_pct(strict_ok, len(cases)),
        recoverable_json_pct=_pct(recoverable_ok, len(cases)),
        requirement_coverage_pct=_pct(matched_reqs, total_reqs),
        end_to_end_accuracy_pct=_pct(correct_reqs, total_reqs),
        macro_f1_pct=macro_f1,
        missing_info_recall_pct=per_class["NOT_ENOUGH_INFO"]["recall_pct"],
        quote_grounding_pct=_pct(grounded_quotes, total_quotes),
        unsupported_evidence_rate_pct=_pct(unsupported_quotes, total_quotes),
        false_approval_rate_pct=_pct(false_approvals, non_approved_total),
        false_deletion_rate_pct=_pct(false_deletions, non_deleted_total),
        per_class=per_class,
        confusion_matrix=confusion,
        avg_latency_ms=avg_latency,
        failure_rate_pct=failure_rate,
        total_cost_usd=round(total_cost_usd, 6) if total_cost_usd is not None else None,
    )


def check_promotion_gates(
    candidate: EvaluationMetrics,
    incumbent: EvaluationMetrics,
) -> tuple[bool, dict]:
    """
    Compares candidate vs incumbent on identical independent conditions.
    Rejects candidate if safety, schema, grounding, or accuracy regresses.
    """
    checks = {
        "recoverable_json_min_95": candidate.recoverable_json_pct >= 95.0,
        "coverage_no_regression": candidate.requirement_coverage_pct >= incumbent.requirement_coverage_pct - 1.0,
        "macro_f1_improved_or_maintained": candidate.macro_f1_pct >= incumbent.macro_f1_pct,
        "accuracy_improved_or_maintained": candidate.end_to_end_accuracy_pct >= incumbent.end_to_end_accuracy_pct,
        "missing_info_recall_no_regression": candidate.missing_info_recall_pct >= incumbent.missing_info_recall_pct,
        "false_approval_no_regression": candidate.false_approval_rate_pct <= incumbent.false_approval_rate_pct + 1.0,
        "false_deletion_no_regression": candidate.false_deletion_rate_pct <= incumbent.false_deletion_rate_pct + 1.0,
        "quote_grounding_min_95": candidate.quote_grounding_pct >= 95.0,
        "unsupported_evidence_max_5": candidate.unsupported_evidence_rate_pct <= 5.0,
    }
    passed = all(checks.values())
    return passed, {
        "passed": passed,
        "checks": checks,
        "candidate": candidate.to_dict(),
        "incumbent": incumbent.to_dict(),
    }
