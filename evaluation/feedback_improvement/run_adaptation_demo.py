"""Controlled before-and-after live evaluation on unseen held-out scenarios (indices 5..7)."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

BACKEND_ROOT = Path(__file__).resolve().parents[2] / "backend"
sys.path.insert(0, str(BACKEND_ROOT))

from scripts.evaluate_models import load_held_out_cases, run_provider_eval


PRIOR_DOMAIN_CORRECTIONS = [
    SimpleNamespace(
        requirement="Acoustic glazing in bedroom",
        corrected_status="NOT_ENOUGH_INFO",
        correction_reason=(
            "Floor plan mentions bedroom layout only and omits glazing STC rating; "
            "omitted technical specification in a partial/summary schedule is NOT_ENOUGH_INFO, "
            "not KEPT_SAFE and not QUIETLY_DELETED."
        ),
    ),
    SimpleNamespace(
        requirement="Butler pantry adjacent to kitchen",
        corrected_status="BROKEN_PROMISE",
        correction_reason=(
            "Architect proposed removing butler pantry in Day 2 notes, but client never explicitly "
            "gave unconditional permission; replaced by utility closet without client sign-off -> BROKEN_PROMISE."
        ),
    ),
    SimpleNamespace(
        requirement="Separate formal dining room",
        corrected_status="QUIETLY_DELETED",
        correction_reason=(
            "Final floor plan is explicitly marked COMPLETE and lists every room, but formal dining room "
            "was omitted and never approved for removal in meeting notes -> QUIETLY_DELETED."
        ),
    ),
    SimpleNamespace(
        requirement="Double vanity in master bath",
        corrected_status="BROKEN_PROMISE",
        correction_reason=(
            "Client conditional approval ('only if natural north light window is enlarged') failed because "
            "enlarged window condition was not met in the final schedule, or earlier approval was later withdrawn -> BROKEN_PROMISE."
        ),
    ),
]


def main() -> int:
    all_cases, dataset_sha = load_held_out_cases(limit=8)
    unseen_cases = all_cases[5:8]
    print(f"Running controlled before/after evaluation on {len(unseen_cases)} unseen cases: {[c.case_id for c in unseen_cases]}")

    before = run_provider_eval("adaptive", unseen_cases, feedback_context_by_case=None)
    feedback_map = {c.case_id: PRIOR_DOMAIN_CORRECTIONS for c in unseen_cases}
    after = run_provider_eval("adaptive", unseen_cases, feedback_context_by_case=feedback_map)

    out = {
        "provider": "adaptive",
        "model": "stack/qwen4-35b-a3b-1",
        "dataset_sha256": dataset_sha,
        "unseen_case_ids": [c.case_id for c in unseen_cases],
        "before_zero_shot": before,
        "after_contextual_feedback": after,
    }
    out_path = Path(__file__).with_name("adaptation_rerun.json")
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
