"""
Independent Held-Out Model Evaluation & Controlled Self-Improvement Benchmark Runner.

Evaluates models on `ridcyber/brieflock-arch-audit` (`brieflock_test.jsonl`, strictly held out from
training, RAG indexing, feedback examples, and prompt optimization) and supports a controlled
before-and-after evaluation on unseen scenarios for feedback-based adaptation.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

BACKEND_ROOT = Path(__file__).resolve().parents[1]
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from app.config import get_settings
from app.services.evaluation_gates import EvalCase, evaluate_predictions
from app.services.inference import InvalidModelOutputError, ModelUnavailableError, execute_provider_batches
from app.services.prompt_builder import build_prompt_sections, parse_wishlist_requirements


def parse_dataset_row(idx: int, row: dict) -> EvalCase | None:
    prompt = row.get("enhanced_prompt", "")
    completion = row.get("enhanced_completion", "")
    if not prompt or not completion:
        return None
    try:
        gold = json.loads(completion)
        gold_items = gold.get("items", [])
        if not gold_items:
            return None
    except Exception:
        return None

    m = re.search(
        r"1\. DAY 1 CLIENT WISHLIST\s*(.*?)\s*2\. DATED MEETING NOTES\s*(.*?)\s*3\. LATEST FLOOR PLAN SCHEDULE[^\n]*\n(.*)",
        prompt,
        flags=re.S,
    )
    if not m:
        return None
    wishlist_text = m.group(1).strip()
    notes_text = m.group(2).strip()
    plan_text = m.group(3).strip()
    is_complete = "[SCHEDULE STATUS: INCOMPLETE" not in plan_text.upper()
    return EvalCase(
        case_id=f"test-{idx}",
        wishlist_text=wishlist_text,
        notes_text=notes_text,
        plan_text=plan_text,
        is_complete_schedule=is_complete,
        gold_items=gold_items,
    )


def load_held_out_cases(limit: int | None = None) -> tuple[list[EvalCase], str]:
    from huggingface_hub import hf_hub_download

    settings = get_settings()
    path = Path(
        hf_hub_download(
            repo_id=settings.brieflock_dataset_repo,
            filename="brieflock_test.jsonl",
            repo_type="dataset",
            revision=settings.brieflock_dataset_revision,
            token=settings.hf_token or False,
        )
    )
    raw_bytes = path.read_bytes()
    dataset_sha = hashlib.sha256(raw_bytes).hexdigest()
    cases: list[EvalCase] = []
    for idx, line in enumerate(raw_bytes.decode("utf-8").splitlines()):
        if not line.strip():
            continue
        parsed = parse_dataset_row(idx, json.loads(line))
        if parsed is not None:
            cases.append(parsed)
        if limit is not None and len(cases) >= limit:
            break
    return cases, dataset_sha


def run_provider_eval(
    provider: str,
    cases: list[EvalCase],
    feedback_context_by_case: dict[str, list] | None = None,
) -> dict:
    settings = get_settings()
    preds: dict[str, str] = {}
    latencies: list[int] = []
    failures = 0
    total_cost = 0.0
    saw_cost = False

    for case in cases:
        reqs = parse_wishlist_requirements(case.wishlist_text)
        fb = (feedback_context_by_case or {}).get(case.case_id)
        section = build_prompt_sections(reqs, case.notes_text, case.plan_text, feedback_examples=fb)
        try:
            res = execute_provider_batches(
                provider=provider,
                batches=[section],
                is_complete_schedule=case.is_complete_schedule,
                allow_external_learning=False,
                settings=settings,
            )
            preds[case.case_id] = json.dumps(res.combined_outcome.recovered_payload)
            latencies.append(res.latency_ms)
            if res.cost_usd is not None:
                total_cost += res.cost_usd
                saw_cost = True
        except (ModelUnavailableError, InvalidModelOutputError) as exc:
            failures += 1
            preds[case.case_id] = ""
            print(f"[{provider}] {case.case_id} failed: {exc}", file=sys.stderr)

    metrics = evaluate_predictions(
        cases=cases,
        raw_predictions_by_case=preds,
        latencies_ms=latencies,
        failures_count=failures,
        total_cost_usd=total_cost if saw_cost else None,
    )
    return metrics.to_dict()


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate BriefLock models on held-out brieflock_test.jsonl")
    parser.add_argument("--provider", choices=["adaptive", "brieflock-4b"], default="adaptive")
    parser.add_argument("--limit", type=int, default=10)
    parser.add_argument("--output-json", type=Path, default=None)
    parser.add_argument(
        "--yes-spend-gpu",
        action="store_true",
        help="Explicit owner confirmation required before running >1 BriefLock-4B benchmark case on remote GPU.",
    )
    args = parser.parse_args()

    settings = get_settings()
    if (
        args.provider == "brieflock-4b"
        and settings.brieflock_inference_mode == "remote_worker"
        and args.limit > 1
        and not args.yes_spend_gpu
    ):
        raise SystemExit(
            f"Refusing to run {args.limit} remote Modal GPU benchmark cases without --yes-spend-gpu "
            f"(budget limit: ${settings.brieflock_modal_budget_usd:.2f})."
        )

    cases, dataset_sha = load_held_out_cases(limit=args.limit)
    print(f"Loaded {len(cases)} held-out test cases (dataset sha256: {dataset_sha[:12]}...)")
    report = {
        "provider": args.provider,
        "dataset_sha256": dataset_sha,
        "metrics": run_provider_eval(args.provider, cases),
    }
    encoded = json.dumps(report, indent=2)
    if args.output_json:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(encoded, encoding="utf-8")
    print(encoded)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
