from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

from pydantic import ValidationError

from app.schemas.audits import ALLOWED_CLASSIFICATIONS, ModelRawItem, ModelRawResponse
from app.services.prompt_builder import normalize_requirement_key


def parse_strict_json(raw: str) -> dict | None:
    if not isinstance(raw, str):
        return None
    try:
        obj = json.loads(raw.strip())
        if isinstance(obj, dict) and isinstance(obj.get("items"), list):
            return obj
    except (ValueError, TypeError):
        return None
    return None


def recover_lenient_json(raw: str) -> tuple[dict | None, bool]:
    """
    1) Try strict JSON parse.
    2) Strip harmless Markdown code fences (```json ... ```) and decode first valid JSON object.
    Never fabricates missing JSON keys or content.
    Returns (parsed_dict, was_recovered_from_fences_or_prose).
    """
    if not isinstance(raw, str) or not raw.strip():
        return None, False

    strict = parse_strict_json(raw)
    if strict is not None:
        return strict, False

    cleaned = re.sub(r"^\s*```(?:json)?\s*", "", raw.strip(), flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*```\s*$", "", cleaned)
    strict_after_fence = parse_strict_json(cleaned)
    if strict_after_fence is not None:
        return strict_after_fence, True

    decoder = json.JSONDecoder()
    for idx, ch in enumerate(cleaned):
        if ch != "{":
            continue
        try:
            obj, _ = decoder.raw_decode(cleaned[idx:])
            if isinstance(obj, dict) and isinstance(obj.get("items"), list):
                return obj, True
        except ValueError:
            continue
    return None, False


def _verify_substring(quote: str | None, source_section: str) -> tuple[str | None, bool]:
    if quote is None:
        return None, True
    q = quote.strip()
    if not q:
        return None, True
    if q in source_section:
        return q, True
    idx = source_section.casefold().find(q.casefold())
    if idx != -1:
        return source_section[idx : idx + len(q)], True
    return None, False


@dataclass
class ValidatedFindingCandidate:
    requirement: str
    status: str
    evidence_wishlist: str | None
    evidence_notes: str | None
    evidence_plan: str | None
    reason: str
    grounding_valid: bool
    needs_human_review: bool


@dataclass
class ValidationOutcome:
    is_valid_json: bool
    was_recovered: bool
    is_partial: bool
    partial_warning: str | None
    unparsed_requirements: list[str]
    items: list[ValidatedFindingCandidate]
    recovered_payload: dict | None
    validation_errors: list[str] = field(default_factory=list)
    order_preserved: bool = True
    total_quotes: int = 0
    unsupported_quotes: int = 0


def validate_model_output(
    raw_output: str,
    expected_requirements: list[str],
    wishlist_section: str,
    notes_section: str,
    plan_section: str,
    is_complete_schedule: bool,
) -> ValidationOutcome:
    """
    Shared deterministic validator for both BriefLock-4B and BriefLock Adaptive:
    - JSON syntax & Pydantic schema validation
    - Exact 5-label enum check
    - Complete requirement coverage, duplicate rejection, and original wishlist ordering
    - Exact verbatim substring grounding check (rejecting fabricated or '...' joined quotes)
    - Incomplete schedule & invented client approval safety guards
    """
    validation_errors: list[str] = []
    parsed, was_recovered = recover_lenient_json(raw_output)
    if parsed is None:
        return ValidationOutcome(
            is_valid_json=False,
            was_recovered=False,
            is_partial=True,
            partial_warning="Model output could not be parsed as valid JSON.",
            unparsed_requirements=list(expected_requirements),
            items=[],
            recovered_payload=None,
            validation_errors=["Output was not a valid JSON object containing an 'items' array."],
            order_preserved=False,
        )

    try:
        validated = ModelRawResponse.model_validate(parsed)
    except ValidationError as exc:
        raw_items = parsed.get("items") if isinstance(parsed, dict) else None
        if not isinstance(raw_items, list):
            return ValidationOutcome(
                is_valid_json=False,
                was_recovered=was_recovered,
                is_partial=True,
                partial_warning="Model JSON did not match required items schema.",
                unparsed_requirements=list(expected_requirements),
                items=[],
                recovered_payload=parsed,
                validation_errors=[f"Invalid items schema: {exc.errors()[0]['msg'] if exc.errors() else 'bad shape'}"],
                order_preserved=False,
            )
        recovered_items: list[ModelRawItem] = []
        for idx_entry, entry in enumerate(raw_items):
            try:
                recovered_items.append(ModelRawItem.model_validate(entry))
            except ValidationError:
                validation_errors.append(f"Item at index {idx_entry} failed schema validation.")
                continue
        if not recovered_items:
            return ValidationOutcome(
                is_valid_json=False,
                was_recovered=was_recovered,
                is_partial=True,
                partial_warning="No valid finding items could be validated.",
                unparsed_requirements=list(expected_requirements),
                items=[],
                recovered_payload=parsed,
                validation_errors=validation_errors or ["All items failed schema validation."],
                order_preserved=False,
            )
        validated = ModelRawResponse(items=recovered_items)

    expected_keys = [normalize_requirement_key(req) for req in expected_requirements]
    returned_keys = [normalize_requirement_key(item.requirement) for item in validated.items]
    order_preserved = returned_keys == expected_keys
    if not order_preserved:
        validation_errors.append("Items were not returned in exact original Day 1 Wishlist order.")

    grouped: dict[str, list[ModelRawItem]] = {}
    for item in validated.items:
        k = normalize_requirement_key(item.requirement)
        grouped.setdefault(k, []).append(item)

    results: list[ValidatedFindingCandidate] = []
    unparsed: list[str] = []
    total_quotes = 0
    unsupported_quotes = 0

    for req in expected_requirements:
        k = normalize_requirement_key(req)
        matches = grouped.get(k, [])
        if len(matches) == 0:
            unparsed.append(req)
            validation_errors.append(f"Missing required item: '{req}'.")
            results.append(
                ValidatedFindingCandidate(
                    requirement=req,
                    status="NOT_ENOUGH_INFO",
                    evidence_wishlist=req if req in wishlist_section else None,
                    evidence_notes=None,
                    evidence_plan=None,
                    reason="Flagged for human review: requirement was omitted from model output.",
                    grounding_valid=False,
                    needs_human_review=True,
                )
            )
            continue

        if len(matches) > 1:
            unparsed.append(req)
            validation_errors.append(f"Duplicate item for requirement: '{req}'.")
            results.append(
                ValidatedFindingCandidate(
                    requirement=req,
                    status="NOT_ENOUGH_INFO",
                    evidence_wishlist=req if req in wishlist_section else None,
                    evidence_notes=None,
                    evidence_plan=None,
                    reason="Flagged for human review: requirement was duplicated in model output.",
                    grounding_valid=False,
                    needs_human_review=True,
                )
            )
            continue

        item = matches[0]
        if item.status not in ALLOWED_CLASSIFICATIONS:
            unparsed.append(req)
            validation_errors.append(f"Invalid status '{item.status}' for '{req}'.")
            results.append(
                ValidatedFindingCandidate(
                    requirement=req,
                    status="NOT_ENOUGH_INFO",
                    evidence_wishlist=None,
                    evidence_notes=None,
                    evidence_plan=None,
                    reason="Flagged for human review: unsupported classification label.",
                    grounding_valid=False,
                    needs_human_review=True,
                )
            )
            continue

        w_q, w_ok = _verify_substring(item.evidence.wishlist, wishlist_section)
        n_q, n_ok = _verify_substring(item.evidence.notes, notes_section)
        p_q, p_ok = _verify_substring(item.evidence.plan, plan_section)

        for raw_q, ok, sec_name in (
            (item.evidence.wishlist, w_ok, "wishlist"),
            (item.evidence.notes, n_ok, "notes"),
            (item.evidence.plan, p_ok, "plan"),
        ):
            if raw_q and raw_q.strip():
                total_quotes += 1
                if not ok:
                    unsupported_quotes += 1
                    validation_errors.append(
                        f"Non-verbatim {sec_name} quotation rejected for '{req}'."
                    )

        grounding_valid = w_ok and n_ok and p_ok
        effective_status = item.status
        needs_review = not grounding_valid
        reason = item.reason.strip()

        if not is_complete_schedule and effective_status == "QUIETLY_DELETED":
            effective_status = "NOT_ENOUGH_INFO"
            needs_review = True
            reason = (
                f"{reason} [Downgraded to NOT_ENOUGH_INFO: final schedule is marked incomplete.]"
            )

        if effective_status == "CHANGED_WITH_PERMISSION" and not n_q:
            needs_review = True
            reason = (
                f"{reason} [Flagged for human review: no verbatim approval quote matched in meeting notes.]"
            )

        results.append(
            ValidatedFindingCandidate(
                requirement=req,
                status=effective_status,
                evidence_wishlist=w_q,
                evidence_notes=n_q,
                evidence_plan=p_q,
                reason=reason,
                grounding_valid=grounding_valid,
                needs_human_review=needs_review,
            )
        )

    is_partial = bool(unparsed) or any(r.needs_human_review for r in results)
    partial_warning = None
    if unparsed:
        partial_warning = (
            f"{len(unparsed)} requirement(s) could not be validated cleanly and were flagged for human review."
        )
    elif any(r.needs_human_review for r in results):
        partial_warning = (
            "One or more findings failed strict grounding or approval checks and are flagged for human review."
        )

    return ValidationOutcome(
        is_valid_json=True,
        was_recovered=was_recovered,
        is_partial=is_partial,
        partial_warning=partial_warning,
        unparsed_requirements=unparsed,
        items=results,
        recovered_payload=parsed,
        validation_errors=validation_errors,
        order_preserved=order_preserved,
        total_quotes=total_quotes,
        unsupported_quotes=unsupported_quotes,
    )
