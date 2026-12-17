from __future__ import annotations

import re

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.db.models import FeedbackExample


def retrieve_project_feedback(
    db: Session,
    project_id: str,
    owner_id: str,
    query_text: str,
    limit: int = 6,
) -> list[FeedbackExample]:
    """
    Layer 2 immediate feedback memory.
    Strictly scoped to (project_id, owner_id) so unrelated projects NEVER leak private feedback.
    Uses PostgreSQL full-text search (plainto_tsquery + ts_rank) when running on PostgreSQL,
    and deterministic token-overlap ranking on SQLite test runs.
    """
    dialect_name = db.bind.dialect.name if db.bind is not None else "sqlite"

    if dialect_name == "postgresql":
        ts_query = func.plainto_tsquery("english", query_text[:2000])
        ts_vec = func.to_tsvector("english", FeedbackExample.search_text)
        stmt = (
            select(FeedbackExample)
            .where(
                FeedbackExample.project_id == project_id,
                FeedbackExample.owner_id == owner_id,
                ts_vec.op("@@")(ts_query),
            )
            .order_by(func.ts_rank(ts_vec, ts_query).desc(), FeedbackExample.created_at.desc())
            .limit(limit)
        )
        rows = list(db.scalars(stmt))
        if rows:
            return rows

    # Fallback / supplemental recent project-scoped matches
    all_project_rows = list(
        db.scalars(
            select(FeedbackExample)
            .where(
                FeedbackExample.project_id == project_id,
                FeedbackExample.owner_id == owner_id,
            )
            .order_by(FeedbackExample.created_at.desc())
            .limit(50)
        )
    )
    if not all_project_rows:
        return []

    query_tokens = set(re.findall(r"[a-z0-9]{3,}", query_text.casefold()))
    scored: list[tuple[int, FeedbackExample]] = []
    for row in all_project_rows:
        row_tokens = set(re.findall(r"[a-z0-9]{3,}", row.search_text.casefold()))
        overlap = len(query_tokens & row_tokens)
        scored.append((overlap, row))
    scored.sort(key=lambda pair: pair[0], reverse=True)
    return [row for _, row in scored[:limit]]


def find_exact_reusable_decision(
    db: Session,
    project_id: str,
    owner_id: str,
    requirement_hash: str,
    source_fingerprint: str,
) -> FeedbackExample | None:
    """
    Reuses an accepted human decision automatically ONLY when both the normalized
    requirement AND the full source fingerprint (brief + notes + schedule) are unchanged.
    Later revisions yield a new source_fingerprint and require fresh evaluation.
    """
    stmt = (
        select(FeedbackExample)
        .where(
            FeedbackExample.project_id == project_id,
            FeedbackExample.owner_id == owner_id,
            FeedbackExample.requirement_hash == requirement_hash,
            FeedbackExample.source_fingerprint == source_fingerprint,
        )
        .order_by(FeedbackExample.created_at.desc())
        .limit(1)
    )
    return db.scalar(stmt)
