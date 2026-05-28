"""DOB and ECB violations lookup."""

from __future__ import annotations

import logging
from datetime import date, datetime

from dob_chatbot.config import get_settings
from dob_chatbot.models import ECBViolation, Violation
from dob_chatbot.tools.socrata import SocrataClient

logger = logging.getLogger(__name__)


def _parse_yyyymmdd(val: str | None) -> date | None:
    """Parse YYYYMMDD date strings used in the violations datasets."""
    if not val or len(val) < 8:
        return None
    try:
        return datetime.strptime(val[:8], "%Y%m%d").date()
    except ValueError:
        logger.debug("Could not parse violation date: %s", val)
        return None


def _normalize_violation(row: dict) -> Violation:
    return Violation(
        bin=str(row.get("bin", "")) or None,
        violation_number=row.get("violation_number"),
        violation_type=row.get("violation_type"),
        violation_category=row.get("violation_category"),
        issue_date=_parse_yyyymmdd(row.get("issue_date")),
        disposition_date=_parse_yyyymmdd(row.get("disposition_date")),
        disposition_comments=row.get("disposition_comments"),
        house_number=row.get("house_number"),
        street=row.get("street"),
    )


def _normalize_ecb(row: dict) -> ECBViolation:
    return ECBViolation(
        bin=str(row.get("bin", "")) or None,
        ecb_violation_number=row.get("ecb_violation_number"),
        ecb_violation_status=row.get("ecb_violation_status"),
        violation_type=row.get("violation_type"),
        violation_description=row.get("violation_description"),
        severity=row.get("severity"),
        issue_date=_parse_yyyymmdd(row.get("issue_date")),
        hearing_date=_parse_yyyymmdd(row.get("hearing_date")),
        penalty_imposed=row.get("penality_imposed"),  # Note: typo in source data
        amount_paid=row.get("amount_paid"),
        balance_due=row.get("balance_due"),
        respondent_name=row.get("respondent_name"),
    )


async def get_violations(bin: str) -> list[Violation]:
    """Fetch DOB-issued violations for a building."""
    settings = get_settings()
    client = SocrataClient()

    rows = await client.query(
        settings.dataset_violations,
        where=f"bin='{bin}'",
        order="issue_date DESC",
        limit=50,
    )

    violations = [_normalize_violation(row) for row in rows]
    logger.info("Found %d DOB violations for BIN %s", len(violations), bin)
    return violations


async def get_ecb_violations(bin: str) -> list[ECBViolation]:
    """Fetch Environmental Control Board violations for a building."""
    settings = get_settings()
    client = SocrataClient()

    rows = await client.query(
        settings.dataset_ecb_violations,
        where=f"bin='{bin}'",
        order="issue_date DESC",
        limit=50,
    )

    violations = [_normalize_ecb(row) for row in rows]
    logger.info("Found %d ECB violations for BIN %s", len(violations), bin)
    return violations
