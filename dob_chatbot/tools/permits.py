"""Permit lookup tools for legacy BIS and DOB NOW datasets."""

from __future__ import annotations

import logging
from datetime import date, datetime

from dob_chatbot.config import get_settings
from dob_chatbot.models import Permit, PermitSource
from dob_chatbot.tools.socrata import SocrataClient

logger = logging.getLogger(__name__)


def _parse_legacy_date(val: str | None) -> date | None:
    """Parse MM/DD/YYYY date strings from the legacy BIS dataset."""
    if not val:
        return None
    try:
        return datetime.strptime(val.strip(), "%m/%d/%Y").date()
    except ValueError:
        logger.debug("Could not parse legacy date: %s", val)
        return None


def _parse_iso_date(val: str | None) -> date | None:
    """Parse ISO 8601 datetime strings from DOB NOW (e.g. '2024-03-15T00:00:00.000')."""
    if not val:
        return None
    try:
        return datetime.fromisoformat(val).date()
    except ValueError:
        logger.debug("Could not parse ISO date: %s", val)
        return None


def _normalize_legacy(row: dict) -> Permit:
    """Convert a legacy BIS row to a Permit model.

    Legacy field names use double underscores (e.g. bin__, job__).
    """
    return Permit(
        bin=str(row.get("bin__", row.get("bin", ""))),
        job_number=str(row.get("job__", "")) or None,
        permit_number=str(row.get("permit_si_no", "")) or None,
        permit_type=row.get("permit_type"),
        permit_subtype=row.get("permit_subtype"),
        work_type=row.get("work_type"),
        permit_status=row.get("permit_status"),
        filing_date=_parse_legacy_date(row.get("filing_date")),
        issuance_date=_parse_legacy_date(row.get("issuance_date")),
        expiration_date=_parse_legacy_date(row.get("expiration_date")),
        job_start_date=_parse_legacy_date(row.get("job_start_date")),
        borough=row.get("borough"),
        house_number=str(row.get("house__", row.get("house", ""))) or None,
        street_name=row.get("street_name"),
        source=PermitSource.LEGACY_BIS,
    )


def _normalize_dobnow(row: dict) -> Permit:
    """Convert a DOB NOW row to a Permit model.

    DOB NOW uses different field names and ISO date formats.
    permit_status is 'Permit Issued' instead of 'ISSUED'.
    """
    # Normalize permit_status: DOB NOW says "Permit Issued", we store "ISSUED"
    raw_status = row.get("permit_status", "")
    status = "ISSUED" if raw_status == "Permit Issued" else raw_status

    return Permit(
        bin=str(row.get("bin", "")),
        job_number=row.get("job_filing_number"),
        permit_number=row.get("work_permit"),
        permit_type=None,
        permit_subtype=None,
        work_type=row.get("work_type"),
        permit_status=status,
        filing_date=_parse_iso_date(row.get("approved_date")),
        issuance_date=_parse_iso_date(row.get("issued_date")),
        expiration_date=_parse_iso_date(row.get("expired_date")),
        job_start_date=None,
        borough=row.get("borough"),
        house_number=row.get("house_no"),
        street_name=row.get("street_name"),
        source=PermitSource.DOB_NOW,
    )


async def get_permits(
    bin: str,
    *,
    active_only: bool = False,
    since: date | None = None,
) -> list[Permit]:
    """Fetch permits from both legacy BIS and DOB NOW, merged and sorted.

    Args:
        bin: Building Identification Number.
        active_only: If True, return only currently active permits.
        since: If set, only return permits issued on or after this date.
    """
    settings = get_settings()
    client = SocrataClient()

    # Build where clauses — field names differ between datasets
    legacy_where = f"bin__='{bin}'"
    dobnow_where = f"bin='{bin}'"

    if since:
        legacy_where += f" AND issuance_date >= '{since:%m/%d/%Y}'"
        dobnow_where += f" AND issued_date >= '{since.isoformat()}'"

    # Query both datasets concurrently
    import asyncio

    legacy_task = client.query(
        settings.dataset_permits_legacy,
        where=legacy_where,
        order="issuance_date DESC",
        limit=50,
    )
    dobnow_task = client.query(
        settings.dataset_permits_dobnow,
        where=dobnow_where,
        order="issued_date DESC",
        limit=50,
    )

    legacy_rows, dobnow_rows = await asyncio.gather(
        legacy_task, dobnow_task, return_exceptions=True
    )

    permits: list[Permit] = []

    if isinstance(legacy_rows, list):
        for row in legacy_rows:
            permits.append(_normalize_legacy(row))
    else:
        logger.error("Legacy permits query failed: %s", legacy_rows)

    if isinstance(dobnow_rows, list):
        for row in dobnow_rows:
            permits.append(_normalize_dobnow(row))
    else:
        logger.error("DOB NOW permits query failed: %s", dobnow_rows)

    if active_only:
        permits = [p for p in permits if p.is_active]

    # Sort newest first by issuance date
    permits.sort(
        key=lambda p: p.issuance_date or date.min,
        reverse=True,
    )

    logger.info("Found %d permits for BIN %s", len(permits), bin)
    return permits
