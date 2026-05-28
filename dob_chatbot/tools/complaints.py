"""DOB complaints lookup."""

from __future__ import annotations

import logging
from datetime import date, datetime

from dob_chatbot.config import get_settings
from dob_chatbot.models import Complaint
from dob_chatbot.tools.socrata import SocrataClient

logger = logging.getLogger(__name__)


def _parse_date(val: str | None) -> date | None:
    """Parse MM/DD/YYYY date from the complaints dataset."""
    if not val:
        return None
    try:
        return datetime.strptime(val.strip(), "%m/%d/%Y").date()
    except ValueError:
        logger.debug("Could not parse complaint date: %s", val)
        return None


def _normalize(row: dict) -> Complaint:
    return Complaint(
        complaint_number=str(row.get("complaint_number", "")),
        bin=str(row.get("bin", "")) or None,
        status=row.get("status"),
        date_entered=_parse_date(row.get("date_entered")),
        complaint_category=row.get("complaint_category"),
        house_number=row.get("house_number"),
        house_street=row.get("house_street"),
        zip_code=row.get("zip_code"),
        disposition_date=_parse_date(row.get("disposition_date")),
        disposition_code=row.get("disposition_code"),
        inspection_date=_parse_date(row.get("inspection_date")),
    )


async def get_complaints(
    bin: str,
    *,
    since: date | None = None,
) -> list[Complaint]:
    """Fetch DOB complaints for a building.

    Args:
        bin: Building Identification Number.
        since: If set, only return complaints entered on or after this date.
    """
    settings = get_settings()
    client = SocrataClient()

    where = f"bin='{bin}'"
    if since:
        where += f" AND date_entered >= '{since:%m/%d/%Y}'"

    rows = await client.query(
        settings.dataset_complaints,
        where=where,
        order="date_entered DESC",
        limit=50,
    )

    complaints = [_normalize(row) for row in rows]
    logger.info("Found %d complaints for BIN %s", len(complaints), bin)
    return complaints
