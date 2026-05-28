"""After-hours variance permit lookup."""

from __future__ import annotations

import logging
from datetime import date, datetime

from dob_chatbot.config import get_settings
from dob_chatbot.models import AHVPermit
from dob_chatbot.tools.socrata import SocrataClient

logger = logging.getLogger(__name__)


def _parse_iso_datetime(val: str | None) -> datetime | None:
    """Parse ISO 8601 datetime from AHV dataset (e.g. '2022-06-17T18:00:00.000')."""
    if not val:
        return None
    try:
        return datetime.fromisoformat(val)
    except ValueError:
        logger.debug("Could not parse AHV datetime: %s", val)
        return None


def _normalize(row: dict) -> AHVPermit:
    return AHVPermit(
        bin=str(row.get("bin", "")) or None,
        work_permit_number=row.get("workpermitnumber"),
        ahv_permit_number=row.get("ahv_permit_number"),
        ahv_permit_status=row.get("ahvpermitstatus"),
        variance_type=row.get("variancetype"),
        reason_for_variance=row.get("reasonforvariance"),
        variance_start=_parse_iso_datetime(row.get("variance_start_date_time")),
        variance_end=_parse_iso_datetime(row.get("variance_end_date_time")),
        residence_200ft=str(row.get("residence_200ft", "")) if row.get("residence_200ft") is not None else None,
        house_number=row.get("housenumber"),
        street_name=row.get("streetname"),
        borough=row.get("borough"),
    )


async def get_ahv_permits(
    bin: str,
    *,
    on_date: date | None = None,
) -> list[AHVPermit]:
    """Fetch after-hours variance permits for a building.

    Args:
        bin: Building Identification Number.
        on_date: If set, only return AHV permits whose variance window
                 includes this date.
    """
    settings = get_settings()
    client = SocrataClient()

    where = f"bin='{bin}'"
    if on_date:
        # Filter to AHVs that overlap the given date
        iso = on_date.isoformat()
        where += (
            f" AND variance_start_date_time <= '{iso}T23:59:59.000'"
            f" AND variance_end_date_time >= '{iso}T00:00:00.000'"
        )

    rows = await client.query(
        settings.dataset_ahv,
        where=where,
        order="variance_start_date_time DESC",
        limit=50,
    )

    permits = [_normalize(row) for row in rows]
    logger.info("Found %d AHV permits for BIN %s", len(permits), bin)
    return permits
