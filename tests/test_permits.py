"""Tests for the permits tool."""

from datetime import date
from unittest.mock import AsyncMock, patch

import pytest

from dob_chatbot.models import Permit, PermitSource
from dob_chatbot.tools.permits import get_permits


# ---------------------------------------------------------------------------
# Fixtures: raw Socrata rows
# ---------------------------------------------------------------------------

LEGACY_ROW = {
    "borough": "MANHATTAN",
    "bin__": "1001831",
    "house__": "175",
    "street_name": "GREENWICH ST",
    "job__": "121234567",
    "permit_si_no": "3765466",
    "permit_type": "EW",
    "permit_subtype": "OT",
    "work_type": "OT",
    "permit_status": "ISSUED",
    "filing_date": "01/15/2024",
    "issuance_date": "02/01/2024",
    "expiration_date": "02/01/2025",
    "job_start_date": "02/05/2024",
}

DOBNOW_ROW = {
    "borough": "MANHATTAN",
    "bin": "1001831",
    "house_no": "175",
    "street_name": "GREENWICH ST",
    "job_filing_number": "B00123456-I1",
    "work_permit": "B00123456-I1-SH",
    "work_type": "Sidewalk Shed",
    "permit_status": "Permit Issued",
    "approved_date": "2024-03-01T00:00:00.000",
    "issued_date": "2024-03-15T00:00:00.000",
    "expired_date": "2025-03-15T00:00:00.000",
}


# ---------------------------------------------------------------------------
# Unit tests
# ---------------------------------------------------------------------------


class TestPermitsUnit:
    async def test_merges_both_sources(self):
        """get_permits combines legacy and DOB NOW results."""
        mock_client = AsyncMock()
        mock_client.query = AsyncMock(side_effect=[[LEGACY_ROW], [DOBNOW_ROW]])

        with patch("dob_chatbot.tools.permits.SocrataClient", return_value=mock_client):
            permits = await get_permits("1001831")

        assert len(permits) == 2
        sources = {p.source for p in permits}
        assert PermitSource.LEGACY_BIS in sources
        assert PermitSource.DOB_NOW in sources

    async def test_all_return_permit_models(self):
        """Every result is a Permit instance."""
        mock_client = AsyncMock()
        mock_client.query = AsyncMock(side_effect=[[LEGACY_ROW], [DOBNOW_ROW]])

        with patch("dob_chatbot.tools.permits.SocrataClient", return_value=mock_client):
            permits = await get_permits("1001831")

        for p in permits:
            assert isinstance(p, Permit)

    async def test_legacy_date_parsing(self):
        """Legacy MM/DD/YYYY dates are parsed correctly."""
        mock_client = AsyncMock()
        mock_client.query = AsyncMock(side_effect=[[LEGACY_ROW], []])

        with patch("dob_chatbot.tools.permits.SocrataClient", return_value=mock_client):
            permits = await get_permits("1001831")

        p = permits[0]
        assert p.issuance_date == date(2024, 2, 1)
        assert p.expiration_date == date(2025, 2, 1)
        assert p.source == PermitSource.LEGACY_BIS

    async def test_dobnow_date_parsing(self):
        """DOB NOW ISO dates are parsed correctly."""
        mock_client = AsyncMock()
        mock_client.query = AsyncMock(side_effect=[[], [DOBNOW_ROW]])

        with patch("dob_chatbot.tools.permits.SocrataClient", return_value=mock_client):
            permits = await get_permits("1001831")

        p = permits[0]
        assert p.issuance_date == date(2024, 3, 15)
        assert p.expiration_date == date(2025, 3, 15)
        assert p.source == PermitSource.DOB_NOW

    async def test_active_only_filter(self):
        """active_only=True filters to permits that are currently active."""
        # Make the legacy permit expired
        expired_row = {**LEGACY_ROW, "expiration_date": "01/01/2020"}
        mock_client = AsyncMock()
        mock_client.query = AsyncMock(side_effect=[[expired_row], [DOBNOW_ROW]])

        with patch("dob_chatbot.tools.permits.SocrataClient", return_value=mock_client):
            permits = await get_permits("1001831", active_only=True)

        # Only the DOB NOW permit should survive (its expiration is 2025-03-15)
        assert all(p.is_active for p in permits)

    async def test_sorted_newest_first(self):
        """Results are sorted by issuance_date descending."""
        mock_client = AsyncMock()
        mock_client.query = AsyncMock(side_effect=[[LEGACY_ROW], [DOBNOW_ROW]])

        with patch("dob_chatbot.tools.permits.SocrataClient", return_value=mock_client):
            permits = await get_permits("1001831")

        dates = [p.issuance_date for p in permits if p.issuance_date]
        assert dates == sorted(dates, reverse=True)

    async def test_empty_results(self):
        """No permits returns empty list."""
        mock_client = AsyncMock()
        mock_client.query = AsyncMock(side_effect=[[], []])

        with patch("dob_chatbot.tools.permits.SocrataClient", return_value=mock_client):
            permits = await get_permits("0000000")

        assert permits == []


# ---------------------------------------------------------------------------
# Live tests
# ---------------------------------------------------------------------------


@pytest.mark.live
class TestPermitsLive:
    async def test_known_building_has_permits(self):
        """A well-known Manhattan building should have permits."""
        # BIN for 175 Greenwich St area — use geocode in real scenario
        permits = await get_permits("1001831")
        assert len(permits) > 0
        assert all(isinstance(p, Permit) for p in permits)
