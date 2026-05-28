"""Tests for the after-hours variance tool."""

from datetime import date, datetime
from unittest.mock import AsyncMock, patch

import pytest

from dob_chatbot.models import AHVPermit
from dob_chatbot.tools.ahv import get_ahv_permits


AHV_ROW = {
    "bin": "2086823",
    "housenumber": "2280",
    "streetname": "AQUEDUCT AVENUE",
    "borough": "BRONX",
    "cbno": "207",
    "workpermitnumber": "X00605810-I1-SF",
    "ahv_permit_number": "X3901086",
    "ahvpermitstatus": "AHV Permit Issued",
    "variancetype": "Renewal",
    "reasonforvariance": "City Construction Project",
    "variance_start_date_time": "2022-06-17T18:00:00.000",
    "variance_end_date_time": "2022-06-17T23:59:00.000",
    "residence_200ft": True,
}


class TestAHVUnit:
    async def test_returns_ahv_models(self):
        mock_client = AsyncMock()
        mock_client.query = AsyncMock(return_value=[AHV_ROW])

        with patch("dob_chatbot.tools.ahv.SocrataClient", return_value=mock_client):
            results = await get_ahv_permits("2086823")

        assert len(results) == 1
        assert isinstance(results[0], AHVPermit)
        assert results[0].ahv_permit_number == "X3901086"

    async def test_datetime_parsing(self):
        mock_client = AsyncMock()
        mock_client.query = AsyncMock(return_value=[AHV_ROW])

        with patch("dob_chatbot.tools.ahv.SocrataClient", return_value=mock_client):
            results = await get_ahv_permits("2086823")

        ahv = results[0]
        assert ahv.variance_start == datetime(2022, 6, 17, 18, 0)
        assert ahv.variance_end == datetime(2022, 6, 17, 23, 59)

    async def test_covers_datetime_within_window(self):
        mock_client = AsyncMock()
        mock_client.query = AsyncMock(return_value=[AHV_ROW])

        with patch("dob_chatbot.tools.ahv.SocrataClient", return_value=mock_client):
            results = await get_ahv_permits("2086823")

        ahv = results[0]
        assert ahv.covers_datetime(datetime(2022, 6, 17, 20, 0)) is True

    async def test_covers_datetime_outside_window(self):
        mock_client = AsyncMock()
        mock_client.query = AsyncMock(return_value=[AHV_ROW])

        with patch("dob_chatbot.tools.ahv.SocrataClient", return_value=mock_client):
            results = await get_ahv_permits("2086823")

        ahv = results[0]
        assert ahv.covers_datetime(datetime(2022, 6, 17, 10, 0)) is False

    async def test_on_date_filter_passed(self):
        mock_client = AsyncMock()
        mock_client.query = AsyncMock(return_value=[])

        with patch("dob_chatbot.tools.ahv.SocrataClient", return_value=mock_client):
            await get_ahv_permits("2086823", on_date=date(2022, 6, 17))

        call_kwargs = mock_client.query.call_args
        where = call_kwargs.kwargs.get("where", "")
        assert "2022-06-17" in where

    async def test_empty_results(self):
        mock_client = AsyncMock()
        mock_client.query = AsyncMock(return_value=[])

        with patch("dob_chatbot.tools.ahv.SocrataClient", return_value=mock_client):
            results = await get_ahv_permits("0000000")

        assert results == []

    async def test_field_mapping(self):
        """Verify all relevant Socrata fields are mapped to model fields."""
        mock_client = AsyncMock()
        mock_client.query = AsyncMock(return_value=[AHV_ROW])

        with patch("dob_chatbot.tools.ahv.SocrataClient", return_value=mock_client):
            results = await get_ahv_permits("2086823")

        ahv = results[0]
        assert ahv.bin == "2086823"
        assert ahv.house_number == "2280"
        assert ahv.street_name == "AQUEDUCT AVENUE"
        assert ahv.borough == "BRONX"
        assert ahv.work_permit_number == "X00605810-I1-SF"
        assert ahv.variance_type == "Renewal"
        assert ahv.reason_for_variance == "City Construction Project"
        assert ahv.ahv_permit_status == "AHV Permit Issued"


@pytest.mark.live
class TestAHVLive:
    async def test_known_bin(self):
        """A BIN known to have AHV permits should return results."""
        results = await get_ahv_permits("2086823")
        assert len(results) > 0
        assert all(isinstance(a, AHVPermit) for a in results)
