"""Tests for the complaints tool."""

from datetime import date
from unittest.mock import AsyncMock, patch

import pytest

from dob_chatbot.models import Complaint
from dob_chatbot.tools.complaints import get_complaints


COMPLAINT_ROW = {
    "complaint_number": "1192301",
    "status": "CLOSED",
    "date_entered": "04/28/2007",
    "house_number": "686",
    "house_street": "1 AVENUE",
    "zip_code": "10016",
    "bin": "1083657",
    "community_board": "106",
    "complaint_category": "04",
    "unit": "ERT",
    "disposition_date": "04/30/2007",
    "disposition_code": "I2",
    "inspection_date": "04/29/2007",
}


class TestComplaintsUnit:
    async def test_returns_complaint_models(self):
        mock_client = AsyncMock()
        mock_client.query = AsyncMock(return_value=[COMPLAINT_ROW])

        with patch("dob_chatbot.tools.complaints.SocrataClient", return_value=mock_client):
            results = await get_complaints("1083657")

        assert len(results) == 1
        assert isinstance(results[0], Complaint)
        assert results[0].complaint_number == "1192301"

    async def test_date_parsing(self):
        mock_client = AsyncMock()
        mock_client.query = AsyncMock(return_value=[COMPLAINT_ROW])

        with patch("dob_chatbot.tools.complaints.SocrataClient", return_value=mock_client):
            results = await get_complaints("1083657")

        c = results[0]
        assert c.date_entered == date(2007, 4, 28)
        assert c.disposition_date == date(2007, 4, 30)
        assert c.inspection_date == date(2007, 4, 29)

    async def test_empty_results(self):
        mock_client = AsyncMock()
        mock_client.query = AsyncMock(return_value=[])

        with patch("dob_chatbot.tools.complaints.SocrataClient", return_value=mock_client):
            results = await get_complaints("0000000")

        assert results == []

    async def test_since_filter_passed(self):
        mock_client = AsyncMock()
        mock_client.query = AsyncMock(return_value=[])

        with patch("dob_chatbot.tools.complaints.SocrataClient", return_value=mock_client):
            await get_complaints("1083657", since=date(2023, 1, 1))

        call_kwargs = mock_client.query.call_args
        assert "01/01/2023" in call_kwargs.kwargs.get("where", "")


@pytest.mark.live
class TestComplaintsLive:
    async def test_known_bin(self):
        results = await get_complaints("1083657")
        assert len(results) > 0
        assert all(isinstance(c, Complaint) for c in results)
