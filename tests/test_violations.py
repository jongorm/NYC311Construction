"""Tests for the violations tool."""

from datetime import date
from unittest.mock import AsyncMock, patch

import pytest

from dob_chatbot.models import ECBViolation, Violation
from dob_chatbot.tools.violations import get_ecb_violations, get_violations


DOB_VIOLATION_ROW = {
    "isn_dob_bis_viol": "584552",
    "boro": "3",
    "bin": "3066346",
    "block": "02652",
    "lot": "00046",
    "issue_date": "19980504",
    "violation_type_code": "LL6291",
    "violation_number": "17996",
    "house_number": "94",
    "street": "DIAMOND STREET",
    "disposition_date": "19980615",
    "disposition_comments": "DISMISSED REDUCED PENALTY",
    "violation_category": "V*-DOB VIOLATION - DISMISSED",
    "violation_type": "LL6291-LOCAL LAW 62/91 - BOILERS",
}

ECB_VIOLATION_ROW = {
    "isn_dob_bis_extract": "632231",
    "ecb_violation_number": "34795590M",
    "ecb_violation_status": "RESOLVE",
    "dob_violation_number": "111309Z01MM01",
    "bin": "3066993",
    "violation_type": "Zoning",
    "violation_description": "HVAC condensing units found within 3 feet",
    "severity": "CLASS - 2",
    "issue_date": "20091113",
    "hearing_date": "20100104",
    "penality_imposed": "400",
    "amount_paid": "400",
    "balance_due": "0",
    "respondent_name": "WOJCIECH BAJNO",
}


class TestViolationsUnit:
    async def test_returns_violation_models(self):
        mock_client = AsyncMock()
        mock_client.query = AsyncMock(return_value=[DOB_VIOLATION_ROW])

        with patch("dob_chatbot.tools.violations.SocrataClient", return_value=mock_client):
            results = await get_violations("3066346")

        assert len(results) == 1
        assert isinstance(results[0], Violation)
        assert results[0].violation_number == "17996"

    async def test_yyyymmdd_date_parsing(self):
        mock_client = AsyncMock()
        mock_client.query = AsyncMock(return_value=[DOB_VIOLATION_ROW])

        with patch("dob_chatbot.tools.violations.SocrataClient", return_value=mock_client):
            results = await get_violations("3066346")

        v = results[0]
        assert v.issue_date == date(1998, 5, 4)
        assert v.disposition_date == date(1998, 6, 15)

    async def test_empty_results(self):
        mock_client = AsyncMock()
        mock_client.query = AsyncMock(return_value=[])

        with patch("dob_chatbot.tools.violations.SocrataClient", return_value=mock_client):
            results = await get_violations("0000000")

        assert results == []


class TestECBViolationsUnit:
    async def test_returns_ecb_models(self):
        mock_client = AsyncMock()
        mock_client.query = AsyncMock(return_value=[ECB_VIOLATION_ROW])

        with patch("dob_chatbot.tools.violations.SocrataClient", return_value=mock_client):
            results = await get_ecb_violations("3066993")

        assert len(results) == 1
        assert isinstance(results[0], ECBViolation)
        assert results[0].ecb_violation_number == "34795590M"

    async def test_ecb_date_parsing(self):
        mock_client = AsyncMock()
        mock_client.query = AsyncMock(return_value=[ECB_VIOLATION_ROW])

        with patch("dob_chatbot.tools.violations.SocrataClient", return_value=mock_client):
            results = await get_ecb_violations("3066993")

        v = results[0]
        assert v.issue_date == date(2009, 11, 13)
        assert v.hearing_date == date(2010, 1, 4)

    async def test_penalty_field_typo_handled(self):
        """The source data has 'penality_imposed' (typo). We map it correctly."""
        mock_client = AsyncMock()
        mock_client.query = AsyncMock(return_value=[ECB_VIOLATION_ROW])

        with patch("dob_chatbot.tools.violations.SocrataClient", return_value=mock_client):
            results = await get_ecb_violations("3066993")

        assert results[0].penalty_imposed == "400"

    async def test_empty_results(self):
        mock_client = AsyncMock()
        mock_client.query = AsyncMock(return_value=[])

        with patch("dob_chatbot.tools.violations.SocrataClient", return_value=mock_client):
            results = await get_ecb_violations("0000000")

        assert results == []


@pytest.mark.live
class TestViolationsLive:
    async def test_dob_violations_known_bin(self):
        results = await get_violations("3066346")
        assert len(results) > 0
        assert all(isinstance(v, Violation) for v in results)

    async def test_ecb_violations_known_bin(self):
        results = await get_ecb_violations("3066993")
        assert len(results) > 0
        assert all(isinstance(v, ECBViolation) for v in results)
