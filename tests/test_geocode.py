"""Tests for the geocode tool."""

import pytest
import httpx

from dob_chatbot.tools.geocode import geocode_address
from dob_chatbot.models import Address


def _mock_response(status_code: int, **kwargs) -> httpx.Response:
    """Build an httpx.Response with a dummy request attached."""
    request = httpx.Request("GET", "https://test.example.com")
    return httpx.Response(status_code, request=request, **kwargs)


# ---------------------------------------------------------------------------
# Fixtures: realistic GeoSearch responses
# ---------------------------------------------------------------------------

GEOSEARCH_RESPONSE_OK = {
    "type": "FeatureCollection",
    "features": [
        {
            "type": "Feature",
            "geometry": {"type": "Point", "coordinates": [-74.0134, 40.7093]},
            "properties": {
                "label": "175 Greenwich Street, Manhattan, New York, NY, USA",
                "borough": "Manhattan",
                "addendum": {
                    "pad": {
                        "bin": "1001831",
                        "bbl": "1000580001",
                    }
                },
            },
        }
    ],
}

GEOSEARCH_RESPONSE_EMPTY = {
    "type": "FeatureCollection",
    "features": [],
}

GEOSEARCH_RESPONSE_AMBIGUOUS = {
    "type": "FeatureCollection",
    "features": [
        {
            "type": "Feature",
            "geometry": {"type": "Point", "coordinates": [-74.0, 40.7]},
            "properties": {
                "label": "123 Main Street, Manhattan, New York, NY, USA",
                "borough": "Manhattan",
                "addendum": {"pad": {"bin": "1000001", "bbl": "1000010001"}},
            },
        },
        {
            "type": "Feature",
            "geometry": {"type": "Point", "coordinates": [-73.9, 40.6]},
            "properties": {
                "label": "123 Main Street, Brooklyn, New York, NY, USA",
                "borough": "Brooklyn",
                "addendum": {"pad": {"bin": "3000001", "bbl": "3000010001"}},
            },
        },
    ],
}


# ---------------------------------------------------------------------------
# Unit tests (mocked HTTP)
# ---------------------------------------------------------------------------


class TestGeocodeUnit:
    async def test_successful_geocode(self, monkeypatch):
        """A valid address returns a populated Address model."""

        async def mock_get(self_client, url, **kwargs):
            return _mock_response(200, json=GEOSEARCH_RESPONSE_OK)

        monkeypatch.setattr(httpx.AsyncClient, "get", mock_get)

        result = await geocode_address("175 Greenwich Street, Manhattan")
        assert result is not None
        assert isinstance(result, Address)
        assert result.bin == "1001831"
        assert result.bbl == "1000580001"
        assert "175 Greenwich" in result.normalized
        assert result.latitude is not None
        assert result.longitude is not None

    async def test_no_results_returns_none(self, monkeypatch):
        """An unrecognized address returns None."""

        async def mock_get(self_client, url, **kwargs):
            return _mock_response(200, json=GEOSEARCH_RESPONSE_EMPTY)

        monkeypatch.setattr(httpx.AsyncClient, "get", mock_get)

        result = await geocode_address("zzz not a real address 99999")
        assert result is None

    async def test_ambiguous_returns_none(self, monkeypatch):
        """Multiple results with different BINs returns None (ambiguous)."""

        async def mock_get(self_client, url, **kwargs):
            return _mock_response(200, json=GEOSEARCH_RESPONSE_AMBIGUOUS)

        monkeypatch.setattr(httpx.AsyncClient, "get", mock_get)

        result = await geocode_address("123 Main Street")
        assert result is None

    async def test_api_error_returns_none(self, monkeypatch):
        """HTTP errors are handled gracefully."""

        async def mock_get(self_client, url, **kwargs):
            return _mock_response(500, text="Internal Server Error")

        monkeypatch.setattr(httpx.AsyncClient, "get", mock_get)

        result = await geocode_address("175 Greenwich Street")
        assert result is None

    async def test_missing_pad_returns_none(self, monkeypatch):
        """A response missing the pad/bin data returns None."""
        bad_response = {
            "type": "FeatureCollection",
            "features": [
                {
                    "type": "Feature",
                    "geometry": {"type": "Point", "coordinates": [-74.0, 40.7]},
                    "properties": {
                        "label": "175 Greenwich Street",
                        "addendum": {},
                    },
                }
            ],
        }

        async def mock_get(self_client, url, **kwargs):
            return _mock_response(200, json=bad_response)

        monkeypatch.setattr(httpx.AsyncClient, "get", mock_get)

        result = await geocode_address("175 Greenwich Street")
        assert result is None


# ---------------------------------------------------------------------------
# Live tests (hit real API)
# ---------------------------------------------------------------------------


@pytest.mark.live
class TestGeocodeLive:
    async def test_known_address(self):
        """175 Greenwich St should resolve to a real BIN."""
        result = await geocode_address("175 Greenwich Street, Manhattan")
        assert result is not None
        assert result.bin != ""
        assert result.bbl != ""

    async def test_empire_state_building(self):
        """350 5th Avenue should resolve."""
        result = await geocode_address("350 5th Avenue, New York")
        assert result is not None
        assert result.bin != ""

    async def test_nonsense_returns_none(self):
        """Gibberish address returns None."""
        result = await geocode_address("asdfqwerzxcv 99999")
        assert result is None
