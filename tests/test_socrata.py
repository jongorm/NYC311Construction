"""Tests for the Socrata SoQL client."""

import pytest
import httpx

import dob_chatbot.tools.socrata as socrata_mod
from dob_chatbot.tools.socrata import SocrataClient


def _mock_response(status_code: int, **kwargs) -> httpx.Response:
    request = httpx.Request("GET", "https://test.example.com")
    return httpx.Response(status_code, request=request, **kwargs)


@pytest.fixture(autouse=True)
def _reset_shared_client():
    """Reset the module-level shared client between tests."""
    socrata_mod._shared_client = None
    socrata_mod._shared_client_token = None
    yield
    socrata_mod._shared_client = None
    socrata_mod._shared_client_token = None


# ---------------------------------------------------------------------------
# Unit tests (mocked)
# ---------------------------------------------------------------------------


class TestSocrataClientUnit:
    async def test_basic_query(self, monkeypatch):
        """A simple query returns parsed JSON rows."""
        rows = [{"bin": "1001831", "permit_status": "ISSUED"}]

        async def mock_get(self_client, url, **kwargs):
            return _mock_response(200, json=rows)

        monkeypatch.setattr(httpx.AsyncClient, "get", mock_get)

        client = SocrataClient()
        result = await client.query("ipu4-2q9a", where="bin='1001831'", limit=1)
        assert result == rows

    async def test_query_builds_params(self, monkeypatch):
        """Verify SoQL params are passed correctly."""
        captured_params = {}

        async def mock_get(self_client, url, **kwargs):
            captured_params.update(kwargs.get("params", {}))
            return _mock_response(200, json=[])

        monkeypatch.setattr(httpx.AsyncClient, "get", mock_get)

        client = SocrataClient()
        await client.query(
            "test-id",
            where="bin='123'",
            select="bin,permit_status",
            order="issuance_date DESC",
            limit=5,
        )
        assert captured_params["$where"] == "bin='123'"
        assert captured_params["$select"] == "bin,permit_status"
        assert captured_params["$order"] == "issuance_date DESC"
        assert captured_params["$limit"] == 5

    async def test_app_token_header(self, monkeypatch):
        """App token is set on the shared client."""
        created_headers = {}

        original_init = httpx.AsyncClient.__init__

        def patched_init(self_client, *args, **kwargs):
            created_headers.update(kwargs.get("headers", {}))
            original_init(self_client, *args, **kwargs)

        monkeypatch.setattr(httpx.AsyncClient, "__init__", patched_init)

        async def mock_get(self_client, url, **kwargs):
            return _mock_response(200, json=[])

        monkeypatch.setattr(httpx.AsyncClient, "get", mock_get)

        client = SocrataClient(app_token="test-token-123")
        await client.query("test-id")
        assert created_headers.get("X-App-Token") == "test-token-123"

    async def test_no_token_no_header(self, monkeypatch):
        """When no token, X-App-Token header is absent from the shared client."""
        created_headers = {}

        original_init = httpx.AsyncClient.__init__

        def patched_init(self_client, *args, **kwargs):
            created_headers.update(kwargs.get("headers", {}))
            original_init(self_client, *args, **kwargs)

        monkeypatch.setattr(httpx.AsyncClient, "__init__", patched_init)

        async def mock_get(self_client, url, **kwargs):
            return _mock_response(200, json=[])

        monkeypatch.setattr(httpx.AsyncClient, "get", mock_get)

        client = SocrataClient(app_token="")
        await client.query("test-id")
        assert "X-App-Token" not in created_headers

    async def test_http_error_raises(self, monkeypatch):
        """A 400-level error raises immediately (no retry)."""

        async def mock_get(self_client, url, **kwargs):
            return _mock_response(400, text="Bad Request")

        monkeypatch.setattr(httpx.AsyncClient, "get", mock_get)

        client = SocrataClient()
        with pytest.raises(httpx.HTTPStatusError):
            await client.query("test-id")

    async def test_retries_on_429(self, monkeypatch):
        """429 responses are retried, succeeding when the server recovers."""
        call_count = 0

        async def mock_get(self_client, url, **kwargs):
            nonlocal call_count
            call_count += 1
            if call_count < 3:
                return _mock_response(429, text="Rate limited")
            return _mock_response(200, json=[{"ok": True}])

        monkeypatch.setattr(httpx.AsyncClient, "get", mock_get)
        # Speed up retries for the test
        monkeypatch.setattr(socrata_mod, "_RETRY_BACKOFF", [0.0, 0.0, 0.0])

        client = SocrataClient()
        result = await client.query("test-id")
        assert result == [{"ok": True}]
        assert call_count == 3

    async def test_retries_on_500(self, monkeypatch):
        """5xx responses are retried with backoff."""
        call_count = 0

        async def mock_get(self_client, url, **kwargs):
            nonlocal call_count
            call_count += 1
            if call_count < 2:
                return _mock_response(500, text="Server Error")
            return _mock_response(200, json=[])

        monkeypatch.setattr(httpx.AsyncClient, "get", mock_get)
        monkeypatch.setattr(socrata_mod, "_RETRY_BACKOFF", [0.0, 0.0, 0.0])

        client = SocrataClient()
        result = await client.query("test-id")
        assert result == []
        assert call_count == 2

    async def test_empty_result(self, monkeypatch):
        """Empty result set returns empty list."""

        async def mock_get(self_client, url, **kwargs):
            return _mock_response(200, json=[])

        monkeypatch.setattr(httpx.AsyncClient, "get", mock_get)

        client = SocrataClient()
        result = await client.query("test-id", where="bin='0000000'")
        assert result == []


# ---------------------------------------------------------------------------
# Live tests
# ---------------------------------------------------------------------------


@pytest.mark.live
class TestSocrataClientLive:
    async def test_fetch_one_permit(self):
        """Fetch a single record from the permits dataset."""
        client = SocrataClient()
        rows = await client.query("ipu4-2q9a", limit=1)
        assert len(rows) == 1
        assert "bin" in rows[0]

    async def test_where_clause(self):
        """Filter by borough returns results."""
        client = SocrataClient()
        rows = await client.query(
            "ipu4-2q9a", where="borough='MANHATTAN'", limit=3
        )
        assert len(rows) <= 3
        for row in rows:
            assert row.get("borough") == "MANHATTAN"
