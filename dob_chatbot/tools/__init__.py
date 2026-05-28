"""Tools for querying NYC DOB data sources.

Exports LangChain-compatible tool wrappers for use with the agent.
"""

from __future__ import annotations

from datetime import date
from typing import Optional

from langchain_core.tools import tool

from dob_chatbot.tools.geocode import geocode_address as _geocode
from dob_chatbot.tools.permits import get_permits as _get_permits
from dob_chatbot.tools.complaints import get_complaints as _get_complaints
from dob_chatbot.tools.violations import get_violations as _get_violations
from dob_chatbot.tools.violations import get_ecb_violations as _get_ecb_violations
from dob_chatbot.tools.ahv import get_ahv_permits as _get_ahv_permits
from dob_chatbot.tools.regulations import search_regulations as _search_regs


@tool
async def geocode_address(address: str) -> str:
    """Geocode a NYC street address to get its Building Identification Number (BIN) and BBL.
    Always call this before querying any DOB dataset. Returns BIN, BBL, and normalized address,
    or an error message if the address cannot be resolved."""
    result = await _geocode(address)
    if result is None:
        return (
            "Could not resolve this address. It may be ambiguous or not recognized. "
            "Ask the user to provide a more specific NYC address including borough."
        )
    return result.model_dump_json()


@tool
async def get_permits(bin: str, active_only: bool = False) -> str:
    """Look up construction permits for a building by its BIN.
    Set active_only=True to see only currently active permits.
    Returns a JSON list of permits with status, dates, and permit numbers."""
    permits = await _get_permits(bin, active_only=active_only)
    if not permits:
        return f"No permits found for BIN {bin}."
    return "[" + ",".join(p.model_dump_json() for p in permits[:20]) + "]"


@tool
async def get_complaints(bin: str) -> str:
    """Look up citizen complaints filed about a building by its BIN.
    Returns a JSON list of complaints with status, dates, and categories."""
    complaints = await _get_complaints(bin)
    if not complaints:
        return f"No complaints found for BIN {bin}."
    return "[" + ",".join(c.model_dump_json() for c in complaints[:20]) + "]"


@tool
async def get_violations(bin: str) -> str:
    """Look up DOB-issued violations for a building by its BIN.
    Returns a JSON list of violations with types, dates, and disposition."""
    violations = await _get_violations(bin)
    if not violations:
        return f"No DOB violations found for BIN {bin}."
    return "[" + ",".join(v.model_dump_json() for v in violations[:20]) + "]"


@tool
async def get_ecb_violations(bin: str) -> str:
    """Look up Environmental Control Board (ECB) violations for a building by its BIN.
    Returns a JSON list of ECB violations with descriptions, penalties, and status."""
    violations = await _get_ecb_violations(bin)
    if not violations:
        return f"No ECB violations found for BIN {bin}."
    return "[" + ",".join(v.model_dump_json() for v in violations[:20]) + "]"


@tool
async def get_ahv_permits(bin: str, on_date: Optional[str] = None) -> str:
    """Look up after-hours variance (AHV) permits for a building by its BIN.
    Optionally filter to a specific date (YYYY-MM-DD format) to check if
    after-hours work is authorized on that date. Normal NYC work hours are
    7:00 AM to 6:00 PM, Monday through Friday."""
    d = date.fromisoformat(on_date) if on_date else None
    permits = await _get_ahv_permits(bin, on_date=d)
    if not permits:
        return f"No after-hours variance permits found for BIN {bin}."
    return "[" + ",".join(p.model_dump_json() for p in permits[:20]) + "]"


@tool
async def search_regulations(query: str) -> str:
    """Search NYC construction codes, DOB guidance documents, and building bulletins.
    Use for questions about rules, requirements, permitted activities, sidewalk sheds,
    scaffolding, dumpsters, work hours, etc. Returns relevant excerpts with sources."""
    results = await _search_regs(query, k=5)
    if not results:
        return "No relevant regulations found for this query."
    return "[" + ",".join(r.model_dump_json() for r in results) + "]"


ALL_TOOLS = [
    geocode_address,
    get_permits,
    get_complaints,
    get_violations,
    get_ecb_violations,
    get_ahv_permits,
    search_regulations,
]
