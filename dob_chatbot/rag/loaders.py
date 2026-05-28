"""Per-source document loaders for the regulations corpus.

Each loader fetches a single source document (HTML page or PDF), extracts
the text content, and returns a list of raw document dicts ready for chunking.
"""

from __future__ import annotations

import logging
import tempfile
from datetime import date
from pathlib import Path

import httpx
from bs4 import BeautifulSoup

logger = logging.getLogger(__name__)

_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/120.0.0.0 Safari/537.36"
    )
}


# ---------------------------------------------------------------------------
# Shared types
# ---------------------------------------------------------------------------

# A raw document dict before chunking:
#   {"text": str, "metadata": {"source_url": str, "document_title": str,
#                               "section": str | None, "retrieval_date": str}}


# ---------------------------------------------------------------------------
# HTML page loader
# ---------------------------------------------------------------------------


async def load_html_page(
    url: str,
    title: str,
) -> list[dict]:
    """Fetch an NYC.gov HTML page and extract main text content.

    Returns a list with a single document dict (one per page).
    """
    logger.info("Fetching HTML page: %s", url)

    async with httpx.AsyncClient(
        headers=_HEADERS, follow_redirects=True, timeout=20.0
    ) as client:
        resp = await client.get(url)
        resp.raise_for_status()

    soup = BeautifulSoup(resp.text, "html.parser")

    # NYC.gov pages typically have main content in <div class="content-area">
    # or <div id="page-content">, or just the <main> tag.
    content_area = (
        soup.find("div", class_="about-description")
        or soup.find("main")
        or soup.find("div", id="page-content")
        or soup.find("div", class_="content-area")
        or soup.body
    )

    if content_area is None:
        logger.warning("No content found on page: %s", url)
        return []

    # Extract text with some structure preservation
    sections = _extract_sections(content_area)

    docs = []
    for section_title, section_text in sections:
        text = section_text.strip()
        if len(text) < 20:
            continue
        docs.append({
            "text": text,
            "metadata": {
                "source_url": url,
                "document_title": title,
                "section": section_title,
                "retrieval_date": date.today().isoformat(),
            },
        })

    if not docs:
        # Fallback: use all text as one document
        full_text = content_area.get_text(separator="\n", strip=True)
        if full_text:
            docs.append({
                "text": full_text,
                "metadata": {
                    "source_url": url,
                    "document_title": title,
                    "section": None,
                    "retrieval_date": date.today().isoformat(),
                },
            })

    logger.info("Extracted %d sections from: %s", len(docs), url)
    return docs


def _extract_sections(element) -> list[tuple[str | None, str]]:
    """Split an HTML element into sections based on heading tags."""
    sections: list[tuple[str | None, str]] = []
    current_heading: str | None = None
    current_parts: list[str] = []

    for child in element.children:
        tag_name = getattr(child, "name", None)
        if tag_name in ("h1", "h2", "h3", "h4", "h5", "h6"):
            # Save previous section
            if current_parts:
                sections.append((current_heading, "\n".join(current_parts)))
            current_heading = child.get_text(strip=True)
            current_parts = []
        else:
            text = child.get_text(separator="\n", strip=True) if hasattr(child, "get_text") else str(child).strip()
            if text:
                current_parts.append(text)

    if current_parts:
        sections.append((current_heading, "\n".join(current_parts)))

    return sections


# ---------------------------------------------------------------------------
# PDF loader (for Construction Code Chapter 33)
# ---------------------------------------------------------------------------


async def load_pdf(
    url: str,
    title: str,
) -> list[dict]:
    """Download a PDF and extract text page by page.

    Each page becomes a separate document with its page number in metadata.
    """
    from pypdf import PdfReader

    logger.info("Fetching PDF: %s", url)

    async with httpx.AsyncClient(
        headers=_HEADERS, follow_redirects=True, timeout=60.0
    ) as client:
        resp = await client.get(url)
        resp.raise_for_status()

    # Write to temp file for pypdf
    with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp:
        tmp.write(resp.content)
        tmp_path = Path(tmp.name)

    try:
        reader = PdfReader(tmp_path)
        docs = []
        for i, page in enumerate(reader.pages):
            text = page.extract_text() or ""
            text = text.strip()
            if len(text) < 30:
                continue
            docs.append({
                "text": text,
                "metadata": {
                    "source_url": url,
                    "document_title": title,
                    "section": f"Page {i + 1}",
                    "retrieval_date": date.today().isoformat(),
                },
            })
        logger.info("Extracted %d pages from PDF: %s", len(docs), url)
        return docs
    finally:
        tmp_path.unlink(missing_ok=True)


# ---------------------------------------------------------------------------
# Source registry
# ---------------------------------------------------------------------------

# Each entry: (loader_func, url, title)
SOURCES: list[tuple] = [
    (
        load_pdf,
        "https://www.nyc.gov/assets/buildings/codes-pdf/cons_codes_2022/2022BC_Chapter33_Con_DemoSafetyWBwm.pdf",
        "NYC Construction Code Chapter 33 — Safeguards During Construction or Demolition (2022)",
    ),
    (
        load_html_page,
        "https://www.nyc.gov/site/buildings/safety/sidewalk-sheds.page",
        "DOB — Sidewalk Sheds Safety Information",
    ),
    (
        load_html_page,
        "https://www.nyc.gov/site/buildings/industry/after-hour-variances.page",
        "DOB — After-Hours Variances",
    ),
    (
        load_html_page,
        "https://www.nyc.gov/site/buildings/industry/dob-now-build.page",
        "DOB NOW: Build Overview",
    ),
    (
        load_html_page,
        "https://www.nyc.gov/site/buildings/industry/project-requirements-registrant-ss-n-site-req.page",
        "DOB — Sidewalk Shed Project Requirements",
    ),
    (
        load_html_page,
        "https://www.nyc.gov/site/buildings/dob/project-requirements-work-site-safety-requirements.page",
        "DOB — Work Site Safety Requirements for Construction Activity",
    ),
    (
        load_html_page,
        "https://www.nyc.gov/site/buildings/dob/key-project-terms-scaffold.page",
        "DOB — Key Project Terms: Scaffold",
    ),
    (
        load_html_page,
        "https://www.nyc.gov/site/buildings/codes/building-bulletins.page",
        "DOB — Buildings Bulletins & Construction Advisories",
    ),
    # Citizen-facing overview of construction activity and how to check it
    (
        load_html_page,
        "https://www.nyc.gov/site/buildings/dob/construction-in-my-neighborhood.page",
        "DOB — Construction in My Neighborhood",
    ),
    # After-hours variance lookup info for citizens
    (
        load_html_page,
        "https://www.nyc.gov/site/buildings/dob/check-after-hour-variances.page",
        "DOB — Check After Hour Variances",
    ),
    # --- Buildings Bulletins (individual, most relevant to construction safety) ---
    (
        load_pdf,
        "https://www.nyc.gov/assets/buildings/bldgs_bulletins/bb_2023-006.pdf",
        "Buildings Bulletin 2023-006 — Pedestrian Protection / Containment Netting as Alternative to Sidewalk Sheds",
    ),
    (
        load_pdf,
        "https://www.nyc.gov/assets/buildings/bldgs_bulletins/bb_2022-007.pdf",
        "Buildings Bulletin 2022-007 — Applicability of 2014 vs 2022 Construction Codes",
    ),
    (
        load_pdf,
        "https://www.nyc.gov/assets/buildings/bldgs_bulletins/bb_2022-009.pdf",
        "Buildings Bulletin 2022-009 — Consolidation of Departmental Memoranda, Directives, and OPPNs",
    ),
    (
        load_pdf,
        "https://www.nyc.gov/assets/buildings/bldgs_bulletins/bb_2024-007.pdf",
        "Buildings Bulletin 2024-007 — Electronic Site Safety Documents at Jobsite",
    ),
    (
        load_pdf,
        "https://www.nyc.gov/assets/buildings/bldgs_bulletins/bb_2025-005.pdf",
        "Buildings Bulletin 2025-005 — Professional Certification Operational Procedures",
    ),
]


async def load_all_sources() -> list[dict]:
    """Fetch and parse all regulation sources. Returns a flat list of documents."""
    all_docs: list[dict] = []
    for loader_func, url, title in SOURCES:
        try:
            docs = await loader_func(url, title)
            all_docs.extend(docs)
        except Exception:
            logger.exception("Failed to load source: %s", url)
    logger.info("Loaded %d total documents from %d sources", len(all_docs), len(SOURCES))
    return all_docs
