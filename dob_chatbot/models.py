"""Pydantic models for all domain objects."""

from __future__ import annotations

from datetime import date, datetime
from enum import Enum
from typing import Literal

from pydantic import BaseModel, Field


# ---------------------------------------------------------------------------
# Geocoding
# ---------------------------------------------------------------------------


class Address(BaseModel):
    """Normalized address with building identifiers from NYC GeoSearch."""

    raw_input: str = Field(description="The original address string the user typed.")
    normalized: str = Field(description="GeoSearch-normalized address label.")
    bin: str = Field(description="Building Identification Number.")
    bbl: str = Field(description="Borough-Block-Lot identifier.")
    latitude: float | None = None
    longitude: float | None = None


class BuildingId(BaseModel):
    """Minimal building reference used as a foreign key across datasets."""

    bin: str
    bbl: str | None = None


# ---------------------------------------------------------------------------
# Permits
# ---------------------------------------------------------------------------


class PermitSource(str, Enum):
    """Which DOB system the permit record came from."""

    LEGACY_BIS = "legacy_bis"
    DOB_NOW = "dob_now"


class Permit(BaseModel):
    """A construction permit from either legacy BIS or DOB NOW."""

    bin: str
    job_number: str | None = None
    permit_number: str | None = None
    permit_type: str | None = None
    permit_subtype: str | None = None
    work_type: str | None = None
    permit_status: str | None = None
    filing_date: date | None = None
    issuance_date: date | None = None
    expiration_date: date | None = None
    job_start_date: date | None = None
    job_description: str | None = None
    borough: str | None = None
    house_number: str | None = None
    street_name: str | None = None
    source: PermitSource = PermitSource.LEGACY_BIS

    @property
    def is_active(self) -> bool:
        """A permit is active if issued and not yet expired."""
        if self.permit_status and self.permit_status.upper() != "ISSUED":
            return False
        if self.expiration_date and self.expiration_date < date.today():
            return False
        return self.permit_status is not None and self.permit_status.upper() == "ISSUED"


# ---------------------------------------------------------------------------
# Complaints
# ---------------------------------------------------------------------------


class Complaint(BaseModel):
    """A DOB complaint filed by a citizen."""

    complaint_number: str
    bin: str | None = None
    status: str | None = None
    date_entered: date | None = None
    complaint_category: str | None = None
    house_number: str | None = None
    house_street: str | None = None
    zip_code: str | None = None
    disposition_date: date | None = None
    disposition_code: str | None = None
    inspection_date: date | None = None


# ---------------------------------------------------------------------------
# Violations
# ---------------------------------------------------------------------------


class Violation(BaseModel):
    """A DOB-issued violation."""

    bin: str | None = None
    violation_number: str | None = None
    violation_type: str | None = None
    violation_category: str | None = None
    issue_date: date | None = None
    disposition_date: date | None = None
    disposition_comments: str | None = None
    house_number: str | None = None
    street: str | None = None


class ECBViolation(BaseModel):
    """An Environmental Control Board violation."""

    bin: str | None = None
    ecb_violation_number: str | None = None
    ecb_violation_status: str | None = None
    violation_type: str | None = None
    violation_description: str | None = None
    severity: str | None = None
    issue_date: date | None = None
    hearing_date: date | None = None
    penalty_imposed: str | None = None
    amount_paid: str | None = None
    balance_due: str | None = None
    respondent_name: str | None = None


# ---------------------------------------------------------------------------
# After-Hours Variance (AHV)
# ---------------------------------------------------------------------------


class AHVPermit(BaseModel):
    """An after-hours variance permit allowing work outside normal hours."""

    bin: str | None = None
    work_permit_number: str | None = None
    ahv_permit_number: str | None = None
    ahv_permit_status: str | None = None
    variance_type: str | None = None
    reason_for_variance: str | None = None
    variance_start: datetime | None = None
    variance_end: datetime | None = None
    residence_200ft: str | None = None
    house_number: str | None = None
    street_name: str | None = None
    borough: str | None = None

    def covers_datetime(self, dt: datetime) -> bool:
        """Check if this AHV permit covers a specific date/time."""
        if self.variance_start is None or self.variance_end is None:
            return False
        if self.ahv_permit_status and self.ahv_permit_status.upper() != "AHV PERMIT ISSUED":
            return False
        return self.variance_start <= dt <= self.variance_end


# ---------------------------------------------------------------------------
# Regulations / RAG
# ---------------------------------------------------------------------------


class RegulationExcerpt(BaseModel):
    """A chunk retrieved from the regulations vector store."""

    content: str
    source_url: str
    document_title: str
    section: str | None = None
    retrieval_date: date
    relevance_score: float | None = None


# ---------------------------------------------------------------------------
# Citations
# ---------------------------------------------------------------------------


class Citation(BaseModel):
    """A citation backing a factual claim in an agent response."""

    kind: Literal["permit", "complaint", "violation", "ahv", "regulation"]
    identifier: str = Field(
        description="Permit number, complaint number, regulation section, etc."
    )
    source_url: str = Field(description="URL to the dataset or regulation page.")


# ---------------------------------------------------------------------------
# Agent response
# ---------------------------------------------------------------------------


class AgentResponse(BaseModel):
    """The final structured response returned to the user."""

    response: str
    citations: list[Citation] = Field(default_factory=list)
    in_scope: bool = True
    retrieved_at: datetime = Field(default_factory=datetime.now)
