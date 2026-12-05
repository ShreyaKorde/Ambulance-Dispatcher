"""Pydantic models shared by the API, the dispatch engine and the database layer."""
from __future__ import annotations

from enum import Enum
from typing import Literal, Optional

from pydantic import BaseModel, Field


class Severity(str, Enum):
    CRITICAL = "Critical"
    URGENT = "Urgent"
    MODERATE = "Moderate"


class Capability(str, Enum):
    CARDIAC = "Cardiac Care"
    NEURO = "Neuro/Stroke"
    TRAUMA = "Trauma Level 1"
    GENERAL = "General ER"


Ward = Literal["icu", "er"]
CapacityStatus = Literal["green", "yellow", "red"]
AlertStatus = Literal["en_route", "arrived", "completed"]


class TriageRequest(BaseModel):
    """What the paramedic enters on the intake form."""

    age: int = Field(ge=0, le=120)
    gender: Literal["Male", "Female", "Other"]
    description: str = Field(min_length=3, max_length=1000)
    severity: Severity
    pickup_lat: float = Field(ge=-90, le=90)
    pickup_lng: float = Field(ge=-180, le=180)


class TriageAssessment(BaseModel):
    """Clinical classification (LLM or rules). Contains no distances or bed counts."""

    required_capability: Capability
    ward: Ward
    suspected_condition: str
    risk_flags: list[str] = Field(default_factory=list)
    needs_ventilator: bool = False
    rationale: str
    source: Literal["gemini", "rules"]


class Hospital(BaseModel):
    id: int
    name: str
    address: str
    lat: float
    lng: float
    trauma_level: int
    has_cath_lab: bool
    has_stroke_unit: bool
    icu_total: int
    icu_available: int
    vent_total: int
    vent_available: int
    er_total: int
    er_available: int
    overall_status: CapacityStatus


class HospitalRecommendation(BaseModel):
    rank: int
    hospital_id: int
    name: str
    address: str
    lat: float
    lng: float
    distance_km: float
    eta_minutes: float
    ward: Ward
    beds_available: int
    beds_total: int
    ventilators_available: int
    capacity_status: CapacityStatus
    capability_match: float
    specialty_fallback: bool
    score: float
    reasons: list[str]


class HospitalStatus(BaseModel):
    """Per-hospital evaluation used to colour the map pins."""

    hospital_id: int
    name: str
    lat: float
    lng: float
    status: CapacityStatus
    ward_available: int
    ward_total: int
    eligible: bool
    note: str


class TriageResponse(BaseModel):
    assessment: TriageAssessment
    recommendations: list[HospitalRecommendation]
    hospitals: list[HospitalStatus]
    message: Optional[str] = None


class RankRequest(BaseModel):
    patient: TriageRequest
    assessment: TriageAssessment


class DispatchRequest(RankRequest):
    hospital_id: int


class DispatchAlert(BaseModel):
    alert_id: str
    hospital_id: int
    hospital_name: str
    status: AlertStatus
    severity: Severity
    patient_age: int
    patient_gender: str
    description: str
    capability: Capability
    ward: Ward
    ventilator_reserved: bool
    suspected_condition: str
    risk_flags: list[str]
    briefing: list[str]
    briefing_source: Literal["gemini", "rules"]
    eta_minutes: float
    distance_km: float
    pickup_lat: float
    pickup_lng: float
    bed_released: bool
    created_at: str
    updated_at: str


class BedUpdate(BaseModel):
    icu_total: Optional[int] = Field(default=None, ge=0, le=500)
    icu_available: Optional[int] = Field(default=None, ge=0, le=500)
    vent_total: Optional[int] = Field(default=None, ge=0, le=500)
    vent_available: Optional[int] = Field(default=None, ge=0, le=500)
    er_total: Optional[int] = Field(default=None, ge=0, le=500)
    er_available: Optional[int] = Field(default=None, ge=0, le=500)
