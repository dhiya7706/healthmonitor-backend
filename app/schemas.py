from datetime import datetime
from typing import Any, Dict, Optional
from pydantic import BaseModel


class SessionCreate(BaseModel):
    patient_name: str
    date: str
    time: str
    risk_label: Optional[str] = None
    risk_score: Optional[float] = None
    glucose: Optional[float] = None
    heart_rate: Optional[float] = None
    bp_systolic: Optional[float] = None
    source_device: Optional[str] = None


class SessionOut(BaseModel):
    id: int
    patient_name: str
    date: str
    time: str
    risk_label: Optional[str] = None
    risk_score: Optional[float] = None
    glucose: Optional[float] = None
    heart_rate: Optional[float] = None
    bp_systolic: Optional[float] = None
    source_device: Optional[str] = None
    created_at: datetime

    class Config:
        from_attributes = True


# ── Multi-agent orchestration (ADK) ─────────────────────────────────

class AgentAnalyzeRequest(BaseModel):
    """Sent by the Android app right after GBCEngine.predict() + ShapExplainer finish."""
    patient_name: Optional[str] = None
    risk_label: str                       # "low_risk" | "moderate_risk" | "high_risk"
    risk_score: float                     # 0..1
    factors: Dict[str, float] = {}        # SHAP feature -> contribution
    clinical: Dict[str, float] = {}       # glucose, bmi, hba1c, bp, age, insulin, waist, ...
    diet_type: str = "mixed"


class AgentAnalyzeResponse(BaseModel):
    classification: Dict[str, Any]
    guidance: Dict[str, Any]
    notification: Dict[str, Any]
    engine: str                            # "adk" | "deterministic_fallback"
    engine_error: Optional[str] = None


class KbSearchResponse(BaseModel):
    results: list
