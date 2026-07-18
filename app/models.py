from sqlalchemy import Column, Integer, String, Float, DateTime
from sqlalchemy.sql import func

from .database import Base


class SessionRecord(Base):
    """
    One row per patient assessment/session, created every time the Android
    app logs a reading — that's what fixes the original bug: instead of a
    single in-memory list on the phone that resets whenever the app process
    is killed and relaunched, every session persists here permanently, and
    the admin dashboard always reflects the FULL history across every day.
    """
    __tablename__ = "sessions"

    id = Column(Integer, primary_key=True, index=True)
    patient_name = Column(String, nullable=False)
    date = Column(String, nullable=False)   # "yyyy-MM-dd", matches the Android SessionLog.date format
    time = Column(String, nullable=False)   # "HH:mm", matches SessionLog.time format
    risk_label = Column(String, nullable=True)   # "low_risk" | "moderate_risk" | "high_risk"
    risk_score = Column(Float, nullable=True)
    glucose = Column(Float, nullable=True)
    heart_rate = Column(Float, nullable=True)
    bp_systolic = Column(Float, nullable=True)
    source_device = Column(String, nullable=True)  # e.g. "watch_rls" or "manual" or "simulated"
    created_at = Column(DateTime(timezone=True), server_default=func.now())
