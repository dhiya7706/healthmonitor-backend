import os
from typing import List, Optional

from fastapi import Depends, FastAPI, Header, HTTPException, Query
from sqlalchemy import desc
from sqlalchemy.orm import Session

from . import models, schemas
from .agents import kb_store
from .agents.orchestrator import run_agentic_pipeline
from .database import Base, SessionLocal, engine, get_db

# Creates the sessions table on first boot if it doesn't already exist —
# no manual migration step needed for this simple single-table schema.
Base.metadata.create_all(bind=engine)

API_KEY = os.getenv("API_KEY", "change-me")

app = FastAPI(title="HealthMonitorAI Backend", version="1.0.0")


def require_api_key(x_api_key: Optional[str] = Header(default=None)):
    """
    Deliberately simple shared-secret auth (a header string, checked against
    an env var) rather than full user auth/JWT — this backend has exactly
    one client (the Android app) and one operator (you), so the goal is
    "don't let a random device on the network write fake patient rows,"
    not multi-tenant security. If you later expose this beyond your own
    network, put it behind HTTPS (e.g. a reverse proxy) too.
    """
    if not x_api_key or x_api_key != API_KEY:
        raise HTTPException(status_code=401, detail="Missing or invalid X-API-Key header")


@app.get("/health")
def health():
    """Unauthenticated — used by the Android app's 'Test Connection' button."""
    return {"status": "ok"}


@app.post("/api/sessions", response_model=schemas.SessionOut, dependencies=[Depends(require_api_key)])
def create_session(payload: schemas.SessionCreate, db: Session = Depends(get_db)):
    record = models.SessionRecord(**payload.model_dump())
    db.add(record)
    db.commit()
    db.refresh(record)
    return record


@app.get("/api/sessions", response_model=List[schemas.SessionOut], dependencies=[Depends(require_api_key)])
def list_sessions(
    limit: int = Query(default=500, le=2000),
    db: Session = Depends(get_db),
):
    """
    Returns the FULL persisted history (most recent first), not just
    "today" — the Android admin dashboard does its own day/risk grouping
    client-side (unchanged from before), so this endpoint just needs to
    hand back everything that's ever been recorded, capped at `limit`.
    """
    rows = (
        db.query(models.SessionRecord)
        .order_by(desc(models.SessionRecord.created_at))
        .limit(limit)
        .all()
    )
    return rows


@app.post(
    "/api/agents/analyze",
    response_model=schemas.AgentAnalyzeResponse,
    dependencies=[Depends(require_api_key)],
)
async def analyze_with_agents(payload: schemas.AgentAnalyzeRequest):
    """
    Runs the full multi-agent pipeline (HealthOrchestratorAgent ->
    ClassificationAgent -> [GuidanceRagAgent + NotificationAgent] in
    parallel — see app/agents/orchestrator.py) on a completed GBC risk
    result, and returns the refined classification, the RAG-grounded
    Ayurveda/diet guidance cards, and the notification-bar payload for
    the Android app to post.

    Degrades gracefully (see orchestrator.py) to a deterministic,
    LLM-free version of the same three steps if google-adk isn't
    installed or GOOGLE_API_KEY isn't configured on this server, so the
    Android app always gets a usable response.
    """
    result = await run_agentic_pipeline(payload.model_dump())
    return result


@app.get(
    "/api/kb/search",
    response_model=schemas.KbSearchResponse,
    dependencies=[Depends(require_api_key)],
)
def search_kb(
    kb: str = Query(..., pattern="^(ayurveda|diet)$"),
    risk_label: str = Query(default="moderate_risk"),
    diet_type: str = Query(default="mixed"),
    glucose: float = Query(default=110.0),
    bmi: float = Query(default=25.0),
    hba1c: float = Query(default=5.5),
    top_k: int = Query(default=4, le=10),
):
    """
    Direct retrieval against the server-hosted knowledge base — the
    'web health server' the RAG agent queries instead of the phone's
    bundled JSON assets. Useful standalone for debugging retrieval, or
    as a lighter-weight fallback the Android app can call if it only
    wants raw grounded candidates without LLM personalisation.
    """
    results = kb_store.search_knowledge_base(kb, risk_label, diet_type, glucose, bmi, hba1c, top_k)
    return {"results": results}


@app.delete("/api/sessions/{session_id}", dependencies=[Depends(require_api_key)])
def delete_session(session_id: int, db: Session = Depends(get_db)):
    record = db.query(models.SessionRecord).filter(models.SessionRecord.id == session_id).first()
    if not record:
        raise HTTPException(status_code=404, detail="Session not found")
    db.delete(record)
    db.commit()
    return {"deleted": session_id}
