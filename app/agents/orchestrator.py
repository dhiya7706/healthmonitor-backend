"""
HealthOrchestratorAgent — the single top-level agent the Android app
actually talks to. It owns and sequences the three specialist agents:

    ClassificationAgent  (must run first — everything else reads its output)
          |
          v
    ParallelAgent("GuidanceAndAlerts")
          |-- GuidanceRagAgent    (retrieves + personalises Ayurveda/diet)
          |-- NotificationAgent   (writes the notification-bar payload)

This is ADK's standard "assembly line into a fan-out" pattern: a
SequentialAgent whose second step is itself a ParallelAgent, so the two
independent downstream agents run concurrently once classification is
done, instead of waiting on each other.

`run_agentic_pipeline()` is the only function main.py calls. It:
  1. Tries the real ADK multi-agent run via InMemoryRunner.
  2. If google-adk isn't installed, no LLM API key is configured, or the
     call fails for any reason, falls back to a deterministic,
     dependency-free version of the same three steps (rule-based
     classification + kb_store retrieval with template text, no LLM
     phrasing) — so this endpoint, like the rest of the backend, never
     hard-fails the Android app just because a cloud LLM is unreachable.
"""
import json
import os
import uuid
from typing import Any, Dict

from . import kb_store

_ADK_AVAILABLE = True
try:
    from google.adk.agents import ParallelAgent, SequentialAgent
    from google.adk.runners import InMemoryRunner
    from google.genai import types

    from .classification_agent import classification_agent
    from .notification_agent import notification_agent
    from .rag_agent import rag_agent

    guidance_and_alerts = ParallelAgent(
        name="GuidanceAndAlerts",
        sub_agents=[rag_agent, notification_agent],
        description="Runs guidance retrieval and notification drafting concurrently once classification is done.",
    )

    root_agent = SequentialAgent(
        name="HealthOrchestratorAgent",
        sub_agents=[classification_agent, guidance_and_alerts],
        description="Runs ClassificationAgent, then GuidanceRagAgent + NotificationAgent in parallel.",
    )
except Exception:  # google-adk not installed, or import failed
    _ADK_AVAILABLE = False
    root_agent = None


def _parse_state_json(raw: Any) -> Dict[str, Any]:
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, str):
        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            return {}
    return {}


async def _run_adk_pipeline(payload: Dict[str, Any]) -> Dict[str, Any]:
    app_name = "health_monitor_ai"
    user_id = payload.get("patient_name") or "anonymous"
    runner = InMemoryRunner(agent=root_agent, app_name=app_name)
    session = await runner.session_service.create_session(
        app_name=app_name, user_id=user_id, session_id=str(uuid.uuid4())
    )
    content = types.Content(role="user", parts=[types.Part(text=json.dumps(payload))])

    async for _ in runner.run_async(user_id=user_id, session_id=session.id, new_message=content):
        pass  # we only need the final session state, not the intermediate event stream

    final_session = await runner.session_service.get_session(
        app_name=app_name, user_id=user_id, session_id=session.id
    )
    state = final_session.state
    return {
        "classification": _parse_state_json(state.get("classification")),
        "guidance": _parse_state_json(state.get("guidance")),
        "notification": _parse_state_json(state.get("notification")),
        "engine": "adk",
    }


def _run_deterministic_fallback(payload: Dict[str, Any]) -> Dict[str, Any]:
    """No LLM key / ADK unavailable: rule-based classification + raw KB retrieval, zero network deps."""
    risk_label = payload.get("risk_label", "moderate_risk")
    factors = payload.get("factors", {}) or {}
    clinical = payload.get("clinical", {}) or {}
    diet_type = payload.get("diet_type", "mixed")

    top_factor = max(factors, key=factors.get) if factors else "glucose"
    subtype_map = {
        "high_risk": f"{top_factor}-dominant high-risk pattern",
        "moderate_risk": f"{top_factor}-driven moderate risk pattern",
        "low_risk": "well-controlled, monitoring recommended",
    }
    classification = {
        "subtype": subtype_map.get(risk_label, "General risk pattern"),
        "confidence": round(min(0.95, 0.5 + factors.get(top_factor, 0.0)), 2) if factors else 0.5,
        "reasoning": f"Primary driver identified as '{top_factor}' based on SHAP contribution; "
                     f"overall pattern classified as {risk_label.replace('_', ' ')}.",
        "risk_label": risk_label,
    }

    ayur = kb_store.search_knowledge_base(
        "ayurveda", risk_label, diet_type,
        clinical.get("glucose", 100), clinical.get("bmi", 25), clinical.get("hba1c", 5.5),
    )
    diet = kb_store.search_knowledge_base(
        "diet", risk_label, diet_type,
        clinical.get("glucose", 100), clinical.get("bmi", 25), clinical.get("hba1c", 5.5),
    )
    for e in ayur:
        e["source"] = f"{e.get('source', 'KB')} (rule-based fallback — no LLM)"

    notif_titles = {
        "high_risk": "High risk pattern detected",
        "moderate_risk": "Moderate risk pattern detected",
        "low_risk": "Assessment complete — low risk",
    }
    notification = {
        "title": notif_titles.get(risk_label, "Assessment complete"),
        "body": "Your Ayurveda + diet plan is ready — tap to review.",
        "priority": "high" if risk_label == "high_risk" else "default",
        "channel_id": "health_assessment_alerts",
    }

    return {
        "classification": classification,
        "guidance": {"ayurveda": ayur, "diet": diet},
        "notification": notification,
        "engine": "deterministic_fallback",
    }


async def run_agentic_pipeline(payload: Dict[str, Any]) -> Dict[str, Any]:
    if _ADK_AVAILABLE and os.getenv("GOOGLE_API_KEY"):
        try:
            return await _run_adk_pipeline(payload)
        except Exception as exc:  # any ADK/LLM failure -> degrade gracefully
            fallback = _run_deterministic_fallback(payload)
            fallback["engine_error"] = str(exc)
            return fallback
    return _run_deterministic_fallback(payload)
