"""
Server-side knowledge base store.

This is the piece that moves retrieval OFF the phone: the Ayurveda/diet
knowledge base used to ship inside the APK as assets/*.json and get
searched on-device by RagEngine.kt. It now lives here, on the backend,
so the Android app's RAG step becomes a network call to a live server
instead of a bundled file — the KB can be updated, expanded, or swapped
out without shipping a new app build.

Retrieval itself mirrors the same Gaussian-kernel + tag-matching scoring
RagEngine.kt used on-device (so behavior is a straight upgrade, not a
regression), then GuidanceRagAgent (an ADK LlmAgent) takes these
shortlisted candidates and personalises the final wording.
"""
import json
import math
import os
from typing import Any, Dict, List

_DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data")

_ayur_kb: List[Dict[str, Any]] | None = None
_diet_kb: List[Dict[str, Any]] | None = None


def _load(filename: str) -> List[Dict[str, Any]]:
    path = os.path.join(_DATA_DIR, filename)
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _ensure_loaded() -> None:
    global _ayur_kb, _diet_kb
    if _ayur_kb is None:
        _ayur_kb = _load("ayurveda_kb.json")
    if _diet_kb is None:
        _diet_kb = _load("diet_kb.json")


def _gaussian(value: float, center: float, sigma: float) -> float:
    if sigma <= 0:
        return 1.0 if value == center else 0.0
    d = (value - center) / sigma
    return math.exp(-0.5 * d * d)


def _risk_score(patient_risk: str, tags_risk: List[str]) -> float:
    return 1.0 if patient_risk in tags_risk else 0.25


def _fill_template(template: str, glucose: float, bmi: float, hba1c: float) -> str:
    return (
        template.replace("{glucose}", f"{glucose:.0f}")
        .replace("{bmi}", f"{bmi:.1f}")
        .replace("{hba1c}", f"{hba1c:.1f}")
    )


def search_knowledge_base(
    kb_name: str,
    risk_label: str,
    diet_type: str,
    glucose: float,
    bmi: float,
    hba1c: float = 5.5,
    top_k: int = 4,
) -> List[Dict[str, Any]]:
    """
    Retrieves the top_k most relevant entries from either 'ayurveda' or
    'diet' knowledge bases, scored against the patient's live clinical
    vector. This is the function exposed to the ADK RAG agent as a tool,
    and is also callable directly via /api/kb/search for debugging or a
    dependency-free (no-LLM-key) fallback path.
    """
    _ensure_loaded()
    kb = _ayur_kb if kb_name == "ayurveda" else _diet_kb
    scored = []
    for entry in kb:
        tags = entry.get("tags", {})
        rs = _risk_score(risk_label, tags.get("risk", []))
        gs = _gaussian(glucose, tags.get("glucose_center", glucose), tags.get("glucose_sigma", 40))
        bs = _gaussian(bmi, tags.get("bmi_center", bmi), tags.get("bmi_sigma", 6))
        diets = tags.get("diet", ["any"])
        ds = 1.0 if diet_type in diets or "any" in diets else 0.4
        score = rs * 0.4 + gs * 0.25 + bs * 0.15 + ds * 0.2
        scored.append((score, entry))

    scored.sort(key=lambda t: t[0], reverse=True)
    results = []
    for score, entry in scored[:top_k]:
        filled = dict(entry)
        if "description_template" in filled:
            filled["description"] = _fill_template(filled["description_template"], glucose, bmi, hba1c)
        if "text_template" in filled:
            filled["text"] = _fill_template(filled["text_template"], glucose, bmi, hba1c)
        filled["_relevance"] = round(score, 3)
        results.append(filled)
    return results
