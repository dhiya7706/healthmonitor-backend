"""
GuidanceRagAgent — retrieval-augmented generation, but retrieving from
THIS backend's live knowledge base (app/data/*.json, served over the
network) instead of a JSON file bundled inside the Android APK. This is
the piece that replaces RagEngine.kt's on-device asset lookup: the phone
now asks a web server for grounded candidates instead of searching its
own bundled file, so the KB can be updated centrally without an app
release.

Grounding is enforced structurally, not just by prompting: the agent's
only tool is `search_health_kb`, which does deterministic Gaussian-kernel
retrieval (see kb_store.py) against the patient's live vitals. The LLM
is only allowed to personalise phrasing of what that tool returns — it
is instructed never to introduce a remedy or food that didn't come back
from the tool call.
"""
import os

from google.adk.agents import LlmAgent

from . import kb_store

MODEL = os.getenv("ADK_MODEL", "gemini-2.5-flash")


def search_health_kb(kb_name: str, risk_label: str, diet_type: str,
                      glucose: float, bmi: float, hba1c: float) -> dict:
    """
    Retrieves the most relevant Ayurveda or diet knowledge-base entries
    for a patient from the live server-hosted knowledge base.

    Args:
        kb_name: either "ayurveda" or "diet".
        risk_label: "low_risk" | "moderate_risk" | "high_risk".
        diet_type: patient's diet preference, e.g. "vegetarian", "mixed".
        glucose: fasting glucose in mg/dL.
        bmi: body mass index.
        hba1c: HbA1c percent.

    Returns:
        A dict with a "results" list of candidate KB entries, each already
        containing the patient's numbers filled into its template text.
    """
    results = kb_store.search_knowledge_base(
        kb_name=kb_name,
        risk_label=risk_label,
        diet_type=diet_type,
        glucose=glucose,
        bmi=bmi,
        hba1c=hba1c,
    )
    return {"results": results}


rag_agent = LlmAgent(
    name="GuidanceRagAgent",
    model=MODEL,
    description="Retrieves grounded Ayurveda + diet guidance from the server KB and personalises the wording.",
    instruction="""
You produce personalised Ayurveda and diet guidance cards for a patient,
but you are STRICTLY grounded: you must call the `search_health_kb` tool
once for kb_name="ayurveda" and once for kb_name="diet" using the
patient's risk_label, diet_type, glucose, bmi, and hba1c from the
{classification} and the original request context, then build your
output ONLY from what those calls return. Never invent a remedy, herb,
or food item that wasn't in a tool result.

The upstream classification (subtype/reasoning) is available as
{classification} — you may reference it in phrasing (e.g. "given your
RLS-linked pattern...") but do not change any clinical facts.

Respond with ONLY a JSON object, no markdown fences:
{
  "ayurveda": [
    {"icon": "...", "name": "...", "sanskrit": "...", "benefit": "...",
     "description": "...", "dosage": "...", "timing": "...",
     "caution": "...", "source": "RAG+LLM"}
  ],
  "diet": [
    {"icon": "...", "title": "...", "tag": "eat|avoid|limit", "text": "..."}
  ]
}
Include at most 4 ayurveda cards and 5 diet cards, using the tool
results' own icon/name/title/description/text fields as the basis for
each — you may lightly polish phrasing but must preserve every factual
claim (dosage, timing, caution) exactly as retrieved.
""",
    tools=[search_health_kb],
    output_key="guidance",
)
