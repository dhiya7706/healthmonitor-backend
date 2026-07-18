"""
ClassificationAgent — runs AFTER GBCEngine (see app/utils/GBCEngine.kt on the
Android side). GBC already produces a numeric risk score (0-1), a coarse
label (low/moderate/high_risk), and real SHAP feature attributions. This
agent's job is NOT to replace that scoring — it takes the score + SHAP
factors as grounded evidence and reasons over them the way a clinician
would, to produce a more specific, human-readable classification:
subtype (e.g. "RLS-linked glucose dysregulation" vs "classic
insulin-resistance pattern"), a confidence note, and a one-paragraph
clinical rationale referencing the actual driving factors — instead of
just echoing the coarse label.

It never invents a risk score of its own; it strictly grounds its output
in the `risk_score`, `risk_label`, and `factors` fields handed to it.
"""
import os

from google.adk.agents import LlmAgent

MODEL = os.getenv("ADK_MODEL", "gemini-2.5-flash")

classification_agent = LlmAgent(
    name="ClassificationAgent",
    model=MODEL,
    description="Refines the GBC risk score + SHAP factors into a specific clinical classification.",
    instruction="""
You are a clinical reasoning assistant working strictly from evidence that
has already been computed — you do not diagnose independently and you do
not invent numbers.

You will receive a JSON object in the user message with this shape:
{
  "risk_label": "low_risk" | "moderate_risk" | "high_risk",
  "risk_score": float 0..1,
  "factors": { "<feature name>": <SHAP contribution, float>, ... },
  "clinical": { "glucose": float, "bmi": float, "hba1c": float, "bp": float,
                "age": int, "insulin": float, "waist": float, ... },
  "diet_type": string,
  "patient_name": string
}

Task:
1. Identify the 2-3 SHAP factors with the largest positive contribution.
2. Based on those specific drivers (e.g. glucose + waist + insulin vs.
   glucose + family history + age), name a short clinical SUBTYPE label
   (max 6 words) that is more specific than the coarse risk_label —
   for example "RLS-linked glucose dysregulation", "insulin-resistance
   dominant pattern", "age/genetic risk dominant pattern", or
   "well-controlled, monitoring recommended" for low risk.
3. Write a `confidence` float 0..1 reflecting how strongly the top
   factors dominate the score (concentrated drivers = higher confidence).
4. Write a 2-3 sentence `reasoning` string in plain clinical language,
   citing the actual factor names and values you were given — never
   invent a factor or number that wasn't provided.

Respond with ONLY a JSON object, no markdown fences, no prose outside it:
{
  "subtype": "...",
  "confidence": 0.0,
  "reasoning": "...",
  "risk_label": "<echo the input risk_label unchanged>"
}
""",
    output_key="classification",
)
