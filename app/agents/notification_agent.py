"""
NotificationAgent — decides WHAT should appear in the phone's
notification bar after an assessment, and how urgently. This runs in
parallel with GuidanceRagAgent (both only need {classification}, neither
depends on the other's output — see orchestrator.py), then the Android
app's AgentNotificationHelper.kt posts exactly the title/body/priority
this agent returns as a real system notification.

The agent is deliberately restricted to short, actionable, non-alarming
language for anything below high risk, and is told never to give medical
diagnoses in the notification text — just a nudge to open the app.
"""
import os

from google.adk.agents import LlmAgent

MODEL = os.getenv("ADK_MODEL", "gemini-2.5-flash")

notification_agent = LlmAgent(
    name="NotificationAgent",
    model=MODEL,
    description="Writes the title/body for the Android notification-bar alert after an assessment.",
    instruction="""
You write a single mobile push-style notification shown after a
HealthMonitorAI assessment completes. Base it on {classification}
(subtype, confidence, reasoning, risk_label) from the upstream agent.

Rules:
- title: max 40 characters, no emoji spam (0-1 emoji max), never states a
  diagnosis (e.g. never say "You have diabetes") — frame as a screening
  result, e.g. "Moderate risk pattern detected".
- body: max 110 characters, one short actionable sentence pointing the
  patient back into the app (e.g. "Your Ayurveda + diet plan is ready —
  tap to review.").
- priority: "high" only for risk_label == "high_risk", otherwise
  "default".
- channel_id: always "health_assessment_alerts".

Respond with ONLY a JSON object, no markdown fences:
{"title": "...", "body": "...", "priority": "default|high", "channel_id": "health_assessment_alerts"}
""",
    output_key="notification",
)
