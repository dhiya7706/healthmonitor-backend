# HealthMonitorAI Backend

A small FastAPI server that the Android app talks to for patient session
history. This is what actually fixes the original bug: previously, session
history lived only in the phone app's in-memory `ViewModel`, which resets
to empty every time Android kills the app process in the background — so
each new login (or even each app relaunch) you'd only ever see the one
entry created in that session. Now every session, from every patient login,
is persisted permanently in a real database.

There are two ways to run it — **cloud is recommended** since it removes
the "phone and server must be on the same Wi-Fi" requirement entirely.

## 1a. Cloud deployment (recommended — reachable from anywhere, any network)

This gives you a public HTTPS URL and a managed Postgres database, so the
admin dashboard has one permanent store that every patient login writes to,
regardless of what network the phone is on.

Using [Render](https://render.com) (has a free tier, no credit card needed
for the free plan):

1. Push this repo to GitHub (or fork it).
2. In the Render dashboard: **New → Blueprint**, point it at the repo. It
   reads `backend/render.yaml` and provisions both the web service and a
   free Postgres database automatically, wiring `DATABASE_URL` between them.
3. Render generates a random `API_KEY` for you — copy it from the service's
   **Environment** tab.
4. Once deployed, Render gives you a URL like
   `https://healthmonitor-backend-xxxx.onrender.com`.

Any other host that can run a Dockerfile + give you a Postgres connection
string works the same way (Railway, Fly.io, a DigitalOcean droplet, etc.) —
just set `DATABASE_URL` and `API_KEY` as environment variables; `database.py`
picks up `DATABASE_URL` automatically and switches from SQLite to Postgres.

In the app's Admin Login screen, set:
- **Server URL:** the `https://...onrender.com` URL from step 4
- **API Key:** the value from step 3

Tap **Test Connection** — it calls `/health` and tells you if the phone can
reach the server. Since this is a public HTTPS address, it works over Wi-Fi
or mobile data, from any location, not just your home network.

*(Free-tier services on Render sleep after inactivity and take ~30-50s to*
*wake on the next request — fine for personal use; upgrade to a paid plan*
*to avoid the cold start if that matters for you.)*

## 1b. Local Docker (alternative — same Wi-Fi network only)

You need Docker and Docker Compose installed on a computer (your laptop, a
home server) that stays reachable on your local network.

```bash
cd backend
cp .env.example .env
# edit .env and set a real API_KEY (any long random string)
docker compose up -d --build
```

Check it's alive: `curl http://localhost:8000/health` → `{"status":"ok"}`

`localhost` only means "this device" — from your phone, you need the
*computer's* LAN IP (Windows: `ipconfig`; macOS: `ipconfig getifaddr en0`;
Linux: `hostname -I`), and the phone and computer must be on the **same
Wi-Fi network**. In the Admin Login screen, set Server URL to
`http://192.168.1.42:8000` (your actual IP + port 8000) and the API Key
from `.env`.

## 3. What syncs, and how

- Every time a session/reading is logged in the app, it's POSTed to
  `POST /api/sessions` (with the `X-API-Key` header) and saved permanently.
- The Admin Dashboard's session list, daily chart, and risk breakdown all
  load from `GET /api/sessions` — the full persisted history, not just the
  current app session — so every past login's entries stay visible forever
  (until you delete them).
- If the phone can't reach the server (wrong Wi-Fi, server down, wrong
  IP), the app falls back to showing only its local in-memory data for
  that session, and the dashboard shows a "🔴 Offline — local only" badge
  instead of silently failing.

## 4. Data lifecycle

- Data lives in a Docker named volume (`healthmonitor_data`), not inside
  the container — so `docker compose down` / rebuilding the image does
  **not** delete patient history.
- `docker compose down -v` **does** delete it (removes the volume too) —
  only do this if you actually want to wipe everything.
- To back up: copy the SQLite file out of the volume, e.g.
  `docker cp healthmonitor-backend:/data/sessions.db ./backup.db`

## 5. Security notes

- Auth here is a single shared API key, not per-user login — appropriate
  for "one app, one operator," not a multi-clinic deployment.
- **Cloud deployment (1a):** Render (and similar hosts) terminates HTTPS
  for you automatically, so traffic is encrypted with no extra setup.
- **Local Docker (1b):** traffic is plain HTTP. That's fine on your own
  trusted home Wi-Fi, but if you ever expose port 8000 to the public
  internet, put this behind a reverse proxy with HTTPS (e.g. Caddy or
  nginx with Let's Encrypt) first — don't port-forward 8000 directly.

## 6. Multi-agent orchestration (Google ADK)

`app/agents/` holds four Google [Agent Development Kit](https://google.github.io/adk-docs/) agents:

```
HealthOrchestratorAgent   (SequentialAgent — the root; Android only ever calls this)
  └─ ClassificationAgent    (LlmAgent — reads GBC score + SHAP factors, outputs a refined subtype/reasoning)
  └─ GuidanceAndAlerts      (ParallelAgent — runs these two concurrently once classification is done)
       ├─ GuidanceRagAgent    (LlmAgent + search_health_kb tool — retrieves from the server KB, personalises wording)
       └─ NotificationAgent   (LlmAgent — writes the Android notification-bar title/body/priority)
```

- `POST /api/agents/analyze` — the only endpoint the app calls. Send the
  GBC result (`risk_label`, `risk_score`, `factors`, `clinical`,
  `diet_type`); get back `classification`, `guidance` (ayurveda + diet
  cards), and `notification` (title/body/priority for the phone to post).
- `GET /api/kb/search?kb=ayurveda&risk_label=...` — raw retrieval against
  the server-hosted knowledge base (`app/data/ayurveda_kb.json` /
  `diet_kb.json`) with no LLM step — this is the "web health server RAG"
  path replacing the phone's old bundled-JSON lookup, usable standalone.

**Setup:** `pip install google-adk google-genai`, then set `GOOGLE_API_KEY`
in `.env` (free key from [aistudio.google.com/apikey](https://aistudio.google.com/apikey)).
If you'd rather run through a GCP project via Vertex AI, set
`GOOGLE_GENAI_USE_VERTEXAI=true` + `GOOGLE_CLOUD_PROJECT` /
`GOOGLE_CLOUD_LOCATION` instead.

**Resilience:** if `google-adk` isn't installed, `GOOGLE_API_KEY` isn't
set, or the LLM call fails for any reason, `/api/agents/analyze`
automatically falls back to a deterministic, dependency-free version of
the same three steps (`app/agents/orchestrator.py::_run_deterministic_fallback`)
— rule-based classification + raw KB retrieval, no LLM phrasing. The
response includes `"engine": "adk"` or `"engine": "deterministic_fallback"`
so the app/you can tell which path actually ran.
