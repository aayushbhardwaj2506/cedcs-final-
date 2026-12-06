# CEDCS: Emergency Hospital Routing

**AI-assisted, safety-bounded routing of emergency patients to the right hospital.** A caller's free-text description goes in; a ranked, explained hospital recommendation comes out, with live maps and road routes.

The core principle: **the AI agents interpret, a deterministic core decides, and guardrails can only escalate or block.** No LLM is ever on the path of a hard decision.

```
free text ─► Intake ─► Triage ─► Red flags ─► Discovery ─► Resources              AI layer: interprets
                                                  │
     Requirements ─► Freshness ─► Eligibility ─► Escalation ─► Ranking ─► Engine     deterministic core: decides
                                                  │
                                  Validation gate ─► Explanation ─► recommendation
```

## Highlights

- **Multi-agent pipeline:** Intake, Triage, Clarifier, Critic, Advisor and Narrator agents, each with strictly limited authority and a rule-based fallback, so an LLM outage degrades a case instead of failing it.
- **Hard safety gates without LLMs:** eligibility, ranking arithmetic, engine re-verification, red-flag rules and the validation gate are all deterministic.
- **Real hospitals:** discovered live from OpenStreetMap around the patient's GPS location, with real road travel times.
- **Live command view:** Leaflet map with a radar search, live markers, road routes, a per-step latency waterfall and the reasoning behind every step.
- **More modules:** hospital portal for reporting beds and equipment, emergency dispatch, saved run history, an analytics dashboard and scene analysis from photos or live video.

## Tech stack

| Layer | Used |
|---|---|
| Backend | Python, FastAPI, Pydantic |
| AI | Groq and NVIDIA-hosted LLMs, CrewAI agent definitions |
| Data | PostgreSQL + PostGIS, OpenStreetMap, LocationIQ |
| Frontend | HTML, JavaScript, Leaflet (vendored, no CDN) |
| Quality | pytest suite, schema validation on every agent output |
| Deploy | Render Blueprint (`render.yaml`) |

## Quick start

```bash
cd cedcs-app
pip install -r requirements.txt
cp .env.example .env      # GROQ_API_KEY, LOCATIONIQ_KEY, DATABASE_URL (all optional)
python scripts/run_all.py # UI at http://127.0.0.1:8001 (needs Docker for Postgres/PostGIS)
```

With no keys set, the system runs fully offline on its rule-based stages.

Run the tests:

```bash
cd cedcs-app
python -m pytest -q
```

**Full documentation:** architecture, agent roles, modes, the live map, dispatch, the hospital portal and analytics are in [`cedcs-app/README.md`](cedcs-app/README.md).

## Important

This is a research prototype and decision-support tool, **not a medical device**. Hospital beds and equipment are unknown unless a hospital reports them, and the ambulance directory and e-mail alerts are simulated. Secrets are never committed; see `cedcs-app/.env.example`.
