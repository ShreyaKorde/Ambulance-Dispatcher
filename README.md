# Smart Ambulance Routing & Hospital Bed Availability Dispatcher

A real-time emergency dispatch app. A paramedic describes the patient and picks up a location; the dispatcher
classifies the case, ranks nearby hospitals by **travel ETA + free beds + specialty fit**, reserves a bed in one
click and pushes a live alert (with an AI-written 3-bullet handoff briefing) to the receiving hospital's ER board.

**Design principle:** deterministic Python owns every number (Haversine distance, ETA, capacity filtering,
weighted scoring). The LLM is used only for clinical triage classification and the ER handoff briefing.
No API key? A rule-based fallback does both, so the full demo still works.

> Demo software. Not a medical device and not for real-world dispatch decisions.

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env                                   # optional: add LLM_API_KEY for Gemini
uvicorn main:app --reload
```

Open <http://127.0.0.1:8000>. The database (`dispatch.db`) is created and seeded on first start.
Needs Python 3.11+ and internet access in the browser for the map tiles and CDN assets (Tailwind, Leaflet, fonts).

| Variable | Purpose |
|---|---|
| `LLM_API_KEY` | Google Gemini key (`GOOGLE_API_KEY` also works). Empty = rule-based mode. |
| `LLM_MODEL` | Default `gemini-2.5-flash` |
| `DB_PATH` | SQLite file, default `dispatch.db` |

## Architecture

```mermaid
flowchart LR
  subgraph Browser["static/index.html (Tailwind + Leaflet)"]
    P[Paramedic console]
    E[ER command board]
    A[Capacity admin]
  end
  P -- "POST /api/triage, /api/dispatch" --> API
  A -- "PUT /api/hospitals/{id}/beds" --> API
  E -- "POST /api/alerts/{id}/arrived | admit" --> API
  subgraph Server["FastAPI (main.py)"]
    API[REST endpoints]
    WS[WebSocket hub /ws]
  end
  API --> AI["ai_dispatcher.py"]
  AI -- "triage + briefing only" --> G[(Gemini 2.5 Flash)]
  AI -- "Haversine, ETA, scoring" --> AI
  API --> DB[(SQLite: hospitals, beds, alerts)]
  API -- "alert_created, alert_updated, beds_updated" --> WS
  WS -- "live events" --> Browser
```

| File | Role |
|---|---|
| `schemas.py` | Pydantic models: `TriageRequest`, `TriageAssessment`, `HospitalRecommendation`, `DispatchAlert`, and helpers |
| `database.py` | Schema, 6 seeded hospitals, atomic bed reservation, alert state machine |
| `ai_dispatcher.py` | Gemini structured triage and briefing, rule-based fallback, Haversine ETA, ranking engine |
| `main.py` | REST API, WebSocket connection manager, serves the UI |
| `static/index.html` | The three-view UI, no build step |

## How ranking works

1. **Triage** (Gemini structured output, or keyword rules): required capability (`Cardiac Care`, `Neuro/Stroke`,
   `Trauma Level 1`, `General ER`), suspected condition, risk flags, ventilator need.
   Rules act as a safety net: the LLM can never downgrade an obvious specialty case to General ER.
2. **Ward**: Critical, or Urgent with a specialty need, requires an **ICU** bed; everything else an **ER** bed.
3. **Filter**: hospitals with 0 free beds in that ward (or 0 ventilators when needed) are excluded, as are
   hospitals lacking the capability (cath lab, stroke unit, trauma level 1; level 2 is accepted at a 0.6 match).
   If nobody qualifies, nearest hospitals with capacity are shown with a stabilise-and-transfer warning.
4. **ETA**: `1 min + (Haversine km x 1.35) / 42 km/h`.
5. **Score (0-100)** = `w_eta x (1 - ETA/40min) + w_beds x bed_score + w_match x capability_match`, with weights
   `0.60/0.20/0.20` for Critical, `0.45/0.30/0.25` for Urgent and `0.35/0.40/0.25` for Moderate.
   The top 3 are returned. Pins are green, yellow (2 or fewer free, or under 25%) or red (full).

## Demo walkthrough

1. **Cardiac case.** Dispatch console, click the *Chest pain* example, choose zone *Shivajinagar*, then
   *Analyze and find hospital*. Triage shows Cardiac Care; only hospitals with a cath lab and free ICU beds appear,
   with the best one routed on the map.
2. **Dispatch.** Click *Dispatch ambulance*. A bed is reserved in SQLite and the ambulance animates along the route.
3. **ER board.** Open *ER command board*. The alert arrived instantly over WebSocket with a countdown and the
   3-bullet briefing. Click *Patient arrived*, then *Admit / free bed* to release the held bed.
4. **Force a reroute.** Run the same analysis again, then open *Network capacity* in a second window and
   click *Mark full* on the top-ranked hospital. The recommendations re-rank live and a toast names the new best hospital.
5. **Try other cases.** *Stroke signs* routes to stroke units, *Road accident* to Trauma Level 1, *Fall* to the
   nearest ER with a free general bed. *Reset demo data* restores the seed.

## API

| Method and path | Description |
|---|---|
| `POST /api/triage` | Classify (LLM or rules) and rank hospitals |
| `POST /api/rank` | Re-rank with an existing assessment, no LLM call |
| `POST /api/dispatch` | Reserve a bed atomically (409 if it ran out), create the alert, broadcast |
| `GET /api/alerts` | Alerts, optional `?hospital_id=` |
| `POST /api/alerts/{id}/arrived` | Mark patient at the door (bed stays held) |
| `POST /api/alerts/{id}/admit` | Complete the case and free the held bed and ventilator |
| `GET /api/hospitals`, `PUT /api/hospitals/{id}/beds` | Read and edit capacity |
| `POST /api/admin/reset` | Restore seed data |
| `WS /ws` | Events: `alert_created`, `alert_updated`, `beds_updated`, `reset` |

## Notes

- Seed hospitals are fictional; edit `SEED_HOSPITALS` and `ZONES` in `database.py` to model your own city
  (delete `dispatch.db` or use *Reset demo data* to re-seed).
- The route line optionally fetches road geometry from the public OSRM demo server and falls back to a straight line.
  ETAs always come from the deterministic estimate above.
- Bed reservation uses a conditional `UPDATE ... WHERE available > 0`, so two paramedics cannot take the last bed.

- ## preview
- <img width="1883" height="913" alt="Screenshot 2026-12-05 194828" src="https://github.com/user-attachments/assets/188f5399-b15e-4227-be43-b18ba988a866" />

