"""FastAPI app: REST API, WebSocket hub and the static single-page UI."""
from __future__ import annotations

import asyncio
import logging
from contextlib import asynccontextmanager
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

import ai_dispatcher as ai
import database as db
from schemas import (
    BedUpdate,
    DispatchAlert,
    DispatchRequest,
    Hospital,
    RankRequest,
    TriageRequest,
    TriageResponse,
)

load_dotenv()
logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
log = logging.getLogger("dispatcher")
BASE_DIR = Path(__file__).resolve().parent


class ConnectionManager:
    """Tracks open WebSockets and fans events out to every client."""

    def __init__(self) -> None:
        self.active: set[WebSocket] = set()

    async def connect(self, ws: WebSocket) -> None:
        await ws.accept()
        self.active.add(ws)

    def disconnect(self, ws: WebSocket) -> None:
        self.active.discard(ws)

    async def broadcast(self, message: dict) -> None:
        for ws in list(self.active):
            try:
                await ws.send_json(message)
            except Exception:
                self.disconnect(ws)


manager = ConnectionManager()


@asynccontextmanager
async def lifespan(_: FastAPI):
    db.init_db()
    log.info("Dispatcher ready - AI mode: %s", ai.ai_mode())
    yield


app = FastAPI(title="Smart Ambulance Routing & Hospital Bed Availability Dispatcher", lifespan=lifespan)


def hospital_out(h: dict) -> dict:
    status = ai.capacity_status(h["icu_available"] + h["er_available"], h["icu_total"] + h["er_total"])
    return Hospital(**h, overall_status=status).model_dump()


def hospitals_payload() -> list[dict]:
    return [hospital_out(h) for h in db.list_hospitals()]


def alert_out(row: dict) -> dict:
    return DispatchAlert(**row).model_dump(mode="json")


def rank_response(patient: TriageRequest, assessment) -> TriageResponse:
    recs, statuses, message = ai.rank_hospitals(patient, assessment, db.list_hospitals())
    return TriageResponse(assessment=assessment, recommendations=recs, hospitals=statuses, message=message)


# ------------------------------------------------------------------ REST
@app.get("/api/health")
async def health() -> dict:
    return {"status": "ok", "ai_mode": ai.ai_mode(), "model": ai.model_name() if ai.ai_mode() == "gemini" else None}


@app.get("/api/zones")
async def zones() -> list[dict]:
    return db.ZONES


@app.get("/api/hospitals")
async def hospitals() -> list[dict]:
    return hospitals_payload()


@app.post("/api/triage", response_model=TriageResponse)
async def triage(req: TriageRequest) -> TriageResponse:
    """LLM (or rules) classification, then deterministic ranking."""
    assessment = await asyncio.to_thread(ai.triage, req)
    return rank_response(req, assessment)


@app.post("/api/rank", response_model=TriageResponse)
async def rank(body: RankRequest) -> TriageResponse:
    """Re-rank with a known assessment (no LLM call) - used when capacity changes."""
    assessment = body.assessment.model_copy(
        update={"ward": ai.required_ward(body.patient.severity, body.assessment.required_capability)}
    )
    return rank_response(body.patient, assessment)


@app.post("/api/dispatch", response_model=DispatchAlert)
async def dispatch(body: DispatchRequest) -> dict:
    hospital = db.get_hospital(body.hospital_id)
    if hospital is None:
        raise HTTPException(404, "Hospital not found")
    patient, a = body.patient, body.assessment
    ward = ai.required_ward(patient.severity, a.required_capability)  # never trust the client's ward
    straight = ai.haversine_km(patient.pickup_lat, patient.pickup_lng, hospital["lat"], hospital["lng"])
    eta, km = ai.estimate_eta_minutes(straight), round(ai.road_distance_km(straight), 1)

    if not db.reserve_bed(hospital["id"], ward, a.needs_ventilator):
        await manager.broadcast({"type": "beds_updated", "hospitals": hospitals_payload()})
        raise HTTPException(409, f"{hospital['name']} has no free {ai.WARD_LABEL[ward]} bed"
                                 f"{' / ventilator' if a.needs_ventilator else ''} any more. Pick another hospital.")

    briefing, source = await asyncio.to_thread(ai.build_briefing, patient, a, hospital, eta)
    row = db.create_alert({
        "hospital_id": hospital["id"], "severity": patient.severity.value, "patient_age": patient.age,
        "patient_gender": patient.gender, "description": patient.description,
        "capability": a.required_capability.value, "ward": ward, "ventilator_reserved": a.needs_ventilator,
        "suspected_condition": a.suspected_condition, "risk_flags": a.risk_flags, "briefing": briefing,
        "briefing_source": source, "eta_minutes": eta, "distance_km": km,
        "pickup_lat": patient.pickup_lat, "pickup_lng": patient.pickup_lng,
    })
    out = alert_out(row)
    await manager.broadcast({"type": "alert_created", "alert": out, "hospitals": hospitals_payload()})
    return out


@app.get("/api/alerts")
async def alerts(hospital_id: int | None = None) -> list[dict]:
    return [alert_out(r) for r in db.list_alerts(hospital_id)]


async def _transition(alert_id: str, action: str) -> dict:
    try:
        result = db.transition_alert(alert_id, action)
    except ValueError as exc:
        raise HTTPException(409, str(exc)) from exc
    if result is None:
        raise HTTPException(404, "Alert not found")
    row, released = result
    out = alert_out(row)
    event = {"type": "alert_updated", "alert": out}
    if released:
        event["hospitals"] = hospitals_payload()
    await manager.broadcast(event)
    return out


@app.post("/api/alerts/{alert_id}/arrived", response_model=DispatchAlert)
async def patient_arrived(alert_id: str) -> dict:
    return await _transition(alert_id, "arrived")


@app.post("/api/alerts/{alert_id}/admit", response_model=DispatchAlert)
async def admit_free_bed(alert_id: str) -> dict:
    return await _transition(alert_id, "admit")


@app.put("/api/hospitals/{hospital_id}/beds", response_model=Hospital)
async def update_beds(hospital_id: int, body: BedUpdate) -> dict:
    updated = db.set_beds(hospital_id, body.model_dump(exclude_none=True))
    if updated is None:
        raise HTTPException(404, "Hospital not found")
    await manager.broadcast({"type": "beds_updated", "hospitals": hospitals_payload()})
    return hospital_out(updated)


@app.post("/api/admin/reset")
async def reset_demo() -> dict:
    db.reset_db()
    await manager.broadcast({"type": "reset"})
    return {"status": "reset"}


# ------------------------------------------------------------------ WebSocket + static UI
@app.websocket("/ws")
async def websocket_endpoint(ws: WebSocket) -> None:
    await manager.connect(ws)
    try:
        while True:
            if await ws.receive_text() == "ping":
                await ws.send_json({"type": "pong"})
    except WebSocketDisconnect:
        manager.disconnect(ws)
    except Exception:
        manager.disconnect(ws)


app.mount("/static", StaticFiles(directory=BASE_DIR / "static"), name="static")


@app.get("/", include_in_schema=False)
async def index() -> FileResponse:
    return FileResponse(BASE_DIR / "static" / "index.html")
