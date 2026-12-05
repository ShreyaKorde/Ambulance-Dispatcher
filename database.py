"""SQLite layer: schema, seed data of 6 hospitals, atomic bed reservation and alert storage."""
from __future__ import annotations

import json
import os
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Iterator, Optional

WARD_COLUMN = {"icu": "icu_available", "er": "er_available"}

# Preset pickup zones for the intake form (name, lat, lng).
ZONES = [
    {"name": "Shivajinagar", "lat": 18.5308, "lng": 73.8475},
    {"name": "Kothrud", "lat": 18.5074, "lng": 73.8077},
    {"name": "Hadapsar", "lat": 18.5089, "lng": 73.9260},
    {"name": "Viman Nagar", "lat": 18.5679, "lng": 73.9143},
    {"name": "Hinjewadi", "lat": 18.5912, "lng": 73.7389},
    {"name": "Swargate", "lat": 18.5018, "lng": 73.8636},
    {"name": "Pimpri", "lat": 18.6298, "lng": 73.7997},
    {"name": "Camp", "lat": 18.5196, "lng": 73.8780},
]

# name, address, lat, lng, trauma_level (1 = highest), cath_lab, stroke_unit,
# (icu_total, icu_avail), (vent_total, vent_avail), (er_total, er_avail)
SEED_HOSPITALS = [
    ("City Heart & Vascular Institute", "Camp, Central Zone", 18.5167, 73.8795, 2, 1, 1, (16, 7), (10, 5), (24, 11)),
    ("Metro General & Trauma Centre", "Shivajinagar, Central Zone", 18.5362, 73.8420, 1, 1, 1, (30, 6), (18, 8), (40, 15)),
    ("Riverside Neuro Sciences Hospital", "Kothrud, West Zone", 18.5121, 73.8190, 3, 0, 1, (20, 4), (12, 3), (18, 7)),
    ("Eastside Multispecialty Hospital", "Hadapsar, East Zone", 18.5042, 73.9205, 2, 1, 0, (12, 2), (6, 2), (20, 9)),
    ("Northgate Community Hospital", "Viman Nagar, North-East Zone", 18.5602, 73.9120, 3, 0, 0, (6, 1), (3, 1), (16, 8)),
    ("Hinjewadi Medical Center", "Hinjewadi, West Zone", 18.5875, 73.7380, 2, 0, 1, (10, 5), (5, 3), (14, 6)),
]

SCHEMA = """
CREATE TABLE IF NOT EXISTS hospitals (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL,
    address TEXT NOT NULL,
    lat REAL NOT NULL,
    lng REAL NOT NULL,
    trauma_level INTEGER NOT NULL,
    has_cath_lab INTEGER NOT NULL,
    has_stroke_unit INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS beds (
    hospital_id INTEGER PRIMARY KEY REFERENCES hospitals(id) ON DELETE CASCADE,
    icu_total INTEGER NOT NULL, icu_available INTEGER NOT NULL,
    vent_total INTEGER NOT NULL, vent_available INTEGER NOT NULL,
    er_total INTEGER NOT NULL, er_available INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS alerts (
    id TEXT PRIMARY KEY,
    hospital_id INTEGER NOT NULL REFERENCES hospitals(id),
    status TEXT NOT NULL,
    severity TEXT NOT NULL,
    patient_age INTEGER NOT NULL,
    patient_gender TEXT NOT NULL,
    description TEXT NOT NULL,
    capability TEXT NOT NULL,
    ward TEXT NOT NULL,
    ventilator_reserved INTEGER NOT NULL,
    suspected_condition TEXT NOT NULL,
    risk_flags TEXT NOT NULL,
    briefing TEXT NOT NULL,
    briefing_source TEXT NOT NULL,
    eta_minutes REAL NOT NULL,
    distance_km REAL NOT NULL,
    pickup_lat REAL NOT NULL,
    pickup_lng REAL NOT NULL,
    bed_released INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
"""

HOSPITAL_SELECT = """
SELECT h.id, h.name, h.address, h.lat, h.lng, h.trauma_level, h.has_cath_lab, h.has_stroke_unit,
       b.icu_total, b.icu_available, b.vent_total, b.vent_available, b.er_total, b.er_available
FROM hospitals h JOIN beds b ON b.hospital_id = h.id
"""


def db_path() -> str:
    return os.getenv("DB_PATH", "dispatch.db")


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


@contextmanager
def get_conn() -> Iterator[sqlite3.Connection]:
    conn = sqlite3.connect(db_path(), timeout=10)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def _seed(conn: sqlite3.Connection) -> None:
    for name, address, lat, lng, trauma, cath, stroke, icu, vent, er in SEED_HOSPITALS:
        cur = conn.execute(
            "INSERT INTO hospitals (name, address, lat, lng, trauma_level, has_cath_lab, has_stroke_unit) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            (name, address, lat, lng, trauma, cath, stroke),
        )
        conn.execute(
            "INSERT INTO beds VALUES (?, ?, ?, ?, ?, ?, ?)",
            (cur.lastrowid, icu[0], icu[1], vent[0], vent[1], er[0], er[1]),
        )


def init_db() -> None:
    with get_conn() as conn:
        conn.execute("PRAGMA journal_mode = WAL")
        conn.executescript(SCHEMA)
        if conn.execute("SELECT COUNT(*) FROM hospitals").fetchone()[0] == 0:
            _seed(conn)


def reset_db() -> None:
    """Restore the original seeded network and clear all alerts."""
    with get_conn() as conn:
        conn.executescript("DROP TABLE IF EXISTS alerts; DROP TABLE IF EXISTS beds; DROP TABLE IF EXISTS hospitals;")
    init_db()


# ---------------------------------------------------------------- hospitals / beds
def _hospital(row: sqlite3.Row) -> dict:
    d = dict(row)
    d["has_cath_lab"] = bool(d["has_cath_lab"])
    d["has_stroke_unit"] = bool(d["has_stroke_unit"])
    return d


def list_hospitals() -> list[dict]:
    with get_conn() as conn:
        return [_hospital(r) for r in conn.execute(HOSPITAL_SELECT + " ORDER BY h.id")]


def get_hospital(hospital_id: int) -> Optional[dict]:
    with get_conn() as conn:
        row = conn.execute(HOSPITAL_SELECT + " WHERE h.id = ?", (hospital_id,)).fetchone()
    return _hospital(row) if row else None


def _release(conn: sqlite3.Connection, hospital_id: int, ward: str, ventilator: bool) -> None:
    col, total = WARD_COLUMN[ward], WARD_COLUMN[ward].replace("_available", "_total")
    conn.execute(f"UPDATE beds SET {col} = MIN({total}, {col} + 1) WHERE hospital_id = ?", (hospital_id,))
    if ventilator:
        conn.execute(
            "UPDATE beds SET vent_available = MIN(vent_total, vent_available + 1) WHERE hospital_id = ?",
            (hospital_id,),
        )


def reserve_bed(hospital_id: int, ward: str, ventilator: bool) -> bool:
    """Atomically hold one bed (and optionally one ventilator). False if capacity ran out."""
    col = WARD_COLUMN[ward]
    with get_conn() as conn:
        cur = conn.execute(
            f"UPDATE beds SET {col} = {col} - 1 WHERE hospital_id = ? AND {col} > 0", (hospital_id,)
        )
        if cur.rowcount == 0:
            return False
        if ventilator:
            cur = conn.execute(
                "UPDATE beds SET vent_available = vent_available - 1 WHERE hospital_id = ? AND vent_available > 0",
                (hospital_id,),
            )
            if cur.rowcount == 0:
                conn.rollback()
                return False
    return True


def set_beds(hospital_id: int, changes: dict) -> Optional[dict]:
    """Apply admin edits; available counts are always clamped to 0..total."""
    with get_conn() as conn:
        row = conn.execute("SELECT * FROM beds WHERE hospital_id = ?", (hospital_id,)).fetchone()
        if row is None:
            return None
        cur = dict(row)
        for kind in ("icu", "vent", "er"):
            if changes.get(f"{kind}_total") is not None:
                cur[f"{kind}_total"] = changes[f"{kind}_total"]
            if changes.get(f"{kind}_available") is not None:
                cur[f"{kind}_available"] = changes[f"{kind}_available"]
            cur[f"{kind}_available"] = max(0, min(cur[f"{kind}_available"], cur[f"{kind}_total"]))
        conn.execute(
            "UPDATE beds SET icu_total=?, icu_available=?, vent_total=?, vent_available=?, "
            "er_total=?, er_available=? WHERE hospital_id=?",
            (cur["icu_total"], cur["icu_available"], cur["vent_total"], cur["vent_available"],
             cur["er_total"], cur["er_available"], hospital_id),
        )
    return get_hospital(hospital_id)


# ---------------------------------------------------------------- alerts
ALERT_SELECT = "SELECT a.*, h.name AS hospital_name FROM alerts a JOIN hospitals h ON h.id = a.hospital_id"


def _alert(row: sqlite3.Row) -> dict:
    d = dict(row)
    d["alert_id"] = d.pop("id")
    d["risk_flags"] = json.loads(d["risk_flags"])
    d["briefing"] = json.loads(d["briefing"])
    d["ventilator_reserved"] = bool(d["ventilator_reserved"])
    d["bed_released"] = bool(d["bed_released"])
    return d


def create_alert(a: dict) -> dict:
    alert_id, now = uuid.uuid4().hex[:8].upper(), _now()
    with get_conn() as conn:
        conn.execute(
            "INSERT INTO alerts (id, hospital_id, status, severity, patient_age, patient_gender, description, "
            "capability, ward, ventilator_reserved, suspected_condition, risk_flags, briefing, briefing_source, "
            "eta_minutes, distance_km, pickup_lat, pickup_lng, bed_released, created_at, updated_at) "
            "VALUES (?, ?, 'en_route', ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0, ?, ?)",
            (alert_id, a["hospital_id"], a["severity"], a["patient_age"], a["patient_gender"], a["description"],
             a["capability"], a["ward"], int(a["ventilator_reserved"]), a["suspected_condition"],
             json.dumps(a["risk_flags"]), json.dumps(a["briefing"]), a["briefing_source"],
             a["eta_minutes"], a["distance_km"], a["pickup_lat"], a["pickup_lng"], now, now),
        )
    return get_alert(alert_id)  # type: ignore[return-value]


def get_alert(alert_id: str) -> Optional[dict]:
    with get_conn() as conn:
        row = conn.execute(ALERT_SELECT + " WHERE a.id = ?", (alert_id,)).fetchone()
    return _alert(row) if row else None


def list_alerts(hospital_id: Optional[int] = None, limit: int = 100) -> list[dict]:
    sql, args = ALERT_SELECT, []
    if hospital_id is not None:
        sql += " WHERE a.hospital_id = ?"
        args.append(hospital_id)
    sql += " ORDER BY a.created_at DESC, a.rowid DESC LIMIT ?"
    args.append(limit)
    with get_conn() as conn:
        return [_alert(r) for r in conn.execute(sql, args)]


def transition_alert(alert_id: str, action: str) -> Optional[tuple[dict, bool]]:
    """Move an alert along en_route -> arrived -> completed.

    'arrived' marks the patient at the door (bed stays held).
    'admit' completes the case and frees the held bed/ventilator back to the pool.
    Returns (alert, bed_was_released), None if unknown, raises ValueError on invalid transitions.
    """
    released = False
    with get_conn() as conn:
        row = conn.execute("SELECT * FROM alerts WHERE id = ?", (alert_id,)).fetchone()
        if row is None:
            return None
        now = _now()
        if action == "arrived":
            if row["status"] != "en_route":
                raise ValueError(f"Alert is already {row['status'].replace('_', ' ')}")
            conn.execute("UPDATE alerts SET status='arrived', updated_at=? WHERE id=?", (now, alert_id))
        elif action == "admit":
            if row["status"] == "completed":
                raise ValueError("Alert is already completed")
            if not row["bed_released"]:
                _release(conn, row["hospital_id"], row["ward"], bool(row["ventilator_reserved"]))
                released = True
            conn.execute(
                "UPDATE alerts SET status='completed', bed_released=1, updated_at=? WHERE id=?", (now, alert_id)
            )
        else:
            raise ValueError(f"Unknown action '{action}'")
    return get_alert(alert_id), released  # type: ignore[return-value]
