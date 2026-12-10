import os
import sys
from pathlib import Path
from typing import List, Tuple

from fastapi import FastAPI
from pydantic import BaseModel, Field

# src klasorunu import yoluna ekle
sys.path.insert(0, str(Path(__file__).resolve().parent))

from database import SafetyAnalyticsDB
from risk_engine import Detection, SpatialRiskEngine
from vlm_reporter import VLMIncidentReporter

DEFAULT_ZONES = {
    "LOADING_DOCK_A": [(0.0, 0.0), (300.0, 0.0), (300.0, 300.0), (0.0, 300.0)],
}

app = FastAPI(
    title="EdgeVision AI Safety API",
    description="Endustriyel depo guvenlik analitigi, SQL raporlama ve VLM olay servisi.",
    version="1.0.0",
)

engine = SpatialRiskEngine(restricted_zones=DEFAULT_ZONES)
reporter = VLMIncidentReporter()


def get_db() -> SafetyAnalyticsDB:
    db_path = os.getenv("EDGEVISION_DB_PATH", "edgevision.db")
    return SafetyAnalyticsDB(db_path=db_path)


class DetectionInput(BaseModel):
    label: str = Field(..., examples=["person", "forklift"])
    confidence: float = Field(..., ge=0.0, le=1.0)
    bbox: Tuple[float, float, float, float]


class FrameEvaluateRequest(BaseModel):
    detections: List[DetectionInput]
    inference_ms: float = Field(default=18.5, ge=0.0)


@app.get("/health")
def health_check():
    return {"status": "ok", "service": "edgevision-ai"}


@app.get("/api/v1/summary")
def get_summary():
    db = get_db()
    try:
        return db.get_summary_report()
    finally:
        db.close()


@app.get("/api/v1/events")
def get_recent_events(limit: int = 20):
    db = get_db()
    try:
        rows = db.conn.execute(
            """
            SELECT id, timestamp, event_type, severity, zone_name, distance_px, inference_ms, details
            FROM risk_events
            ORDER BY id DESC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()
        return {"events": [dict(row) for row in rows]}
    finally:
        db.close()


@app.post("/api/v1/evaluate")
def evaluate_frame(payload: FrameEvaluateRequest):
    detections = [
        Detection(label=d.label, confidence=d.confidence, bbox=d.bbox)
        for d in payload.detections
    ]
    events = engine.evaluate(detections)

    db = get_db()
    reports = []
    try:
        for ev in events:
            db.log_event(ev, inference_ms=payload.inference_ms)
            if ev.severity == "CRITICAL":
                reports.append(reporter.generate_report(ev).to_dict())
    finally:
        db.close()

    return {
        "detected_events": len(events),
        "critical_reports": reports,
    }
