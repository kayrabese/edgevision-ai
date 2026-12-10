import sys
from pathlib import Path
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from api import app

client = TestClient(app)


def test_health_endpoint():
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok", "service": "edgevision-ai"}


def test_evaluate_and_query_flow(tmp_path, monkeypatch):
    db_file = tmp_path / "api_test.db"
    monkeypatch.setenv("EDGEVISION_DB_PATH", str(db_file))

    payload = {
        "inference_ms": 19.2,
        "detections": [
            {"label": "person", "confidence": 0.94, "bbox": [80, 80, 140, 200]},
            {"label": "forklift", "confidence": 0.96, "bbox": [110, 100, 220, 220]},
        ],
    }

    eval_resp = client.post("/api/v1/evaluate", json=payload)
    assert eval_resp.status_code == 200
    body = eval_resp.json()
    assert body["detected_events"] >= 2
    assert len(body["critical_reports"]) >= 1
    assert body["critical_reports"][0]["severity"] == "CRITICAL"

    summary_resp = client.get("/api/v1/summary")
    assert summary_resp.status_code == 200
    summary = summary_resp.json()
    assert summary["total_events"] >= 2
    assert summary["critical_events"] >= 1

    events_resp = client.get("/api/v1/events?limit=5")
    assert events_resp.status_code == 200
    assert len(events_resp.json()["events"]) >= 2
