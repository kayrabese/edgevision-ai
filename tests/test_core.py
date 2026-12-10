import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from database import SafetyAnalyticsDB
from risk_engine import Detection, SpatialRiskEngine, point_in_polygon


def test_point_in_polygon():
    square = [(0, 0), (100, 0), (100, 100), (0, 100)]
    assert point_in_polygon((50, 50), square) is True
    assert point_in_polygon((150, 50), square) is False


def test_risk_engine_detects_intrusion_and_near_miss():
    zones = {"DOCK_A": [(0, 0), (200, 0), (200, 200), (0, 200)]}
    engine = SpatialRiskEngine(zones, near_miss_threshold_px=120.0, critical_threshold_px=60.0)

    detections = [
        Detection("person", 0.90, (50, 50, 90, 110)),
        Detection("forklift", 0.93, (80, 60, 140, 120)),
    ]
    events = engine.evaluate(detections)
    event_types = {e.event_type for e in events}

    assert "ZONE_INTRUSION" in event_types
    assert "NEAR_MISS" in event_types


def test_sql_analytics_persistence(tmp_path):
    db_file = tmp_path / "test_safety.db"
    db = SafetyAnalyticsDB(str(db_file))
    zones = {"DOCK_A": [(0, 0), (200, 0), (200, 200), (0, 200)]}
    engine = SpatialRiskEngine(zones)

    events = engine.evaluate([Detection("person", 0.95, (20, 20, 60, 80))])
    for ev in events:
        db.log_event(ev, inference_ms=22.4)

    summary = db.get_summary_report()
    db.close()

    assert summary["total_events"] == 1
    assert summary["critical_events"] == 1
    assert summary["avg_inference_ms"] == 22.4
