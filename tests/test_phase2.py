import json
import sys
from pathlib import Path
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from auto_labeler import ActiveLearningAutoLabeler, RawDetection, bbox_to_yolo
from risk_engine import RiskEvent
from train_yolo import TrainConfig, run_training_pipeline, validate_config
from vlm_reporter import VLMIncidentReporter


def test_bbox_to_yolo_normalization():
    xc, yc, w, h = bbox_to_yolo((100, 100, 300, 300), img_width=400, img_height=400)
    assert (xc, yc, w, h) == (0.5, 0.5, 0.5, 0.5)


def test_active_learning_auto_labeler(tmp_path):
    labeler = ActiveLearningAutoLabeler(output_dir=str(tmp_path))
    detections = [
        RawDetection("person", 0.92, (50, 50, 150, 250)),     # Otomatik onaylanir
        RawDetection("forklift", 0.50, (200, 100, 400, 300)), # Insan onayina gider
        RawDetection("pallet", 0.15, (10, 10, 40, 40)),       # Esik altinda, elenir
    ]
    stats = labeler.process_frame("cam01.jpg", 640, 480, detections)

    assert stats["auto_approved"] == 1
    assert stats["sent_to_review"] == 1
    assert (tmp_path / "labels" / "auto_approved" / "cam01.txt").exists()

    review_file = tmp_path / "review_queue" / "needs_human_review.json"
    review_data = json.loads(review_file.read_text(encoding="utf-8"))
    assert len(review_data) == 1
    assert review_data[0]["label"] == "forklift"


def test_train_config_validation_and_dry_run():
    valid_cfg = TrainConfig(epochs=10, imgsz=640, batch=8, export_format="engine")
    assert run_training_pipeline(valid_cfg, dry_run=True) is None

    invalid_cfg = TrainConfig(imgsz=600)  # 32'nin kati degil
    with pytest.raises(ValueError):
        validate_config(invalid_cfg)


def test_vlm_reporter_offline_fallback():
    event = RiskEvent(
        event_type="NEAR_MISS",
        severity="CRITICAL",
        zone_name="MAIN_AISLE",
        distance_px=45.0,
        details="Forklift-Yaya yakin temas riski: 45.0px",
    )
    reporter = VLMIncidentReporter(api_key="")
    report = reporter.generate_report(event)

    assert report.mode == "offline_nlp_fallback"
    assert report.severity == "CRITICAL"
    assert "45" in report.headline
    assert len(report.recommended_action) > 10
