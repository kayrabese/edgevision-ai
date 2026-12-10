from dataclasses import dataclass
import json
from pathlib import Path
from typing import Dict, List, Tuple

CLASS_MAP: Dict[str, int] = {
    "person": 0,
    "forklift": 1,
    "pallet": 2,
}


@dataclass
class RawDetection:
    label: str
    confidence: float
    bbox: Tuple[float, float, float, float]  # (x1, y1, x2, y2) piksel cinsinden


def bbox_to_yolo(
    bbox: Tuple[float, float, float, float],
    img_width: int,
    img_height: int,
) -> Tuple[float, float, float, float]:
    """Piksel koordinatlarini (x1, y1, x2, y2) normalize YOLO formatina cevirir."""
    if img_width <= 0 or img_height <= 0:
        raise ValueError("Goruntu genisligi ve yuksekligi pozitif olmalidir.")

    x1, y1, x2, y2 = bbox
    x1 = max(0.0, min(float(img_width), x1))
    x2 = max(0.0, min(float(img_width), x2))
    y1 = max(0.0, min(float(img_height), y1))
    y2 = max(0.0, min(float(img_height), y2))

    box_w = max(0.0, x2 - x1)
    box_h = max(0.0, y2 - y1)
    x_center = (x1 + box_w / 2.0) / img_width
    y_center = (y1 + box_h / 2.0) / img_height

    return (
        round(x_center, 6),
        round(y_center, 6),
        round(box_w / img_width, 6),
        round(box_h / img_height, 6),
    )


class ActiveLearningAutoLabeler:
    """Yuksek guvenli tespitleri otomatik YOLO .txt yapar, kararsizlari insan onayina ayirir."""

    def __init__(
        self,
        output_dir: str = "dataset",
        auto_approve_threshold: float = 0.75,
        min_review_threshold: float = 0.35,
    ) -> None:
        self.output_dir = Path(output_dir)
        self.labels_dir = self.output_dir / "labels" / "auto_approved"
        self.review_dir = self.output_dir / "review_queue"
        self.auto_approve_threshold = auto_approve_threshold
        self.min_review_threshold = min_review_threshold

        self.labels_dir.mkdir(parents=True, exist_ok=True)
        self.review_dir.mkdir(parents=True, exist_ok=True)

    def process_frame(
        self,
        image_name: str,
        img_width: int,
        img_height: int,
        detections: List[RawDetection],
    ) -> Dict[str, int]:
        approved_lines: List[str] = []
        review_items: List[Dict] = []

        for det in detections:
            if det.label not in CLASS_MAP:
                continue

            class_id = CLASS_MAP[det.label]
            xc, yc, w, h = bbox_to_yolo(det.bbox, img_width, img_height)

            if det.confidence >= self.auto_approve_threshold:
                approved_lines.append(f"{class_id} {xc} {yc} {w} {h}")
            elif det.confidence >= self.min_review_threshold:
                review_items.append(
                    {
                        "image": image_name,
                        "label": det.label,
                        "confidence": round(det.confidence, 3),
                        "yolo_bbox": [xc, yc, w, h],
                        "reason": "LOW_CONFIDENCE_ACTIVE_LEARNING",
                    }
                )

        if approved_lines:
            stem = Path(image_name).stem
            label_file = self.labels_dir / f"{stem}.txt"
            label_file.write_text("\n".join(approved_lines) + "\n", encoding="utf-8")

        if review_items:
            queue_file = self.review_dir / "needs_human_review.json"
            existing = (
                json.loads(queue_file.read_text(encoding="utf-8"))
                if queue_file.exists()
                else []
            )
            existing.extend(review_items)
            queue_file.write_text(
                json.dumps(existing, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )

        return {
            "auto_approved": len(approved_lines),
            "sent_to_review": len(review_items),
        }


if __name__ == "__main__":
    labeler = ActiveLearningAutoLabeler(output_dir="demo_dataset")
    sample = [
        RawDetection("person", 0.91, (100, 120, 220, 420)),
        RawDetection("forklift", 0.54, (300, 180, 560, 440)),  # Insan onayina gider
    ]
    stats = labeler.process_frame("dock_cam_01.jpg", 640, 480, sample)
    print("Auto-labeling ozeti:", stats)
