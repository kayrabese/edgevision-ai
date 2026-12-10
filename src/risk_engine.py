```python
from dataclasses import dataclass
import math
from typing import List, Tuple

Point = Tuple[float, float]


@dataclass
class Detection:
    label: str  # "person" veya "forklift"
    confidence: float
    bbox: Tuple[float, float, float, float]  # (x1, y1, x2, y2)

    @property
    def center(self) -> Point:
        x1, y1, x2, y2 = self.bbox
        return ((x1 + x2) / 2.0, (y1 + y2) / 2.0)


@dataclass
class RiskEvent:
    event_type: str  # "ZONE_INTRUSION" veya "NEAR_MISS"
    severity: str    # "MEDIUM" veya "CRITICAL"
    zone_name: str
    distance_px: float
    details: str


def point_in_polygon(point: Point, polygon: List[Point]) -> bool:
    """Ray-casting algoritması ile bir noktanın yasaklı poligon içinde olup olmadığını kontrol eder."""
    x, y = point
    inside = False
    n = len(polygon)
    p1x, p1y = polygon[0]

    for i in range(1, n + 1):
        p2x, p2y = polygon[i % n]
        if min(p1y, p2y) < y <= max(p1y, p2y) and x <= max(p1x, p2x):
            if p1y != p2y:
                xinters = (y - p1y) * (p2x - p1x) / (p2y - p1y) + p1x
            else:
                xinters = p1x
            if p1x == p2x or x <= xinters:
                inside = not inside
        p1x, p1y = p2x, p2y

    return inside


def euclidean_distance(p1: Point, p2: Point) -> float:
    return math.hypot(p1[0] - p2[0], p1[1] - p2[1])


class SpatialRiskEngine:
    """YOLO tespitlerini yasaklı bölge ve forklift-yaya yakınlık risklerine dönüştürür."""

    def __init__(
        self,
        restricted_zones: dict[str, List[Point]],
        near_miss_threshold_px: float = 120.0,
        critical_threshold_px: float = 60.0,
    ) -> None:
        self.restricted_zones = restricted_zones
        self.near_miss_threshold_px = near_miss_threshold_px
        self.critical_threshold_px = critical_threshold_px

    def evaluate(self, detections: List[Detection]) -> List[RiskEvent]:
        events: List[RiskEvent] = []
        persons = [d for d in detections if d.label == "person"]
        forklifts = [d for d in detections if d.label == "forklift"]

        # 1. Yasaklı Bölge İhlali Kontrolü
        for person in persons:
            for zone_name, polygon in self.restricted_zones.items():
                if point_in_polygon(person.center, polygon):
                    events.append(
                        RiskEvent(
                            event_type="ZONE_INTRUSION",
                            severity="CRITICAL",
                            zone_name=zone_name,
                            distance_px=0.0,
                            details=f"Yaya yasakli bolgeye girdi ({zone_name}), guven={person.confidence:.2f}",
                        )
                    )

        # 2. Forklift - Yaya Yakın Temas (Near-Miss) Analizi
        for person in persons:
            for forklift in forklifts:
                dist = euclidean_distance(person.center, forklift.center)
                if dist <= self.near_miss_threshold_px:
                    severity = "CRITICAL" if dist <= self.critical_threshold_px else "MEDIUM"
                    events.append(
                        RiskEvent(
                            event_type="NEAR_MISS",
                            severity=severity,
                            zone_name="MAIN_AISLE",
                            distance_px=round(dist, 2),
                            details=f"Forklift-Yaya yakin temas riski: {dist:.1f}px",
                        )
                    )

        return events
