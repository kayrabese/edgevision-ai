import argparse
import json
import time
from database import SafetyAnalyticsDB
from risk_engine import Detection, SpatialRiskEngine

DEFAULT_ZONES = {
    "LOADING_DOCK_A": [(0, 0), (300, 0), (300, 300), (0, 300)],
}


def run_simulation(db_path: str) -> dict:
    engine = SpatialRiskEngine(restricted_zones=DEFAULT_ZONES)
    db = SafetyAnalyticsDB(db_path=db_path)

    # Örnek 3 karelik depo senaryosu
    simulated_frames = [
        [
            Detection("person", 0.92, (100, 100, 160, 220)),     # Yasaklı bölge içi
            Detection("forklift", 0.95, (140, 120, 260, 240)),   # Kritik mesafe
        ],
        [
            Detection("person", 0.88, (400, 400, 460, 520)),     # Güvenli bölge
            Detection("forklift", 0.91, (480, 410, 580, 530)),   # Orta risk (near-miss)
        ],
        [
            Detection("person", 0.94, (50, 50, 110, 170)),       # Yasaklı bölge içi
        ],
    ]

    for idx, detections in enumerate(simulated_frames, start=1):
        t0 = time.perf_counter()
        events = engine.evaluate(detections)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0 + 18.5  # Simüle edilmiş YOLO çıkarım süresi

        for ev in events:
            db.log_event(ev, inference_ms=elapsed_ms)
            print(f"[Frame {idx}] [{ev.severity}] {ev.event_type} -> {ev.details}")

    report = db.get_summary_report()
    db.close()
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="EdgeVision AI Safety Pipeline")
    parser.add_argument("--simulate", action="store_true", help="Kamera olmadan simülasyon çalıştır")
    parser.add_argument("--db", default="edgevision.db", help="SQLite veritabanı yolu")
    args = parser.parse_args()

    if args.simulate:
        report = run_simulation(args.db)
        print("\n=== SQL ANALITIK OZET RAPORU ===")
        print(json.dumps(report, indent=2, ensure_ascii=False))
    else:
        print("Canli video akisi icin: --simulate ile test edin veya Faz 2'de eklenen YOLO RTSP modunu kullanin.")


if __name__ == "__main__":
    main()
