import sqlite3
from datetime import datetime, timezone
from typing import Any, Dict, List
from risk_engine import RiskEvent


class SafetyAnalyticsDB:
    def __init__(self, db_path: str = "edgevision.db") -> None:
        self.conn = sqlite3.connect(db_path)
        self.conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        self.conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS risk_events (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL,
                event_type TEXT NOT NULL,
                severity TEXT NOT NULL,
                zone_name TEXT NOT NULL,
                distance_px REAL NOT NULL,
                inference_ms REAL NOT NULL,
                details TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_events_severity ON risk_events(severity);
            CREATE INDEX IF NOT EXISTS idx_events_zone ON risk_events(zone_name);
            """
        )
        self.conn.commit()

    def log_event(self, event: RiskEvent, inference_ms: float) -> None:
        ts = datetime.now(timezone.utc).isoformat()
        self.conn.execute(
            """
            INSERT INTO risk_events
                (timestamp, event_type, severity, zone_name, distance_px, inference_ms, details)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                ts,
                event.event_type,
                event.severity,
                event.zone_name,
                event.distance_px,
                round(inference_ms, 2),
                event.details,
            ),
        )
        self.conn.commit()

    def get_summary_report(self) -> Dict[str, Any]:
        """SQL agregasyonları ile yönetici özeti üretir."""
        cur = self.conn.cursor()

        totals = cur.execute(
            """
            SELECT
                COUNT(*) AS total_events,
                SUM(CASE WHEN severity = 'CRITICAL' THEN 1 ELSE 0 END) AS critical_events,
                ROUND(AVG(inference_ms), 2) AS avg_inference_ms
            FROM risk_events
            """
        ).fetchone()

        by_zone: List[Dict[str, Any]] = [
            dict(row)
            for row in cur.execute(
                """
                SELECT zone_name, event_type, COUNT(*) AS count
                FROM risk_events
                GROUP BY zone_name, event_type
                ORDER BY count DESC
                """
            ).fetchall()
        ]

        return {
            "total_events": totals["total_events"] or 0,
            "critical_events": totals["critical_events"] or 0,
            "avg_inference_ms": totals["avg_inference_ms"] or 0.0,
            "hotspots": by_zone,
        }

    def close(self) -> None:
        self.conn.close()
