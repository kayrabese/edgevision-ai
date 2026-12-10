import base64
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import json
import os
from pathlib import Path
from typing import Any, Dict, Optional
import urllib.error
import urllib.request

from risk_engine import RiskEvent


@dataclass
class IncidentReport:
    timestamp: str
    event_type: str
    severity: str
    zone_name: str
    headline: str
    executive_summary: str
    recommended_action: str
    mode: str  # "vlm_api" veya "offline_nlp_fallback"

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class VLMIncidentReporter:
    """Kritik risk olaylarini VLM/LLM veya offline NLP katmaniyla yonetici raporuna donusturur."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        api_url: Optional[str] = None,
        model: Optional[str] = None,
        timeout_sec: int = 15,
    ) -> None:
        self.api_key = api_key if api_key is not None else os.getenv("VLM_API_KEY", "")
        self.api_url = api_url or os.getenv(
            "VLM_API_URL", "https://openrouter.ai/api/v1/chat/completions"
        )
        self.model = model or os.getenv("VLM_MODEL", "openai/gpt-4o-mini")
        self.timeout_sec = timeout_sec

    def _build_prompt(self, event: RiskEvent) -> str:
        return (
            "Sen endustriyel is guvenligi (ISG) odakli bir Edge AI asistansin. "
            "Asagidaki tespit olayini incele ve vardiya amiri icin kisa bir JSON raporu uret.\n"
            f"- Olay Turu: {event.event_type}\n"
            f"- Risk Seviyesi: {event.severity}\n"
            f"- Bolge: {event.zone_name}\n"
            f"- Mesafe (px): {event.distance_px}\n"
            f"- Teknik Detay: {event.details}\n\n"
            "Sadece su anahtarlarla gecerli bir JSON dondur: "
            "headline, executive_summary, recommended_action."
        )

    def _encode_image(self, image_path: Optional[str]) -> Optional[str]:
        if not image_path:
            return None
        path = Path(image_path)
        if not path.exists():
            return None
        return base64.b64encode(path.read_bytes()).decode("utf-8")

    def _offline_fallback(self, event: RiskEvent, ts: str) -> IncidentReport:
        """API anahtari yoksa veya ag kesildiyse deterministik NLP raporu uretir."""
        if event.event_type == "ZONE_INTRUSION":
            headline = f"[{event.severity}] {event.zone_name} Yasakli Bolge Ihlali"
            summary = (
                f"{event.zone_name} bolgesinde yetkisiz yaya girisi tespit edildi. "
                f"Sistem kaydi: {event.details}."
            )
            action = (
                "Bolgedeki sesli/isikli ikazi tetikle, vardiya amirini uyar ve "
                "personelin guvenli koridora gecmesini sagla."
            )
        else:
            headline = f"[{event.severity}] Forklift-Yaya Yakin Temas ({event.distance_px:.0f}px)"
            summary = (
                f"{event.zone_name} hattinda forklift ile yaya arasinda kritik mesafe "
                f"ihlali ({event.distance_px:.1f}px) olustu."
            )
            action = (
                "Forklift hiz limitini kontrol et, koridor aynalarini ve yaya gecidi "
                "isaretlemelerini gozden gecir."
            )

        return IncidentReport(
            timestamp=ts,
            event_type=event.event_type,
            severity=event.severity,
            zone_name=event.zone_name,
            headline=headline,
            executive_summary=summary,
            recommended_action=action,
            mode="offline_nlp_fallback",
        )

    def generate_report(
        self,
        event: RiskEvent,
        snapshot_path: Optional[str] = None,
    ) -> IncidentReport:
        """Olay icin rapor uretir; API erisilemezse otomatik offline moda gecer."""
        ts = datetime.now(timezone.utc).isoformat()
        if not self.api_key:
            return self._offline_fallback(event, ts)

        prompt_text = self._build_prompt(event)
        user_content: Any = [{"type": "text", "text": prompt_text}]

        encoded_img = self._encode_image(snapshot_path)
        if encoded_img:
            user_content.append(
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:image/jpeg;base64,{encoded_img}"},
                }
            )

        payload = {
            "model": self.model,
            "messages": [{"role": "user", "content": user_content}],
            "temperature": 0.2,
            "response_format": {"type": "json_object"},
        }

        req = urllib.request.Request(
            self.api_url,
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
            method="POST",
        )

        try:
            with urllib.request.urlopen(req, timeout=self.timeout_sec) as resp:
                body = json.loads(resp.read().decode("utf-8"))
            raw_text = body["choices"][0]["message"]["content"]
            parsed = json.loads(raw_text)
            return IncidentReport(
                timestamp=ts,
                event_type=event.event_type,
                severity=event.severity,
                zone_name=event.zone_name,
                headline=parsed["headline"],
                executive_summary=parsed["executive_summary"],
                recommended_action=parsed["recommended_action"],
                mode="vlm_api",
            )
        except (urllib.error.URLError, KeyError, json.JSONDecodeError, TimeoutError):
            return self._offline_fallback(event, ts)


if __name__ == "__main__":
    sample_event = RiskEvent(
        event_type="NEAR_MISS",
        severity="CRITICAL",
        zone_name="MAIN_AISLE",
        distance_px=42.5,
        details="Forklift-Yaya yakin temas riski: 42.5px",
    )
    reporter = VLMIncidentReporter()
    report = reporter.generate_report(sample_event)
    print(json.dumps(report.to_dict(), indent=2, ensure_ascii=False))
