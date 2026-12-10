# 📘 EdgeVision AI — Ürün Gereksinim Dokümanı (PRD), İş Modeli & Edge AI Mimarisi

## 1. İş Problemi ve Değer Önerisi (Business Development)
Endüstriyel depolarda forklift–yaya çarpışmaları ve yasaklı bölge ihlalleri hem ciddi iş kazalarına hem de yüksek sigorta ve hat duruş maliyetlerine yol açmaktadır. Geleneksel CCTV kamera sistemleri yalnızca kayıt alır (reaktif); **EdgeVision AI** ise mevcut IP/RTSP kameraları proaktif bir güvenlik ve veri analitiği motoruna dönüştürür.

### Hedef B2B Fiyatlandırma & ROI Modeli
- **Gelir Modeli:** Kamera başına aylık SaaS lisans + tek seferlik Edge cihaz kurulum bedeli (ör. 8 kamera / 1 lojistik deposu).
- **Yatırım Getirisi (ROI):** Tek bir orta ölçekli iş kazasının duruş, tazminat ve prim artışı maliyetinin önlenmesi, sistemin yaklaşık 24 aylık lisans maliyetini tek seferde amorti eder.
- **Hedef Müşteri Segmenti:** Orta ve büyük ölçekli lojistik depoları, üretim tesisleri, liman sahaları ve e-ticaret dağıtım merkezleri.

---

## 2. NVIDIA Jetson Orin / Nano Edge Dağıtım Mimarisi (Teorik & Teknik Tasarım)
Kamera görüntülerinin sürekli buluta (Cloud) aktarılması yüksek bant genişliği maliyeti, gecikme (latency) ve KVKK/gizlilik riski doğurur. Bu nedenle çıkarım (inference) katmanı saha içi **Edge AI** donanımları için tasarlanmıştır:

| Katman | NVIDIA Jetson Nano (4GB — Giriş) | NVIDIA Jetson Orin Nano (8GB — Önerilen) |
| :--- | :--- | :--- |
| **İşletim Sistemi** | Ubuntu Linux (JetPack SDK) | Ubuntu Linux (JetPack 6.x) |
| **Hızlandırma** | NVIDIA CUDA + TensorRT (FP16) | NVIDIA CUDA + TensorRT (FP16 / INT8) |
| **Hedef Model** | YOLOv8n / YOLOv11n (640x640) | YOLOv8s / YOLOv11s (640x640) |
| **Eşzamanlı Kamera** | 1–2 RTSP Akışı (~15–20 FPS) | 4–6 RTSP Akışı (~30 FPS) |
| **Güç Tüketimi** | 5W – 10W | 7W – 15W |

### Optimizasyon Stratejisi
1. **Model Export Hattı:** PyTorch (`.pt`) → ONNX → **TensorRT Engine (`.engine`)** dönüşümü ile çıkarım gecikmesinde %40–60 arası azalma hedeflenir.
2. **Event-Driven VLM/LLM Mimarisi:** Ağır çalışan VLM/LLM modelleri her video karesinde değil, yalnızca `SpatialRiskEngine` tarafından `CRITICAL` olay tetiklendiğinde ilgili tek kare (snapshot) için çağrılır. Bu sayede hem Edge bellek/GPU yükü hem de API maliyeti minimumda tutulur.

---

## 3. Sprint ve Yol Haritası (Yönetim & Planlama)
- **Sprint 1 (MVP Çekirdek):** Poligon/Mesafe Risk Motoru, SQLite Analitik şeması, Ubuntu Docker konteyneri, GitHub Actions CI.
- **Sprint 2 (AI & Veri Hattı):** VLM/LLM doğal dil olay raporlayıcı, otomatik YOLO veri etiketleme (`auto_labeler.py`) ve özel veri setiyle fine-tuning (`train.py`).
- **Sprint 3 (İstemci & Entegrasyon):** FastAPI REST servisi, Flutter/Dart mobil uyarı ve özet ekranı.
