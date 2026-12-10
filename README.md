# 🏭 EdgeVision AI — Industrial Near-Miss & Zone Safety Platform

**EdgeVision AI**, endüstriyel depolar ve lojistik sahalar için geliştirilmiş, uçtan uca çalışan bir **Görüntü İşleme + Veri Analitiği + Edge AI** platformudur.

Sadece nesne tespiti (YOLO) yapmak yerine; sahadaki **yasaklı bölge ihlallerini** ve **forklift–yaya yakın temas (near-miss)** risklerini gerçek zamanlı hesaplar, olayları **SQL** veritabanında analiz eder ve **NVIDIA Jetson Orin/Nano** üzerinde çalışacak şekilde Dockerize edilmiştir.

## 🏗️ Sistem Mimarisi

```mermaid
flowchart LR
    A[RTSP Kamera / Video] --> B[YOLO + OpenCV Inference]
    B --> C[Spatial Risk Engine<br/>Polygon & Proximity]
    C --> D[(SQLite / SQL Analytics)]
    C -->|Critical Event| E[VLM / LLM Incident Reporter]
    D --> F[FastAPI & Flutter Mobile App]
```

## ✨ Temel Özellikler
- **Görüntü İşleme & Risk Motoru (`src/risk_engine.py`):** Ray-casting algoritması ile poligon bazlı yasaklı bölge ihlali tespiti ve yaya–forklift arası Öklid mesafesine göre dinamik risk skorlaması (`LOW`, `MEDIUM`, `CRITICAL`).
- **SQL Veri Analitiği (`src/database.py`):** Tespit edilen olayların ilişkisel veritabanına kaydı, saatlik/bölgesel risk yoğunluğu ve ortalama çıkarım gecikmesi (ms/FPS) sorguları.
- **Donanım Bağımsız Çalışma (`src/pipeline.py`):** GPU/kamera olmayan ortamlarda tüm uçtan uca hattı test edebilmek için yerleşik `--simulate` modu + gerçek zamanlı Ultralytics YOLO desteği.
- **DevOps & CI/CD:** Ubuntu 22.04 tabanlı `Dockerfile` ve her commit'te otomatik birim testi koşturan GitHub Actions CI.
- **Ürün, Edge AI & İş Geliştirme (`docs/PRD_AND_EDGE_ARCH.md`):** PRD, Sprint planı, B2B fiyatlandırma/ROI analizi ve NVIDIA Jetson Orin Nano (TensorRT FP16/INT8) dağıtım rehberi.

## 🚀 Hızlı Başlangıç

```bash
# 1. Bağımlılıkları kur (temel çalışma)
pip install -r requirements.txt

# 2. Simülasyon modunda tüm hattı (Risk Motoru + SQL Analizi) çalıştır
python src/pipeline.py --simulate

# 3. Testleri çalıştır
pytest -v
```

### Docker ile Çalıştırma
```bash
docker build -t edgevision-ai .
docker run --rm edgevision-ai
```

### Faz 2 Komutları (Auto-Labeling, YOLO Training & VLM Reporter)
```bash
# Otomatik YOLO veri etiketleme + Active Learning kuyrugu
python src/auto_labeler.py

# YOLO egitim ve Jetson TensorRT/ONNX export konfigurasyon dogrulama (dry-run)
python src/train_yolo.py --export engine --dry-run

# VLM / LLM olay raporlayici (API anahtari yoksa offline NLP modunda calisir)
python src/vlm_reporter.py

### Faz 3 Komutları (FastAPI REST API & Flutter Mobil)
```bash
# FastAPI sunucusunu yerel ortamda baslat (Swagger arayuzu: [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs))
uvicorn src.api:app --reload

# Flutter mobil uygulamasini calistir (Flutter SDK kurulu ortamda)
cd mobile
flutter pub get
flutter run
```

## 🗺️ Yol Haritası (Roadmap)
- [x] **Faz 1:** Spatial Risk Motoru, SQL Analitik Katmanı, Docker, GitHub Actions CI, PRD & Jetson Mimari Dokümanı
- [x] **Faz 2:** VLM/LLM doğal dil olay raporlama + Otomatik YOLO veri etiketleme (`auto_labeler.py`) + Fine-tuning & TensorRT export (`train_yolo.py`)
- [x] **Faz 3:** FastAPI REST API (`src/api.py`) + Flutter/Dart mobil izleme ekranı (`mobile/lib/main.dart`) + Uçtan uca API testleri
