import argparse
from dataclasses import asdict, dataclass
import json
from pathlib import Path
from typing import Optional


@dataclass
class TrainConfig:
    model_weights: str = "yolov8n.pt"
    data_yaml: str = "dataset/data.yaml"
    epochs: int = 50
    imgsz: int = 640
    batch: int = 16
    device: str = "0"  # NVIDIA CUDA GPU ("0") veya "cpu"
    export_format: str = "onnx"  # Jetson Orin/Nano icin "engine" (TensorRT) veya "onnx"
    half_precision: bool = True  # FP16 optimizasyonu


def validate_config(cfg: TrainConfig) -> None:
    """Egitim baslamadan once temel parametre dogrulamalarini yapar."""
    if cfg.epochs <= 0:
        raise ValueError("epochs pozitif bir tam sayi olmalidir.")
    if cfg.imgsz % 32 != 0 or cfg.imgsz <= 0:
        raise ValueError("imgsz 32'nin pozitif bir kati olmalidir (or. 640).")
    if cfg.batch <= 0:
        raise ValueError("batch boyutu pozitif olmalidir.")
    if cfg.export_format not in {"onnx", "engine", "torchscript"}:
        raise ValueError("Desteklenen export formatlari: onnx, engine, torchscript.")


def run_training_pipeline(cfg: TrainConfig, dry_run: bool = False) -> Optional[str]:
    """YOLO fine-tuning ve Edge (ONNX/TensorRT) export surecini yonetir."""
    validate_config(cfg)

    if dry_run:
        print("=== DRY-RUN MODU (GPU gerektirmeden konfigurasyon dogrulandi) ===")
        print(json.dumps(asdict(cfg), indent=2, ensure_ascii=False))
        return None

    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise RuntimeError(
            "ultralytics kurulu degil. Kurmak icin: pip install -r requirements-vision.txt"
        ) from exc

    if not Path(cfg.data_yaml).exists():
        raise FileNotFoundError(f"Veri seti tanim dosyasi bulunamadi: {cfg.data_yaml}")

    print(f"[1/2] Model egitimi baslatiliyor: {cfg.model_weights} (device={cfg.device})")
    model = YOLO(cfg.model_weights)
    model.train(
        data=cfg.data_yaml,
        epochs=cfg.epochs,
        imgsz=cfg.imgsz,
        batch=cfg.batch,
        device=cfg.device,
        project="runs/edgevision",
        name="warehouse_safety",
    )

    print(
        f"[2/2] Edge AI optimizasyonu (export={cfg.export_format}, FP16={cfg.half_precision})..."
    )
    exported_path = model.export(
        format=cfg.export_format,
        imgsz=cfg.imgsz,
        half=cfg.half_precision,
        device=cfg.device,
    )
    print(f"Export tamamlandi: {exported_path}")
    return str(exported_path)


def main() -> None:
    parser = argparse.ArgumentParser(description="EdgeVision AI YOLO Training & Export")
    parser.add_argument("--model", default="yolov8n.pt", help="Baslangic agirlik dosyasi")
    parser.add_argument("--data", default="dataset/data.yaml", help="YOLO dataset.yaml yolu")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--device", default="0", help="CUDA GPU ID (0) veya cpu")
    parser.add_argument("--export", default="onnx", choices=["onnx", "engine", "torchscript"])
    parser.add_argument("--dry-run", action="store_true", help="Egitim yapmadan config dogrula")
    args = parser.parse_args()

    cfg = TrainConfig(
        model_weights=args.model,
        data_yaml=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        export_format=args.export,
    )
    run_training_pipeline(cfg, dry_run=args.dry_run)


if __name__ == "__main__":
    main()
