from pathlib import Path
import torch
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[2]
VER2 = Path(__file__).resolve().parents[1]

DATASET = VER2 / "dataset_combined"
DATA_YAML = DATASET / "data.yaml"

WEIGHTS = ROOT / "ver1" / "centralized" / "yolo11n.pt"
RESULTS = VER2 / "results"

SEED = 42

if not DATA_YAML.is_file():
    raise FileNotFoundError(f"Не найден YAML: {DATA_YAML}")

if not WEIGHTS.is_file():
    raise FileNotFoundError(f"Не найдены веса: {WEIGHTS}")

device = 0 if torch.cuda.is_available() else "cpu"
amp = torch.cuda.is_available()

print("Датасет:", DATASET)
print("Начальные веса:", WEIGHTS)
print("Устройство:", device)

model = YOLO(str(WEIGHTS))

results = model.train(
    data=str(DATA_YAML),

    epochs=30,
    imgsz=320,
    batch=4,
    patience=7,

    device=device,
    workers=0,
    amp=amp,

    seed=SEED,
    deterministic=True,

    project=str(RESULTS),
    name="centralized",
    exist_ok=False,

    save=True,
    plots=True,
    verbose=True,
)

print("\nЦентрализованное обучение завершено.")
print("Результаты:", RESULTS / "centralized")
