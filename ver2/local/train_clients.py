
from pathlib import Path
import torch
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[2]
VER2 = ROOT / "ver2"

DATA = VER2 / "local" / "data"
WEIGHTS = ROOT / "ver1" / "centralized" / "yolo11n.pt"
RESULTS = VER2 / "results" / "local"

CLIENTS = ("client_1", "client_2")

SEED = 42
EPOCHS = 30
IMAGE_SIZE = 320
BATCH_SIZE = 4
PATIENCE = 7

if not WEIGHTS.is_file():
    raise FileNotFoundError(f"Не найдены веса: {WEIGHTS}")

device = 0 if torch.cuda.is_available() else "cpu"
amp = torch.cuda.is_available()

print(f"Устройство: {device}")
print(f"Начальные веса: {WEIGHTS}")

for client in CLIENTS:
    print(f"\n{'=' * 50}")
    print(f"Обучение {client}")
    print(f"{'=' * 50}")

    data_yaml = DATA / client / "data.yaml"

    if not data_yaml.is_file():
        raise FileNotFoundError(f"Не найден YAML: {data_yaml}")

    model = YOLO(str(WEIGHTS))

    model.train(
        data=str(data_yaml),
        epochs=EPOCHS,
        imgsz=IMAGE_SIZE,
        batch=BATCH_SIZE,
        patience=PATIENCE,

        device=device,
        workers=0,
        amp=amp,

        seed=SEED,
        deterministic=True,

        project=str(RESULTS),
        name=client,
        exist_ok=False,

        save=True,
        plots=True,
        verbose=True,
    )

    print(f"\nОбучение {client} завершено.")

print("\nОба клиента завершили независимое обучение.")
