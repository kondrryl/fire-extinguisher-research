
from pathlib import Path
import torch
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
VER2 = ROOT / "ver2"

DATA_YAML = VER2 / "dataset_combined" / "data.yaml"
RESULTS = VER2 / "results" / "final_test"

MODELS = {
    "centralized": (
        VER2 / "results" / "centralized" / "weights" / "best.pt"
    ),
    "local_client_1": (
        VER2 / "results" / "local" / "client_1" / "weights" / "best.pt"
    ),
    "local_client_2": (
        VER2 / "results" / "local" / "client_2" / "weights" / "best.pt"
    ),
    "federated": (
        VER2 / "results" / "federated" / "fedavg_5_rounds"
        / "global_round_05.pt"
    ),
}

IMAGE_SIZE = 320
BATCH_SIZE = 4


def main():
    if not DATA_YAML.is_file():
        raise FileNotFoundError(f"Не найден YAML: {DATA_YAML}")

    for name, weights in MODELS.items():
        if not weights.is_file():
            raise FileNotFoundError(
                f"Не найдены веса модели {name}: {weights}"
            )

    if RESULTS.exists():
        raise FileExistsError(
            f"Папка уже существует: {RESULTS}\n"
            "Чтобы не перезаписать результаты, скрипт остановлен."
        )

    device = 0 if torch.cuda.is_available() else "cpu"

    print("Устройство:", device)
    print("Тестовая выборка:", DATA_YAML)

    for name, weights in MODELS.items():
        print(f"\n{'=' * 60}")
        print(f"ТЕСТИРОВАНИЕ: {name}")
        print(f"{'=' * 60}")

        model = YOLO(str(weights))

        model.val(
            data=str(DATA_YAML),
            split="test",
            imgsz=IMAGE_SIZE,
            batch=BATCH_SIZE,
            device=device,
            workers=0,
            plots=True,
            project=str(RESULTS),
            name=name,
            exist_ok=False,
            verbose=True,
        )

        print(f"\nМодель {name} протестирована.")

    print("\nТестирование всех моделей завершено.")
    print("Результаты сохранены в:", RESULTS)


if __name__ == "__main__":
    main()
