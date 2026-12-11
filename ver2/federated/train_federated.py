
from pathlib import Path
import torch
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[2]
VER2 = ROOT / "ver2"

DATA = VER2 / "local" / "data"
WEIGHTS = ROOT / "ver1" / "centralized" / "yolo11n.pt"

RESULTS = VER2 / "results" / "federated"
RUN_DIR = RESULTS / "fedavg_5_rounds"

CLIENTS = ("client_1", "client_2")

SEED = 42
ROUNDS = 5
LOCAL_EPOCHS = 6
IMAGE_SIZE = 320
BATCH_SIZE = 4
PATIENCE = 7


def get_client_size(client):
    """Количество обучающих изображений клиента."""
    images_dir = DATA / client / "images" / "train"
    return len([
        path for path in images_dir.iterdir()
        if path.is_file()
    ])


def load_model_state(weights_path):
    """Загружает веса модели на CPU."""
    model = YOLO(str(weights_path))

    return {
        key: value.detach().cpu().clone()
        for key, value in model.model.state_dict().items()
    }


def fedavg(states, client_sizes):
    """Взвешенное усреднение параметров моделей."""
    total_size = sum(client_sizes)
    aggregated = {}

    for key in states[0]:
        tensors = [state[key] for state in states]

        if (
            torch.is_floating_point(tensors[0])
            or torch.is_complex(tensors[0])
        ):
            aggregated[key] = sum(
                tensor * (size / total_size)
                for tensor, size in zip(tensors, client_sizes)
            )
        else:
            aggregated[key] = torch.stack(tensors).max(dim=0).values

    return aggregated


def save_global_checkpoint(source_path, state, output_path):
    """Сохраняет глобальную модель в формате Ultralytics."""
    checkpoint = torch.load(
        source_path,
        map_location="cpu",
        weights_only=False
    )

    checkpoint["model"].float()
    checkpoint["model"].load_state_dict(state, strict=True)

    if isinstance(checkpoint.get("ema"), torch.nn.Module):
        checkpoint["ema"].float()
        checkpoint["ema"].load_state_dict(state, strict=True)

    checkpoint["optimizer"] = None

    torch.save(checkpoint, output_path)


def main():
    if not WEIGHTS.is_file():
        raise FileNotFoundError(f"Не найдены веса: {WEIGHTS}")

    client_sizes = []

    for client in CLIENTS:
        yaml_path = DATA / client / "data.yaml"

        if not yaml_path.is_file():
            raise FileNotFoundError(f"Не найден YAML: {yaml_path}")

        size = get_client_size(client)

        if size == 0:
            raise ValueError(f"У {client} нет обучающих изображений")

        client_sizes.append(size)

    RUN_DIR.mkdir(parents=True, exist_ok=False)

    device = 0 if torch.cuda.is_available() else "cpu"
    amp = torch.cuda.is_available()

    global_weights = WEIGHTS

    print("Устройство:", device)
    print("Начальные веса:", WEIGHTS)
    print("Размеры клиентов:", dict(zip(CLIENTS, client_sizes)))

    for round_number in range(1, ROUNDS + 1):
        print(f"\n{'=' * 60}")
        print(f"ФЕДЕРАТИВНЫЙ РАУНД {round_number}/{ROUNDS}")
        print(f"{'=' * 60}")

        client_states = []

        for client in CLIENTS:
            print(f"\nОбучение {client}")

            data_yaml = DATA / client / "data.yaml"
            run_name = f"round_{round_number:02d}_{client}"

            model = YOLO(str(global_weights))

            model.train(
                data=str(data_yaml),
                epochs=LOCAL_EPOCHS,
                imgsz=IMAGE_SIZE,
                batch=BATCH_SIZE,
                patience=PATIENCE,

                device=device,
                workers=0,
                amp=amp,

                seed=SEED,
                deterministic=True,

                project=str(RUN_DIR),
                name=run_name,
                exist_ok=False,

                save=True,
                plots=True,
                verbose=True,
            )

            best_weights = (
                RUN_DIR / run_name / "weights" / "best.pt"
            )

            if not best_weights.is_file():
                raise FileNotFoundError(
                    f"Не найдены лучшие веса клиента: {best_weights}"
                )

            client_states.append(load_model_state(best_weights))

            print(f"{client}: обучение завершено")

        print("\nАгрегация FedAvg...")

        global_state = fedavg(client_states, client_sizes)

        global_weights = RUN_DIR / f"global_round_{round_number:02d}.pt"

        save_global_checkpoint(
            RUN_DIR / f"round_{round_number:02d}_client_1"
            / "weights" / "best.pt",
            global_state,
            global_weights,
        )

        print("Глобальная модель сохранена:", global_weights)

    print("\nФедеративное обучение завершено.")
    print("Итоговая модель:", global_weights)


if __name__ == "__main__":
    main()
