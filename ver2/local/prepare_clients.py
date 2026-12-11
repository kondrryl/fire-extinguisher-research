
from pathlib import Path
import random
import os
import shutil

ROOT = Path(__file__).resolve().parents[2]
DATASET = ROOT / "ver2" / "dataset_combined"
OUTPUT = ROOT / "ver2" / "local" / "data"

SEED = 42
CLIENTS = ("client_1", "client_2")
SPLITS = ("train", "val")


def get_group(image, label):
    """Определяет источник изображения и наличие объекта."""
    if image.name.startswith("fire__"):
        source = "fire"
    elif image.name.startswith("toolbox__"):
        source = "toolbox"
    else:
        raise ValueError(f"Неизвестный источник изображения: {image.name}")

    positive = bool(label.read_text(encoding="utf-8").strip())
    return source, positive


def link_or_copy(source, destination):
    destination.parent.mkdir(parents=True, exist_ok=True)

    try:
        os.link(source, destination)
    except OSError:
        shutil.copy2(source, destination)


def main():
    if not DATASET.is_dir():
        raise FileNotFoundError(f"Не найден датасет: {DATASET}")

    if OUTPUT.exists():
        raise FileExistsError(
            f"Папка уже существует: {OUTPUT}\n"
            "Скрипт остановлен, чтобы не перезаписать данные."
        )

    rng = random.Random(SEED)

    for split in SPLITS:
        groups = {
            ("fire", True): [],
            ("fire", False): [],
            ("toolbox", True): [],
            ("toolbox", False): [],
        }

        images_dir = DATASET / "images" / split
        labels_dir = DATASET / "labels" / split

        for image in sorted(images_dir.iterdir()):
            if not image.is_file():
                continue

            label = labels_dir / f"{image.stem}.txt"

            if not label.is_file():
                raise FileNotFoundError(f"Нет разметки: {label}")

            group = get_group(image, label)
            groups[group].append((image, label))

        for group, records in groups.items():
            rng.shuffle(records)

            # Распределяем каждую из четырёх групп между клиентами.
            for index, record in enumerate(records):
                client = CLIENTS[index % 2]
                image, label = record

                destination_images = (
                    OUTPUT / client / "images" / split / image.name
                )
                destination_labels = (
                    OUTPUT / client / "labels" / split / label.name
                )

                link_or_copy(image, destination_images)
                link_or_copy(label, destination_labels)

        print(f"\n{split}:")
        for client in CLIENTS:
            count = len(list(
                (OUTPUT / client / "images" / split).iterdir()
            ))
            print(f"  {client}: {count} изображений")

    # Создаём отдельный YAML для каждого клиента.
    for client in CLIENTS:
        client_path = OUTPUT / client

        yaml_content = f"""
path: {client_path.as_posix()}
train: images/train
val: images/val

nc: 2
names:
  0: fire_extinguisher
  1: toolbox
""".strip() + "\n"

        (client_path / "data.yaml").write_text(
            yaml_content,
            encoding="utf-8"
        )

    print("\nПодготовка клиентов завершена.")
    print("Тестовая выборка не распределялась и не изменялась.")


if __name__ == "__main__":
    main()
