
from pathlib import Path
import random
import shutil
import math

ROOT = Path(__file__).resolve().parent.parent

# Исходные датасеты
FIRE_DATASET = ROOT / "ver1" / "dataset" / "dataset_final"
TOOLBOX_DATASET = ROOT / "ver2" / "dataset.v2"

# Новый объединённый датасет
OUTPUT = ROOT / "ver2" / "dataset_combined"

SEED = 42
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def collect_records(dataset, source, class_id, flat=False):
    """Собирает изображения и проверяет YOLO-разметку."""

    records = []

    if flat:
        folders = [(dataset / "images", dataset / "labels")]
    else:
        folders = [
            (dataset / "images" / split, dataset / "labels" / split)
            for split in ("train", "val", "test")
        ]

    for images_dir, labels_dir in folders:

        if not images_dir.is_dir() or not labels_dir.is_dir():
            raise FileNotFoundError(
                f"Не найдена папка: {images_dir} или {labels_dir}"
            )

        for image in sorted(images_dir.iterdir()):

            if not image.is_file():
                continue

            if image.suffix.lower() not in IMAGE_EXTENSIONS:
                continue

            label = labels_dir / f"{image.stem}.txt"

            if not label.is_file():
                raise FileNotFoundError(
                    f"Не найдена разметка: {label}"
                )

            content = label.read_text(encoding="utf-8").strip()
            positive = bool(content)

            for line in content.splitlines():

                parts = line.split()

                if len(parts) != 5:
                    raise ValueError(
                        f"Некорректная строка разметки: {label}"
                    )

                if int(parts[0]) != 0:
                    raise ValueError(
                        f"Неожиданный class_id в {label}"
                    )

                coords = [float(value) for value in parts[1:]]

                if not all(math.isfinite(value) for value in coords):
                    raise ValueError(
                        f"Некорректные координаты: {label}"
                    )

                x, y, w, h = coords

                if not (
                    0 <= x <= 1
                    and 0 <= y <= 1
                    and 0 < w <= 1
                    and 0 < h <= 1
                ):
                    raise ValueError(
                        f"Координаты вне диапазона: {label}"
                    )

            records.append({
                "image": image,
                "label": label,
                "source": source,
                "class_id": class_id,
                "positive": positive,
            })

    return records


def split_group(records, rng):
    """Разделяет одну группу в пропорции 80/10/10."""

    shuffled = records.copy()
    rng.shuffle(shuffled)

    n = len(shuffled)

    train_end = int(n * 0.8)
    val_end = train_end + int(n * 0.1)

    return {
        "train": shuffled[:train_end],
        "val": shuffled[train_end:val_end],
        "test": shuffled[val_end:],
    }


def main():

    if OUTPUT.exists():
        raise FileExistsError(
            f"Датасет уже существует: {OUTPUT}. "
            "Перезапись запрещена."
        )

    print("Чтение исходных датасетов...")

    fire = collect_records(
        FIRE_DATASET,
        source="fire",
        class_id=0
    )

    toolbox = collect_records(
        TOOLBOX_DATASET,
        source="toolbox",
        class_id=1,
        flat=True
    )

    all_records = fire + toolbox

    if not fire or not toolbox:
        raise RuntimeError("Один из исходных датасетов пуст.")

    # Четыре группы для стратифицированного разделения
    groups = {
        ("fire", True): [],
        ("fire", False): [],
        ("toolbox", True): [],
        ("toolbox", False): [],
    }

    for record in all_records:
        key = (record["source"], record["positive"])
        groups[key].append(record)

    print("\nСостав исходных данных:")

    for key, records in groups.items():
        print(f"{key}: {len(records)} изображений")

        if len(records) < 5:
            raise RuntimeError(
                f"Недостаточно изображений в группе {key}"
            )

    # Формирование общей выборки
    rng = random.Random(SEED)

    splits = {
        "train": [],
        "val": [],
        "test": [],
    }

    for records in groups.values():

        group_splits = split_group(records, rng)

        for split_name, items in group_splits.items():
            splits[split_name].extend(items)

    # Перемешивание внутри каждой выборки
    for records in splits.values():
        rng.shuffle(records)

    print("\nКопирование изображений и разметки...")

    for split_name, records in splits.items():

        for record in records:

            source = record["source"]

            # Префикс исключает совпадения имён файлов
            stem = f"{source}__{record['image'].stem}"

            image_name = stem + record["image"].suffix.lower()
            label_name = stem + ".txt"

            image_dst = (
                OUTPUT / "images" / split_name / image_name
            )

            label_dst = (
                OUTPUT / "labels" / split_name / label_name
            )

            image_dst.parent.mkdir(
                parents=True,
                exist_ok=True
            )

            label_dst.parent.mkdir(
                parents=True,
                exist_ok=True
            )

            shutil.copy2(
                record["image"],
                image_dst
            )

            # Переназначение class_id:
            # огнетушитель = 0, ящик = 1
            lines = record["label"].read_text(
                encoding="utf-8"
            ).splitlines()

            converted = []

            for line in lines:

                if not line.strip():
                    continue

                parts = line.split()
                parts[0] = str(record["class_id"])

                converted.append(" ".join(parts))

            # Пустые аннотации сохраняются пустыми
            label_dst.write_text(
                "\n".join(converted) + (
                    "\n" if converted else ""
                ),
                encoding="utf-8"
            )

    # YAML для Ultralytics YOLO
    yaml_content = f"""path: {OUTPUT.as_posix()}
train: images/train
val: images/val
test: images/test

nc: 2
names:
  0: fire_extinguisher
  1: toolbox
"""

    (OUTPUT / "data.yaml").write_text(
        yaml_content,
        encoding="utf-8"
    )

    print("\nПодготовка завершена!")

    for split_name, records in splits.items():

        positive_fire = sum(
            r["source"] == "fire" and r["positive"]
            for r in records
        )

        positive_toolbox = sum(
            r["source"] == "toolbox" and r["positive"]
            for r in records
        )

        print(f"\n{split_name}:")
        print(f"Всего изображений: {len(records)}")
        print(f"Огнетушители с объектами: {positive_fire}")
        print(f"Ящики с объектами: {positive_toolbox}")

    print(f"\nДатасет сохранён: {OUTPUT}")


if __name__ == "__main__":
    main()