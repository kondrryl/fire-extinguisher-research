from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


# Папка для сохранения графиков
BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "results" / "charts"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Названия моделей
models = [
    "Centralized",
    "Local client 1",
    "Local client 2",
    "Federated"
]

# Итоговые тестовые метрики mAP50-95
overall_map = [0.929, 0.922, 0.921, 0.926]

# Метрики по отдельным классам
fire_extinguisher_map = [0.881, 0.876, 0.876, 0.882]
toolbox_map = [0.977, 0.969, 0.967, 0.970]


def create_bar_chart(values, title, filename, y_min, y_max):
    """Создание и сохранение сравнительной столбчатой диаграммы."""

    fig, ax = plt.subplots(figsize=(10, 6))

    bars = ax.bar(
        models,
        values,
        width=0.6
    )

    ax.set_title(title, fontsize=15, pad=15)
    ax.set_ylabel("mAP50-95", fontsize=12)

    ax.set_ylim(y_min, y_max)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.set_axisbelow(True)

    # Подписи значений над столбцами
    ax.bar_label(
        bars,
        labels=[f"{value:.3f}" for value in values],
        padding=5,
        fontsize=11
    )

    ax.tick_params(axis="x", labelsize=10)

    fig.tight_layout()

    # Сохранение в PNG
    output_path = OUTPUT_DIR / filename

    fig.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

    print(f"Saved: {output_path}")


def main():

    create_bar_chart(
        overall_map,
        "Overall model comparison (mAP50-95)",
        "comparison_overall_map5095.png",
        0.90,
        0.945
    )

    create_bar_chart(
        fire_extinguisher_map,
        "Fire extinguisher detection (mAP50-95)",
        "comparison_fire_extinguisher_map5095.png",
        0.86,
        0.895
    )

    create_bar_chart(
        toolbox_map,
        "Toolbox detection (mAP50-95)",
        "comparison_toolbox_map5095.png",
        0.95,
        0.99
    )

    print("\nAll charts have been generated successfully.")


if __name__ == "__main__":
    main()
