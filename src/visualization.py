
from pathlib import Path
from typing import List, Tuple

import matplotlib.pyplot as plt
from PIL import Image

from src.config import RESULTS_DIR, DATASET_NAME


def show_retrieval_results(
    query_path: Path,
    database_paths: List[Path],
    results: List[Tuple[int, float]],
    save_path: Path = None
):
    """
    Визуализация результатов поиска.

    query_path — путь к изображению-запросу.
    database_paths — пути к изображениям базы данных.
    results — список пар (индекс, сходство).
    save_path — путь сохранения изображения.
    """

    number_of_results = len(results)

    fig, axes = plt.subplots(
        1,
        number_of_results + 1,
        figsize=(4 * (number_of_results + 1), 5)
    )

    if number_of_results == 0:
        axes = [axes]

    # Изображение-запрос
    query_image = Image.open(query_path).convert("RGB")

    axes[0].imshow(query_image)
    axes[0].set_title("Query")
    axes[0].axis("off")

    # Найденные изображения
    for position, (index, score) in enumerate(results, start=1):

        image_path = database_paths[index]
        image = Image.open(image_path).convert("RGB")

        axes[position].imshow(image)

        axes[position].set_title(
            f"Rank {position}\nSimilarity: {score:.4f}"
        )

        axes[position].axis("off")

    plt.tight_layout()

    if save_path is not None:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)

        plt.savefig(
            save_path,
            dpi=200,
            bbox_inches="tight"
        )

        print(f"Visualization saved: {save_path}")

    plt.show()
    plt.close(fig)



def visualize_all_results(
    query_paths: List[Path],
    database_paths: List[Path],
    all_results: List[List[Tuple[int, float]]],
    model_name: str
):
    """
    Создание визуализаций для всех запросов
    с сохранением структуры локаций.
    """

    if len(query_paths) != len(all_results):
        raise ValueError(
            "Количество запросов и результатов не совпадает"
        )

    output_dir = (
        RESULTS_DIR
        / DATASET_NAME
        / model_name
        / "visualizations"
    )

    output_dir.mkdir(parents=True, exist_ok=True)

    for query_path, results in zip(query_paths, all_results):

        location = query_path.parent.name

        location_dir = output_dir / location
        location_dir.mkdir(parents=True, exist_ok=True)

        save_path = (
            location_dir
            / f"{query_path.stem}_results.png"
        )

        show_retrieval_results(
            query_path,
            database_paths,
            results,
            save_path
        )

    print("\nAll visualizations completed.")



if __name__ == "__main__":
    print("Visualization module loaded successfully.")
