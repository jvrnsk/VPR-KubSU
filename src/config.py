from pathlib import Path
import torch


# Корневая директория проекта
PROJECT_ROOT = Path(__file__).resolve().parent.parent


# Основная директория данных
DATA_DIR = PROJECT_ROOT / "data"


# Выбор используемого датасета:
# "temporary" — временный датасет
# "kubsu" — фотографии территории КубГУ

DATASET_NAME = "kubsu"

DATASET_DIR = DATA_DIR / DATASET_NAME

DATABASE_DIR = DATASET_DIR / "database"
QUERIES_DIR = DATASET_DIR / "queries"
ANNOTATIONS_DIR = DATASET_DIR / "annotations"


# Остальные директории проекта
CONFIGS_DIR = PROJECT_ROOT / "configs"
MODELS_DIR = PROJECT_ROOT / "models"
FEATURES_DIR = PROJECT_ROOT / "features"
RESULTS_DIR = PROJECT_ROOT / "results"


# Устройство вычислений
DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# Параметры предобработки изображений
# Используется адаптерами CosPlace и EigenPlaces
COSPLACE_EIGENPLACES_IMAGE_SIZE = (480, 640)

IMAGE_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".webp"
}


# Параметры поиска
TOP_K = 10

SIMILARITY_METRIC = "cosine"


# Параметры оценки
RECALL_AT_N = [1, 5, 10]


# Настройки экспериментов
RANDOM_SEED = 42


def print_config():
    """Вывод основных настроек проекта."""

    print("=" * 50)
    print("VPR-KubSU CONFIGURATION")
    print("=" * 50)

    print(f"Project root: {PROJECT_ROOT}")
    print(f"Dataset: {DATASET_NAME}")
    print(f"Dataset directory: {DATASET_DIR}")
    print(f"Database directory: {DATABASE_DIR}")
    print(f"Queries directory: {QUERIES_DIR}")
    print(f"Annotations directory: {ANNOTATIONS_DIR}")
    print(f"Device: {DEVICE}")
    print(
        "CosPlace/EigenPlaces image size: "
        f"{COSPLACE_EIGENPLACES_IMAGE_SIZE}"
    )
    print(f"Top-K: {TOP_K}")
    print(f"Similarity metric: {SIMILARITY_METRIC}")
    print(f"Recall metrics: {RECALL_AT_N}")

    print("=" * 50)


if __name__ == "__main__":
    print_config()
