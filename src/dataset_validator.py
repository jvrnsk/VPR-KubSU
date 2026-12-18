
import json
from collections import Counter
from pathlib import Path

from PIL import Image

from src.config import (
    DATABASE_DIR,
    QUERIES_DIR,
    ANNOTATIONS_DIR,
    IMAGE_EXTENSIONS,
)


MIN_IMAGES_PER_PLACE = 20


def get_images(directory):
    """Получение всех изображений из папки."""
    if not directory.exists():
        raise FileNotFoundError(
            f"Directory not found: {directory}"
        )

    return sorted(
        path for path in directory.rglob("*")
        if path.is_file()
        and path.suffix.lower() in IMAGE_EXTENSIONS
    )


def get_place_id(path, root):
    """Определение ID локации по первой папке."""
    relative_path = path.relative_to(root)

    if len(relative_path.parts) < 2:
        return None

    return relative_path.parts[0]


def validate_images(paths, directory_name):
    """Проверка читаемости изображений."""
    errors = []

    for path in paths:
        try:
            with Image.open(path) as image:
                image.verify()
        except Exception as error:
            errors.append(
                f"{directory_name}: invalid image "
                f"{path}: {error}"
            )

    return errors


def validate_dataset():
    """Проверка структуры, изображений и Ground Truth."""

    print("\n" + "=" * 60)
    print("VPR-KubSU DATASET VALIDATION")
    print("=" * 60)

    errors = []
    warnings = []

    database_paths = get_images(DATABASE_DIR)
    query_paths = get_images(QUERIES_DIR)

    print(f"\nDatabase images: {len(database_paths)}")
    print(f"Query images: {len(query_paths)}")

    if not database_paths:
        errors.append("Database is empty")

    if not query_paths:
        errors.append("Queries directory is empty")

    # Проверка структуры папок.
    database_places = {
        get_place_id(path, DATABASE_DIR)
        for path in database_paths
    }

    query_places = {
        get_place_id(path, QUERIES_DIR)
        for path in query_paths
    }

    if None in database_places:
        errors.append(
            "Database images must be inside place folders"
        )

    if None in query_places:
        errors.append(
            "Query images must be inside place folders"
        )

    database_places.discard(None)
    query_places.discard(None)

    all_places = database_places | query_places

    missing_query_places = database_places - query_places
    missing_database_places = query_places - database_places

    for place in sorted(missing_query_places):
        errors.append(
            f"No query images for database location: {place}"
        )

    for place in sorted(missing_database_places):
        errors.append(
            f"No database images for query location: {place}"
        )

    # Проверка количества изображений.
    print("\nImages per location:")

    for place in sorted(all_places):
        database_count = sum(
            get_place_id(path, DATABASE_DIR) == place
            for path in database_paths
        )

        query_count = sum(
            get_place_id(path, QUERIES_DIR) == place
            for path in query_paths
        )

        total_count = database_count + query_count

        print(
            f"{place}: database={database_count}, "
            f"queries={query_count}, total={total_count}"
        )

        if total_count < MIN_IMAGES_PER_PLACE:
            errors.append(
                f"{place}: only {total_count} images; "
                f"minimum required is {MIN_IMAGES_PER_PLACE}"
            )

        if database_count == 0:
            errors.append(
                f"{place}: database contains no images"
            )

        if query_count == 0:
            errors.append(
                f"{place}: queries contain no images"
            )

    # Проверка повторяющихся имён файлов внутри каждой части.
    for paths, directory_name in (
        (database_paths, "Database"),
        (query_paths, "Queries"),
    ):
        relative_names = [
            path.relative_to(
                DATABASE_DIR if directory_name == "Database"
                else QUERIES_DIR
            ).as_posix()
            for path in paths
        ]

        duplicates = [
            name
            for name, count in Counter(relative_names).items()
            if count > 1
        ]

        if duplicates:
            errors.append(
                f"{directory_name}: duplicate relative paths "
                f"{duplicates}"
            )

    # Проверка пересечения физических файлов.
    database_resolved = {
        path.resolve() for path in database_paths
    }

    query_resolved = {
        path.resolve() for path in query_paths
    }

    overlap = database_resolved & query_resolved

    if overlap:
        errors.append(
            f"Same physical files found in database and queries: "
            f"{sorted(str(path) for path in overlap)}"
        )

    # Проверка читаемости изображений.
    print("\nChecking image files...")

    errors.extend(
        validate_images(database_paths, "Database")
    )

    errors.extend(
        validate_images(query_paths, "Queries")
    )

    print("Image checks completed.")

    # Подготовка относительных путей.
    database_names = {
        path.relative_to(DATABASE_DIR).as_posix()
        for path in database_paths
    }

    query_names = {
        path.relative_to(QUERIES_DIR).as_posix()
        for path in query_paths
    }

    # Проверка Ground Truth.
    annotation_path = ANNOTATIONS_DIR / "ground_truth.json"

    if not annotation_path.exists():
        errors.append(
            f"Ground Truth not found: {annotation_path}"
        )
    else:
        try:
            with open(
                annotation_path,
                "r",
                encoding="utf-8"
            ) as file:
                ground_truth = json.load(file)

            if not isinstance(ground_truth, dict):
                errors.append(
                    "Ground Truth must contain a JSON object"
                )
            else:
                for query_name in query_names:
                    if query_name not in ground_truth:
                        errors.append(
                            f"Missing Ground Truth for query: "
                            f"{query_name}"
                        )
                        continue

                    correct_names = ground_truth[query_name]

                    if (
                        not isinstance(correct_names, list)
                        or not correct_names
                    ):
                        errors.append(
                            f"Invalid Ground Truth for query: "
                            f"{query_name}"
                        )
                        continue

                    query_place = query_name.split("/")[0]

                    if not isinstance(query_name, str) or not query_name:
                        errors.append(
                            f"Invalid query path in Ground Truth: {query_name}"
                        )
                    continue

                    for name in correct_names:
                        if not isinstance(name, str):
                            errors.append(
                                f"Invalid database path in Ground "
                                f"Truth for {query_name}: {name}"
                            )
                            continue

                        if not name:
                            errors.append(
                                f"Empty database path in Ground Truth for {query_name}"
                        )
                        continue

                        if name not in database_names:
                            errors.append(
                                f"Database image not found: {name}"
                            )
                            continue

                        database_place = name.split("/")[0]

                        if database_place != query_place:
                            errors.append(
                                f"Location mismatch: query "
                                f"{query_name} and database image "
                                f"{name}"
                            )

                        if len(correct_names) != len(set(correct_names)):
                            errors.append(
                                f"Duplicate database paths in Ground Truth for {query_name}"
                        )

                extra_queries = (
                    set(ground_truth.keys()) - query_names
                )

                if extra_queries:
                    errors.append(
                        "Ground Truth contains unknown queries: "
                        f"{sorted(extra_queries)}"
                    )

        except json.JSONDecodeError as error:
            errors.append(
                f"Invalid Ground Truth JSON: {error}"
            )

    # Итог проверки.
    print("\n" + "-" * 60)

    for warning in warnings:
        print("[WARNING]", warning)

    for error in errors:
        print("[ERROR]", error)

    if errors:
        print("\nVALIDATION FAILED")
        print("Errors:", len(errors))
        print("Warnings:", len(warnings))
        print("=" * 60)
        return False

    print("\nVALIDATION PASSED")
    print("Errors: 0")
    print("Warnings:", len(warnings))
    print("=" * 60)

    return True


if __name__ == "__main__":
    validate_dataset()
