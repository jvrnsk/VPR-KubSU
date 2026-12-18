
from pathlib import Path
from typing import Dict, List, Set
import json
import math

import torch

from src.config import (
    RECALL_AT_N,
    FEATURES_DIR,
    RESULTS_DIR,
    ANNOTATIONS_DIR,
    DATABASE_DIR,
    QUERIES_DIR,
    DATASET_NAME,
)



def calculate_metrics(
    predictions: List[List[int]],
    ground_truth: List[Set[int]],
    recall_values: List[int] = RECALL_AT_N
) -> Dict[str, float]:
    """
    Расчёт Recall@N, Precision@N, Query Error Rate@N
    и Wrong Result Rate@N.
    """

    if len(predictions) != len(ground_truth):
        raise ValueError(
            "Number of predictions and ground truth entries must match"
        )

    if not predictions:
        raise ValueError("Prediction list is empty")

    if not recall_values:
        raise ValueError("Recall values list is empty")

    if any(
        not isinstance(n, int) or isinstance(n, bool) or n <= 0
        for n in recall_values
    ):
        raise ValueError(
            "All metric N values must be positive integers"
        )

    if len(set(recall_values)) != len(recall_values):
        raise ValueError(
            "Metric N values must not contain duplicates"
        )

    results = {}

    for n in recall_values:
        successful_queries = 0
        queries_with_errors = 0

        total_correct = 0
        total_results = 0
        total_wrong = 0

        for predicted, correct in zip(predictions, ground_truth):
            top_n = predicted[:n]

            if not top_n:
                raise ValueError("A query has no predictions")

            correct_count = sum(
                1 for index in top_n if index in correct
            )

            wrong_count = len(top_n) - correct_count

            if correct_count > 0:
                successful_queries += 1

            if wrong_count > 0:
                queries_with_errors += 1

            total_correct += correct_count
            total_wrong += wrong_count
            total_results += len(top_n)

        results[f"Recall@{n}"] = (
            successful_queries / len(predictions)
        )

        results[f"Precision@{n}"] = (
            total_correct / total_results
        )

        results[f"Query Error Rate@{n}"] = (
            queries_with_errors / len(predictions)
        )

        results[f"Wrong Result Rate@{n}"] = (
            total_wrong / total_results
        )

    return results


def calculate_recall(
    predictions: List[List[int]],
    ground_truth: List[Set[int]],
    recall_values: List[int] = RECALL_AT_N
) -> Dict[str, float]:
    """
    Совместимость со старой функцией расчёта Recall.
    """

    metrics = calculate_metrics(
        predictions,
        ground_truth,
        recall_values
    )

    return {
        key: value
        for key, value in metrics.items()
        if key.startswith("Recall@")
    }


def calculate_location_analysis(
    predictions: List[List[int]],
    ground_truth: List[Set[int]],
    query_names: List[str],
    database_names: List[str],
    recall_values: List[int] = RECALL_AT_N
) -> Dict:
    """
    Анализ качества поиска отдельно по каждой локации.
    Формирует матрицу неправильных совпадений.
    """

    locations = sorted({
        name.split("/")[0]
        for name in query_names
    })

    analysis = {
        "per_location": {},
        "confusion_matrices": {},
        "query_errors": {}
    }

    for location in locations:
        query_indices = [
            i for i, name in enumerate(query_names)
            if name.split("/")[0] == location
        ]

        location_data = {
            "number_of_queries": len(query_indices),
            "metrics": {}
        }

        for n in recall_values:
            successful = 0
            queries_with_errors = 0
            correct_total = 0
            wrong_total = 0
            result_total = 0

            for i in query_indices:
                top_n = predictions[i][:n]
                correct = ground_truth[i]

                correct_count = sum(
                    index in correct for index in top_n
                )
                wrong_count = len(top_n) - correct_count

                successful += int(correct_count > 0)
                queries_with_errors += int(wrong_count > 0)

                correct_total += correct_count
                wrong_total += wrong_count
                result_total += len(top_n)

            location_data["metrics"][f"Recall@{n}"] = (
                successful / len(query_indices)
            )

            location_data["metrics"][f"Precision@{n}"] = (
                correct_total / result_total
                if result_total else 0.0
            )

            location_data["metrics"][f"Query Error Rate@{n}"] = (
                queries_with_errors / len(query_indices)
            )

            location_data["metrics"][f"Wrong Result Rate@{n}"] = (
                wrong_total / result_total
                if result_total else 0.0
            )

        analysis["per_location"][location] = location_data

    for n in recall_values:
        matrix = {}
        query_errors = {}

        for i, predicted in enumerate(predictions):
            query_name = query_names[i]
            query_place = query_name.split("/")[0]

            wrong_results = []

            for index in predicted[:n]:
                database_name = database_names[index]
                database_place = database_name.split("/")[0]

                if database_place != query_place:
                    wrong_results.append({
                        "image": database_name,
                        "predicted_location": database_place
                    })

                    if query_place not in matrix:
                        matrix[query_place] = {}

                    matrix[query_place][database_place] = (
                        matrix[query_place].get(database_place, 0) + 1
                    )

            if wrong_results:
                query_errors[query_name] = wrong_results

        analysis["confusion_matrices"][f"top_{n}"] = matrix
        analysis["query_errors"][f"top_{n}"] = query_errors

    return analysis


def get_relative_path(path, root):
    """
    Получение пути изображения относительно корневой папки.
    """

    path = Path(path).resolve()
    root = Path(root).resolve()

    try:
        return path.relative_to(root).as_posix()
    except ValueError:
        raise ValueError(
            f"Image path is outside the expected directory: {path}"
        )


def evaluate_experiment(model_name="cosplace_resnet18"):
    """
    Оценка сохранённого эксперимента с помощью Ground Truth.

    Поддерживает плоскую и вложенную структуру датасета.
    """

    print("\n" + "=" * 50)
    print("VPR-KubSU: EXPERIMENT EVALUATION")
    print("=" * 50)

    print(f"Dataset: {DATASET_NAME}")
    print(f"Model: {model_name}")

    experiment_path = (
        FEATURES_DIR
        / DATASET_NAME
        / model_name
        / "experiment_results.pt"
    )

    annotation_path = (
        ANNOTATIONS_DIR
        / "ground_truth.json"
    )

    if not experiment_path.is_file():
        raise FileNotFoundError(
            f"Experiment results not found: {experiment_path}"
        )

    if not annotation_path.is_file():
        raise FileNotFoundError(
            f"Ground Truth not found: {annotation_path}"
        )

    data = torch.load(
        experiment_path,
        map_location="cpu",
        weights_only=True
    )

    if not isinstance(data, dict):
        raise ValueError(
            "Experiment results must contain a dictionary"
        )

    required_fields = {
        "dataset",
        "model",
        "database_paths",
        "query_paths",
        "results"
    }

    missing_fields = required_fields - data.keys()

    if missing_fields:
        raise ValueError(
            f"Missing fields in experiment results: {missing_fields}"
        )

    if data["dataset"] != DATASET_NAME:
        raise ValueError(
            f"Dataset mismatch: expected '{DATASET_NAME}', "
            f"got '{data['dataset']}'"
        )

    if data["model"] != model_name:
        raise ValueError(
            f"Model mismatch: expected '{model_name}', "
            f"got '{data['model']}'"
        )

    database_paths = data["database_paths"]
    query_paths = data["query_paths"]
    search_results = data["results"]

    if (
        not isinstance(database_paths, (list, tuple))
        or not database_paths
    ):
        raise ValueError("Database contains no images")

    if (
        not isinstance(query_paths, (list, tuple))
        or not query_paths
    ):
        raise ValueError("Query dataset contains no images")

    if not isinstance(search_results, (list, tuple)):
        raise ValueError("Search results must be a list")

    if len(query_paths) != len(search_results):
        raise ValueError(
            "Number of queries does not match number of search results"
        )

    # Проверка существования файлов и получение относительных путей.

    for path in database_paths:
        if not Path(path).is_file():
            raise FileNotFoundError(
                f"Database image not found: {path}"
            )

    for path in query_paths:
        if not Path(path).is_file():
            raise FileNotFoundError(
                f"Query image not found: {path}"
            )

    database_names = [
        get_relative_path(path, DATABASE_DIR)
        for path in database_paths
    ]

    query_names = [
        get_relative_path(path, QUERIES_DIR)
        for path in query_paths
    ]

    if len(set(database_names)) != len(database_names):
        raise ValueError(
            "Duplicate database image paths found"
        )

    if len(set(query_names)) != len(query_names):
        raise ValueError(
            "Duplicate query image paths found"
        )

    # Проверка пересечения физических файлов.

    database_resolved = {
        Path(path).resolve()
        for path in database_paths
    }

    query_resolved = {
        Path(path).resolve()
        for path in query_paths
    }

    if database_resolved & query_resolved:
        raise ValueError(
            "Database and query datasets contain the same physical files"
        )

    # Создание соответствия пути и индекса изображения.

    database_indices = {
        name: index
        for index, name in enumerate(database_names)
    }

    # Загрузка Ground Truth.

    try:
        with open(
            annotation_path,
            "r",
            encoding="utf-8"
        ) as file:
            ground_truth_data = json.load(file)

    except json.JSONDecodeError as error:
        raise ValueError(
            f"Invalid Ground Truth JSON: {error}"
        )

    if not isinstance(ground_truth_data, dict):
        raise ValueError(
            "Ground Truth must contain a JSON object"
        )

    if not all(
        isinstance(key, str) and key
        for key in ground_truth_data
    ):
        raise ValueError(
            "Ground Truth contains invalid query paths"
        )

    query_name_set = set(query_names)

    missing_queries = (
        query_name_set - set(ground_truth_data)
    )

    extra_queries = (
        set(ground_truth_data) - query_name_set
    )

    if missing_queries:
        raise ValueError(
            f"Ground Truth missing queries: {sorted(missing_queries)}"
        )

    if extra_queries:
        raise ValueError(
            f"Ground Truth contains unknown queries: {sorted(extra_queries)}"
        )

    predictions = []
    ground_truth = []

    # Обработка каждого запроса.

    for query_name, query_results in zip(
        query_names,
        search_results
    ):

        correct_names = ground_truth_data[query_name]

        if (
            not isinstance(correct_names, list)
            or not correct_names
        ):
            raise ValueError(
                f"Invalid Ground Truth for query: {query_name}"
            )

        correct_indices = set()
        seen_names = set()

        query_place = (
            query_name.split("/")[0]
            if "/" in query_name
            else None
        )

        for name in correct_names:

            if not isinstance(name, str) or not name:
                raise ValueError(
                    f"Invalid database path in Ground Truth "
                    f"for {query_name}: {name}"
                )

            if name in seen_names:
                raise ValueError(
                    f"Duplicate database path in Ground Truth "
                    f"for {query_name}: {name}"
                )

            seen_names.add(name)

            if name not in database_indices:
                raise ValueError(
                    f"Image not found in database: {name}"
                )

            database_place = (
                name.split("/")[0]
                if "/" in name
                else None
            )

            if (
                query_place is not None
                and database_place != query_place
            ):
                raise ValueError(
                    f"Location mismatch: query {query_name} "
                    f"and database image {name}"
                )

            correct_indices.add(
                database_indices[name]
            )

        # Проверка результатов поиска.

        if not isinstance(query_results, (list, tuple)):
            raise ValueError(
                f"Invalid search results for query: {query_name}"
            )

        if not query_results:
            raise ValueError(
                f"No search results for query: {query_name}"
            )

        predicted_indices = []

        for result in query_results:

            if (
                not isinstance(result, (list, tuple))
                or len(result) != 2
            ):
                raise ValueError(
                    f"Invalid search result format for {query_name}"
                )

            index, score = result

            if (
                isinstance(index, bool)
                or not isinstance(index, int)
            ):
                raise ValueError(
                    f"Invalid database index for {query_name}: {index}"
                )

            if index < 0 or index >= len(database_paths):
                raise ValueError(
                    f"Database index out of range: {index}"
                )

            if index in predicted_indices:
                raise ValueError(
                    f"Duplicate prediction index for {query_name}: {index}"
                )

            try:
                score = float(score)
            except (TypeError, ValueError):
                raise ValueError(
                    f"Invalid similarity score for {query_name}: {score}"
                )

            if not math.isfinite(score):
                raise ValueError(
                    f"Non-finite similarity score for {query_name}"
                )

            predicted_indices.append(index)

        predictions.append(predicted_indices)
        ground_truth.append(correct_indices)

    # Расчёт метрик.

    metrics = calculate_metrics(
    predictions,
    ground_truth
    )

    location_analysis = calculate_location_analysis(
    predictions=predictions,
    ground_truth=ground_truth,
    query_names=query_names,
    database_names=database_names
    )

    # Сохранение результатов.

    output_dir = (
        RESULTS_DIR
        / DATASET_NAME
        / model_name
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    output_path = output_dir / "metrics.json"

    analysis_path = output_dir / "error_analysis.json"

    with open(
        analysis_path,
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(
            location_analysis,
            file,
            indent=4,
            ensure_ascii=False
        )

    output_data = {
    "dataset": DATASET_NAME,
    "model": model_name,
    "number_of_database_images": len(database_paths),
    "number_of_queries": len(query_paths),
    "metric_n_values": RECALL_AT_N,
    "metrics": metrics
    }

    with open(
        output_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            output_data,
            file,
            indent=4,
            ensure_ascii=False
        )

    print("\nEvaluation results:")

    for metric, value in metrics.items():
        print(f"{metric}: {value:.4f}")

    print(f"\nDatabase images: {len(database_paths)}")
    print(f"Queries: {len(query_paths)}")
    print(f"Metrics saved: {output_path}")
    print(f"Error analysis saved: {analysis_path}")

    print("=" * 50)

    return metrics


if __name__ == "__main__":
    evaluate_experiment()
