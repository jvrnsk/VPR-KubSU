
from pathlib import Path
import csv
import json

from src.config import RESULTS_DIR, DATASET_NAME


def load_json(path):
    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


def write_csv(path, rows, fieldnames):
    with open(path, "w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames,
            extrasaction="ignore"
        )
        writer.writeheader()
        writer.writerows(rows)


def generate_comparison():
    results_dir = RESULTS_DIR / DATASET_NAME

    if not results_dir.is_dir():
        raise FileNotFoundError(
            f"Results directory not found: {results_dir}"
        )

    metrics_rows = []
    location_rows = []
    confusion_rows = []

    model_dirs = sorted(
        path for path in results_dir.iterdir()
        if path.is_dir()
    )

    for model_dir in model_dirs:
        metrics_path = model_dir / "metrics.json"
        analysis_path = model_dir / "error_analysis.json"

        if not metrics_path.is_file():
            continue

        metrics_data = load_json(metrics_path)

        row = {
            "model": metrics_data["model"],
            "dataset": metrics_data["dataset"],
            "database_images": metrics_data["number_of_database_images"],
            "queries": metrics_data["number_of_queries"]
        }

        row.update(metrics_data["metrics"])
        metrics_rows.append(row)

        if not analysis_path.is_file():
            continue

        analysis = load_json(analysis_path)

        for location, location_data in analysis.get(
            "per_location", {}
        ).items():
            location_row = {
                "model": metrics_data["model"],
                "location": location,
                "queries": location_data["number_of_queries"]
            }

            location_row.update(location_data["metrics"])
            location_rows.append(location_row)

        for top_n, matrix in analysis.get(
            "confusion_matrices", {}
        ).items():
            for query_location, predictions in matrix.items():
                for predicted_location, count in predictions.items():
                    confusion_rows.append({
                        "model": metrics_data["model"],
                        "top_n": top_n,
                        "query_location": query_location,
                        "predicted_location": predicted_location,
                        "wrong_matches": count
                    })

    if not metrics_rows:
        raise ValueError("No evaluated models found")

    output_metrics = results_dir / "metrics_comparison.csv"
    output_locations = results_dir / "location_comparison.csv"
    output_confusion = results_dir / "confusion_comparison.csv"

    metric_fields = list(metrics_rows[0].keys())

    write_csv(
        output_metrics,
        metrics_rows,
        metric_fields
    )

    location_fields = [
        "model",
        "location",
        "queries"
    ]

    for row in location_rows:
        for key in row:
            if key not in location_fields:
                location_fields.append(key)

    write_csv(
        output_locations,
        location_rows,
        location_fields
    )

    confusion_fields = [
        "model",
        "top_n",
        "query_location",
        "predicted_location",
        "wrong_matches"
    ]

    write_csv(
        output_confusion,
        confusion_rows,
        confusion_fields
    )

    print("\nCOMPARISON REPORTS GENERATED")
    print("=" * 50)
    print(f"Evaluated models: {len(metrics_rows)}")
    print(f"Metrics comparison: {output_metrics}")
    print(f"Location comparison: {output_locations}")
    print(f"Confusion comparison: {output_confusion}")
    print("=" * 50)


if __name__ == "__main__":
    generate_comparison()
