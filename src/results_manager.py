import math
import csv
import json

from src.config import RESULTS_DIR, DATASET_NAME


class ResultsManager:
    """
    Управление и сравнение результатов VPR-экспериментов.
    """

    def __init__(self):
        self.results_dir = RESULTS_DIR / DATASET_NAME

    def collect_results(self):
        """Сбор и проверка метрик всех моделей."""

        if not self.results_dir.is_dir():
            raise FileNotFoundError(self.results_dir)

        results = []
        seen_models = set()

        for metrics_path in sorted(
            self.results_dir.glob("*/metrics.json")
        ):
            with open(metrics_path, "r", encoding="utf-8") as file:
                data = json.load(file)

            required_fields = {
                "model",
                "dataset",
                "number_of_queries",
                "metrics",
            }

            missing_fields = required_fields - data.keys()

            if missing_fields:
                raise ValueError(
                    f"Missing fields in {metrics_path}: "
                    f"{sorted(missing_fields)}"
                )

            if data["dataset"] != DATASET_NAME:
                raise ValueError(
                    f"Dataset mismatch in {metrics_path}: "
                    f"{data['dataset']}"
                )

            model_name = data["model"]

            if model_name in seen_models:
                raise ValueError(
                    f"Duplicate model results: {model_name}"
                )

            if metrics_path.parent.name != model_name:
                raise ValueError(
                    f"Model directory mismatch: {metrics_path}"
                )

            if (
                isinstance(data["number_of_queries"], bool)
                or not isinstance(data["number_of_queries"], int)
                or data["number_of_queries"] <= 0
            ):
                raise ValueError(
                    f"Invalid query count in {metrics_path}"
                )

            if not isinstance(data["metrics"], dict) or not data["metrics"]:
                raise ValueError(
                    f"Invalid metrics in {metrics_path}"
                )

            for metric_name, value in data["metrics"].items():

                if not isinstance(metric_name, str) or not metric_name:
                    raise ValueError(
                        f"Invalid metric name in {metrics_path}"
                    )

                if (
                    isinstance(value, bool)
                    or not isinstance(value, (int, float))
                    or not math.isfinite(value)
                ):
                    raise ValueError(
                        f"Invalid metric {metric_name} in {metrics_path}"
                    )

                if not 0 <= value <= 1:
                    raise ValueError(
                        f"Metric out of range: {metric_name}={value}"
                    )

            row = {
                "model": model_name,
                "dataset": data["dataset"],
                "number_of_queries": data["number_of_queries"],
            }

            row.update(data["metrics"])

            results.append(row)
            seen_models.add(model_name)

        if not results:
            raise ValueError("No experiment results found")

        return results

    def save_comparison(self):
        """Сохранение сравнительной таблицы в CSV."""

        results = self.collect_results()

        output_path = self.results_dir / "comparison.csv"

        fieldnames = list(results[0].keys())

        for result in results:
            if set(result.keys()) != set(fieldnames):
                raise ValueError(
                    "Inconsistent metric columns between models"
                )

        with open(
            output_path,
            "w",
            newline="",
            encoding="utf-8-sig"
        ) as file:

            writer = csv.DictWriter(
                file,
                fieldnames=fieldnames
            )

            writer.writeheader()
            writer.writerows(results)

        print(f"Comparison saved: {output_path}")

        print("\nModel comparison:")

        for result in results:
            print(result)

        return output_path


if __name__ == "__main__":
    manager = ResultsManager()
    manager.save_comparison()
