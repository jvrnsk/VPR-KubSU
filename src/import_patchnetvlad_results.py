
import json
from pathlib import Path

import numpy as np
import torch

from src.config import DATASET_NAME, FEATURES_DIR


def main():
    source_dir = FEATURES_DIR / DATASET_NAME / "patchnetvlad"

    json_path = source_dir / "runner_results.json"
    npz_path = source_dir / "runner_results.npz"

    if not json_path.is_file():
        raise FileNotFoundError(json_path)

    if not npz_path.is_file():
        raise FileNotFoundError(npz_path)

    with open(json_path, "r", encoding="utf-8") as file:
        metadata = json.load(file)

    with np.load(npz_path) as arrays:
        database_descriptors = arrays["database_descriptors"].copy()
        query_descriptors = arrays["query_descriptors"].copy()

    database_paths = metadata["database_paths"]
    query_paths = metadata["query_paths"]
    results = metadata["results"]

    if not database_paths or not query_paths:
        raise ValueError("Database or query paths are empty")

    if database_descriptors.ndim != 2:
        raise ValueError("Invalid database descriptor dimensions")

    if query_descriptors.ndim != 2:
        raise ValueError("Invalid query descriptor dimensions")

    if database_descriptors.shape[0] != len(database_paths):
        raise ValueError("Database descriptor count mismatch")

    if query_descriptors.shape[0] != len(query_paths):
        raise ValueError("Query descriptor count mismatch")

    if len(results) != len(query_paths):
        raise ValueError("Query results count mismatch")

    if database_descriptors.shape[1] != query_descriptors.shape[1]:
        raise ValueError("Descriptor dimensions do not match")

    if not np.isfinite(database_descriptors).all():
        raise ValueError("Database descriptors contain non-finite values")

    if not np.isfinite(query_descriptors).all():
        raise ValueError("Query descriptors contain non-finite values")

    for path in database_paths + query_paths:
        if not Path(path).is_file():
            raise FileNotFoundError(
                f"Image from Patch-NetVLAD metadata not found: {path}"
            )

    validated_results = []

    for query_index, query_results in enumerate(results):
        if not query_results:
            raise ValueError(
                f"Empty retrieval results for query {query_index}"
            )

        validated_query_results = []
        seen_indices = set()

        for item in query_results:
            if len(item) != 2:
                raise ValueError("Invalid retrieval result format")

            index, score = item
            index = int(index)
            score = float(score)

            if not 0 <= index < len(database_paths):
                raise ValueError(
                    f"Database index out of range: {index}"
                )

            if index in seen_indices:
                raise ValueError(
                    f"Duplicate database index: {index}"
                )

            if not np.isfinite(score):
                raise ValueError("Non-finite retrieval score")

            seen_indices.add(index)
            validated_query_results.append((index, score))

        validated_results.append(validated_query_results)

    output = {
        "format_version": 2,
        "dataset": DATASET_NAME,
        "model": "patchnetvlad",
        "device": "cpu",
        "descriptor_dimension": int(database_descriptors.shape[1]),
        "number_of_database_images": len(database_paths),
        "number_of_queries": len(query_paths),
        "database_paths": database_paths,
        "query_paths": query_paths,
        "database_descriptors": torch.from_numpy(
            database_descriptors
        ),
        "query_descriptors": torch.from_numpy(
            query_descriptors
        ),
        "results": validated_results,
    }

    output_path = source_dir / "experiment_results.pt"
    torch.save(output, output_path)

    print("=" * 50)
    print("Patch-NetVLAD results imported successfully")
    print("Dataset:", DATASET_NAME)
    print("Model:", output["model"])
    print("Descriptor dimension:", output["descriptor_dimension"])
    print("Database images:", len(database_paths))
    print("Queries:", len(query_paths))
    print("Output:", output_path)
    print("=" * 50)


if __name__ == "__main__":
    main()
