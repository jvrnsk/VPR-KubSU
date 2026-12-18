
import argparse
import configparser
import importlib
import json
import os
import shutil
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F

from feature_extract import feature_extract
from patchnetvlad.tools.datasets import PlaceDataset
from patchnetvlad.models.models_generic import get_backend, get_model
from patchnetvlad.models.local_matcher import local_matcher


def parse_args():
    parser = argparse.ArgumentParser(
        description="Patch-NetVLAD VPR experiment runner"
    )

    parser.add_argument("--database", required=True)
    parser.add_argument("--queries", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--top-k", type=int, default=10)

    return parser.parse_args()


def safe_normalise_func(input_diff, num_patches, patch_weights):
    """
    Нормализация оценок локального сопоставления.
    Защита от деления на ноль при одинаковых оценках.
    """
    if len(patch_weights) != num_patches:
        raise ValueError("Invalid number of patch weights")

    normed_diff = np.zeros(input_diff.shape[0], dtype=np.float64)

    for i in range(num_patches):
        values = input_diff[:, i]
        std = np.std(values)

        if std < 1e-12:
            continue

        normed_diff += patch_weights[i] * (
            (values - np.mean(values)) / std
        )

    return normed_diff


def create_staging_dataset(database_paths, query_paths, work_dir):
    """
    Создаёт временную структуру с уникальными именами файлов.
    Это предотвращает конфликты имён database/query.
    """

    images_dir = work_dir / "images"
    images_dir.mkdir(parents=True, exist_ok=True)

    database_list = work_dir / "database.txt"
    queries_list = work_dir / "queries.txt"

    staged_database = []
    staged_queries = []

    for index, source in enumerate(database_paths):
        source = Path(source)
        name = f"db_{index:06d}{source.suffix.lower()}"
        destination = images_dir / name

        shutil.copy2(source, destination)
        staged_database.append(name)

    for index, source in enumerate(query_paths):
        source = Path(source)
        name = f"query_{index:06d}{source.suffix.lower()}"
        destination = images_dir / name

        shutil.copy2(source, destination)
        staged_queries.append(name)

    database_list.write_text(
        "\n".join(staged_database),
        encoding="utf-8"
    )

    queries_list.write_text(
        "\n".join(staged_queries),
        encoding="utf-8"
    )

    return database_list, queries_list, images_dir


def main():
    args = parse_args()

    database_dir = Path(args.database).resolve()
    queries_dir = Path(args.queries).resolve()
    output_dir = Path(args.output).resolve()
    checkpoint_path = Path(args.checkpoint).resolve()
    config_path = Path(args.config).resolve()

    if not database_dir.is_dir():
        raise FileNotFoundError(database_dir)

    if not queries_dir.is_dir():
        raise FileNotFoundError(queries_dir)

    if not checkpoint_path.is_file():
        raise FileNotFoundError(checkpoint_path)

    if not config_path.is_file():
        raise FileNotFoundError(config_path)

    image_extensions = {
        ".jpg", ".jpeg", ".png", ".bmp", ".webp"
    }

    database_paths = sorted(
        p for p in database_dir.rglob("*")
        if p.is_file()
        and p.suffix.lower() in image_extensions
    )

    query_paths = sorted(
        p for p in queries_dir.rglob("*")
        if p.is_file()
        and p.suffix.lower() in image_extensions
    )

    if not database_paths:
        raise ValueError("Database contains no images")

    if not query_paths:
        raise ValueError("Query directory contains no images")

    print("=" * 60)
    print("PATCH-NETVLAD EXPERIMENT")
    print("=" * 60)
    print("Device: CPU")
    print("Database images:", len(database_paths))
    print("Query images:", len(query_paths))

    device = torch.device("cpu")
    torch.set_num_threads(max(1, min(4, os.cpu_count() or 1)))

    output_dir.mkdir(parents=True, exist_ok=True)

    work_dir = output_dir / "work"
    work_dir.mkdir(parents=True, exist_ok=True)

    features_dir = output_dir / "local_features"
    features_dir.mkdir(parents=True, exist_ok=True)

    # ---------------------------------------------------------
    # Configuration
    # ---------------------------------------------------------

    config = configparser.ConfigParser()
    config.read(config_path, encoding="utf-8")

    config["global_params"]["pooling"] = "patchnetvlad"
    config["global_params"]["vladv2"] = "false"
    config["global_params"]["num_pcs"] = "512"
    config["global_params"]["num_clusters"] = "64"
    config["global_params"]["patch_sizes"] = "5"
    config["global_params"]["strides"] = "1"
    config["global_params"]["threads"] = "0"
    config["global_params"]["ngpu"] = "0"

    config["feature_extract"]["cacheBatchSize"] = "1"

    # ---------------------------------------------------------
    # Prepare staged dataset
    # ---------------------------------------------------------

    database_list, queries_list, images_dir = (
        create_staging_dataset(
            database_paths,
            query_paths,
            work_dir
        )
    )

    dataset = PlaceDataset(
        str(queries_list),
        str(database_list),
        str(images_dir),
        None,
        config["feature_extract"]
    )

    if dataset.numDb != len(database_paths):
        raise RuntimeError("Database image count mismatch")

    if dataset.numQ != len(query_paths):
        raise RuntimeError("Query image count mismatch")

    # ---------------------------------------------------------
    # Load official Patch-NetVLAD model
    # ---------------------------------------------------------

    print("\nLoading VGG16 encoder...")

    encoder_dim, encoder = get_backend()

    print("Loading checkpoint...")

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True
    )

    if "state_dict" not in checkpoint:
        raise ValueError("Invalid Patch-NetVLAD checkpoint")

    config["global_params"]["num_clusters"] = str(
        checkpoint["state_dict"]["pool.centroids"].shape[0]
    )

    model = get_model(
        encoder,
        encoder_dim,
        config["global_params"],
        append_pca_layer=True
    )

    model.load_state_dict(checkpoint["state_dict"])
    model = model.to(device)
    model.eval()

    print("Patch-NetVLAD model loaded")
    print("Descriptor dimension:", checkpoint["num_pcs"])

    # ---------------------------------------------------------
    # Global and local feature extraction
    # ---------------------------------------------------------

    print("\nExtracting global and local descriptors...")

    opt = SimpleNamespace(
        output_features_dir=str(features_dir)
    )

    feature_extract(
        dataset,
        model,
        device,
        opt,
        config
    )

    global_features_path = features_dir / "globalfeats.npy"

    global_features = np.load(global_features_path)

    expected_count = len(database_paths) + len(query_paths)

    if global_features.shape[0] != expected_count:
        raise RuntimeError(
            "Unexpected number of extracted descriptors"
        )

    database_descriptors = global_features[:len(database_paths)]
    query_descriptors = global_features[len(database_paths):]

    # ---------------------------------------------------------
    # Global retrieval
    # ---------------------------------------------------------

    print("\nRunning global retrieval...")

    database_tensor = torch.from_numpy(
        database_descriptors
    ).float()

    query_tensor = torch.from_numpy(
        query_descriptors
    ).float()

    database_tensor = F.normalize(database_tensor, p=2, dim=1)
    query_tensor = F.normalize(query_tensor, p=2, dim=1)

    similarities = torch.mm(
        query_tensor,
        database_tensor.T
    ).numpy()

    candidate_count = min(
        max(1, args.top_k),
        len(database_paths)
    )

    predictions = np.argsort(
        -similarities,
        axis=1
    )[:, :candidate_count]

    # ---------------------------------------------------------
    # Local patch matching
    # ---------------------------------------------------------

    print("\nRunning local patch matching...")

    matcher_module = importlib.import_module(
        "patchnetvlad.models.local_matcher"
    )

    matcher_module.normalise_func = safe_normalise_func

    local_prefix = str(features_dir / "patchfeats")

    reordered_predictions = local_matcher(
        predictions,
        dataset,
        local_prefix,
        local_prefix,
        config,
        device
    )

    # ---------------------------------------------------------
    # Prepare results
    # ---------------------------------------------------------

    results = []

    for query_index, ranked_indices in enumerate(
        reordered_predictions
    ):
        query_results = []

        for database_index in ranked_indices:
            database_index = int(database_index)

            score = float(
                similarities[query_index, database_index]
            )

            query_results.append([
                database_index,
                score
            ])

        results.append(query_results)

    # ---------------------------------------------------------
    # Save output
    # ---------------------------------------------------------

    output_data = {
        "model": "patchnetvlad",
        "method": "global_retrieval_plus_local_reranking",
        "device": "cpu",
        "descriptor_dimension": int(global_features.shape[1]),
        "number_of_database_images": len(database_paths),
        "number_of_queries": len(query_paths),
        "candidate_count": candidate_count,
        "database_paths": [str(p) for p in database_paths],
        "query_paths": [str(p) for p in query_paths],
        "database_descriptors": database_descriptors,
        "query_descriptors": query_descriptors,
        "results": results
    }

    np.savez_compressed(
        output_dir / "runner_results.npz",
        database_descriptors=database_descriptors,
        query_descriptors=query_descriptors
    )

    metadata = {
        key: value
        for key, value in output_data.items()
        if key not in {
            "database_descriptors",
            "query_descriptors"
        }
    }

    with open(
        output_dir / "runner_results.json",
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(
            metadata,
            file,
            indent=4,
            ensure_ascii=False
        )

    np.save(
        output_dir / "similarities.npy",
        similarities
    )

    print("\nPatch-NetVLAD completed successfully")
    print("Database:", len(database_paths))
    print("Queries:", len(query_paths))
    print("Descriptor dimension:", global_features.shape[1])
    print("Candidates per query:", candidate_count)
    print("Results:", output_dir / "runner_results.json")
    print("=" * 60)


if __name__ == "__main__":
    main()
