
import argparse
import configparser
import csv
import importlib
import json
import os
import random
import shutil
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F


# ---------------------------------------------------------
# Paths
# ---------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

PATCHNETVLAD_DIR = (
    PROJECT_ROOT / "third_party" / "Patch-NetVLAD"
)

sys.path.insert(0, str(PATCHNETVLAD_DIR))

from vpr_runner import (
    create_staging_dataset,
    safe_normalise_func,
)

from patchnetvlad.tools.datasets import PlaceDataset
from patchnetvlad.models.models_generic import (
    get_backend,
    get_model,
)

from feature_extract import feature_extract

from src.config import (
    ANNOTATIONS_DIR,
    DATABASE_DIR,
    QUERIES_DIR,
    RANDOM_SEED,
    RECALL_AT_N,
    RESULTS_DIR,
    TOP_K,
)

from src.evaluation import calculate_metrics
from src.run_distractor_experiment import load_ground_truth


COCO_DIR = Path(
    os.environ.get(
        "VPR_COCO_DIR",
        str(PROJECT_ROOT / "external_data" / "coco-val2017" / "images" / "val2017"),
    )
)

CACHE_DIR = Path(
    os.environ.get(
        "VPR_PATCHNETVLAD_CACHE_DIR",
        str(PROJECT_ROOT / "external_cache" / "PatchNetVLAD_distractor_cache"),
    )
)

OUTPUT_DIR = (
    RESULTS_DIR
    / "kubsu"
    / "distractor_robustness"
)

DISTRACTOR_SIZES = [0, 500, 1000, 3000, 5000]

CHECKPOINT_PATH = (
    PATCHNETVLAD_DIR
    / "patchnetvlad"
    / "pretrained_models"
    / "pittsburgh_WPCA512.pth.tar"
)

CONFIG_PATH = (
    PATCHNETVLAD_DIR
    / "patchnetvlad"
    / "configs"
    / "speed.ini"
)

IMAGE_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".webp",
}


# ---------------------------------------------------------
# Dataset preparation
# ---------------------------------------------------------

def get_image_paths(directory):
    if not directory.is_dir():
        raise FileNotFoundError(directory)

    return sorted(
        path
        for path in directory.rglob("*")
        if path.is_file()
        and path.suffix.lower() in IMAGE_EXTENSIONS
    )


def get_coco_paths():
    paths = get_image_paths(COCO_DIR)

    if len(paths) < 5000:
        raise ValueError(
            f"Expected at least 5000 COCO images, got {len(paths)}"
        )

    random.Random(RANDOM_SEED).shuffle(paths)

    return paths[:5000]


# ---------------------------------------------------------
# Configuration and model
# ---------------------------------------------------------

def load_configuration():
    config = configparser.ConfigParser()

    if not CONFIG_PATH.is_file():
        raise FileNotFoundError(CONFIG_PATH)

    config.read(CONFIG_PATH, encoding="utf-8")

    config["global_params"]["pooling"] = "patchnetvlad"
    config["global_params"]["vladv2"] = "false"
    config["global_params"]["num_pcs"] = "512"
    config["global_params"]["num_clusters"] = "64"
    config["global_params"]["patch_sizes"] = "5"
    config["global_params"]["strides"] = "1"
    config["global_params"]["threads"] = "0"
    config["global_params"]["ngpu"] = "0"

    config["feature_extract"]["cacheBatchSize"] = "1"

    return config


def load_patchnetvlad_model(config):
    if not CHECKPOINT_PATH.is_file():
        raise FileNotFoundError(CHECKPOINT_PATH)

    print("\nLoading VGG16 encoder...")

    encoder_dim, encoder = get_backend()

    print("Loading checkpoint...")

    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location="cpu",
        weights_only=True,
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
        append_pca_layer=True,
    )

    model.load_state_dict(checkpoint["state_dict"])
    model = model.to(torch.device("cpu"))
    model.eval()

    print("Patch-NetVLAD loaded")
    print("Descriptor dimension:", checkpoint["num_pcs"])

    return model


# ---------------------------------------------------------
# Feature cache
# ---------------------------------------------------------

def cache_is_valid(
    database_paths,
    query_paths,
    coco_paths,
    patch_sizes,
):
    manifest_path = CACHE_DIR / "manifest.json"
    global_path = CACHE_DIR / "local_features" / "globalfeats.npy"

    if not manifest_path.is_file():
        return False

    if not global_path.is_file():
        return False

    try:
        with open(
            manifest_path,
            "r",
            encoding="utf-8",
        ) as file:
            manifest = json.load(file)

        expected_database = [
            str(path) for path in database_paths
        ]

        expected_queries = [
            str(path) for path in query_paths
        ]

        expected_coco = [
            str(path) for path in coco_paths
        ]

        if manifest["database_paths"] != expected_database:
            return False

        if manifest["query_paths"] != expected_queries:
            return False

        if manifest["coco_paths"] != expected_coco:
            return False

        if manifest["patch_sizes"] != patch_sizes:
            return False

        global_features = np.load(
            global_path,
            mmap_mode="r",
        )

        expected_count = (
            len(database_paths)
            + len(coco_paths)
            + len(query_paths)
        )

        if global_features.shape != (expected_count, 512):
            return False

        local_dir = CACHE_DIR / "local_features"

        expected_local_count = (
            expected_count * len(patch_sizes)
        )

        actual_local_count = sum(
            len(
                list(
                    local_dir.glob(
                        f"patchfeats_psize{size}_*.npy"
                    )
                )
            )
            for size in patch_sizes
        )

        if actual_local_count != expected_local_count:
            return False

        return True

    except Exception as error:
        print("Cache validation failed:", error)
        return False


def save_manifest(
    database_paths,
    query_paths,
    coco_paths,
    patch_sizes,
):
    manifest = {
        "database_paths": [
            str(path) for path in database_paths
        ],
        "query_paths": [
            str(path) for path in query_paths
        ],
        "coco_paths": [
            str(path) for path in coco_paths
        ],
        "patch_sizes": patch_sizes,
    }

    CACHE_DIR.mkdir(parents=True, exist_ok=True)

    temporary_path = CACHE_DIR / "manifest.tmp"
    manifest_path = CACHE_DIR / "manifest.json"

    with open(
        temporary_path,
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            manifest,
            file,
            indent=2,
            ensure_ascii=False,
        )

    temporary_path.replace(manifest_path)


# ---------------------------------------------------------
# Feature extraction
# ---------------------------------------------------------

def prepare_features(
    database_paths,
    query_paths,
    coco_paths,
    config,
    force=False,
):
    all_database_paths = (
        database_paths + coco_paths
    )

    patch_sizes = [
        int(value)
        for value in config["global_params"][
            "patch_sizes"
        ].split(",")
    ]

    local_dir = CACHE_DIR / "local_features"
    work_dir = CACHE_DIR / "work"

    if (
        not force
        and cache_is_valid(
            database_paths,
            query_paths,
            coco_paths,
            patch_sizes,
        )
    ):
        print("\nUsing existing Patch-NetVLAD feature cache")

        global_features = np.load(
            local_dir / "globalfeats.npy"
        )

        return global_features

    print("\nPreparing full database...")

    if local_dir.exists():
        shutil.rmtree(local_dir)

    if work_dir.exists():
        shutil.rmtree(work_dir)

    local_dir.mkdir(parents=True, exist_ok=True)
    work_dir.mkdir(parents=True, exist_ok=True)

    database_list, queries_list, images_dir = (
        create_staging_dataset(
            all_database_paths,
            query_paths,
            work_dir,
        )
    )

    dataset = PlaceDataset(
        str(queries_list),
        str(database_list),
        str(images_dir),
        None,
        config["feature_extract"],
    )

    expected_database_count = len(all_database_paths)

    if dataset.numDb != expected_database_count:
        raise RuntimeError("Database image count mismatch")

    if dataset.numQ != len(query_paths):
        raise RuntimeError("Query image count mismatch")

    model = load_patchnetvlad_model(config)

    print("\nExtracting global and local descriptors...")
    print("Database:", len(all_database_paths))
    print("Queries:", len(query_paths))
    print(
        "Total images:",
        len(all_database_paths) + len(query_paths),
    )

    options = SimpleNamespace(
        output_features_dir=str(local_dir)
    )

    feature_extract(
        dataset,
        model,
        torch.device("cpu"),
        options,
        config,
    )

    global_features = np.load(
        local_dir / "globalfeats.npy"
    )

    expected_count = (
        len(all_database_paths)
        + len(query_paths)
    )

    if global_features.shape != (expected_count, 512):
        raise RuntimeError(
            f"Unexpected global feature shape: "
            f"{global_features.shape}"
        )

    save_manifest(
        database_paths,
        query_paths,
        coco_paths,
        patch_sizes,
    )

    print("\nFeature extraction completed")
    print("Global features:", global_features.shape)

    return global_features


# ---------------------------------------------------------
# Detailed diagnostics
# ---------------------------------------------------------

def build_query_diagnostics(
    query_paths,
    all_database_paths,
    final_predictions,
    ground_truth,
    original_count,
):
    query_diagnostics = []

    for query_index, (
        query_path,
        ranked_indices,
        correct_indices,
    ) in enumerate(
        zip(
            query_paths,
            final_predictions,
            ground_truth,
        )
    ):

        ranked_results = []

        for rank, database_index in enumerate(
            ranked_indices,
            start=1,
        ):
            image_path = all_database_paths[
                database_index
            ]

            is_correct = (
                database_index in correct_indices
            )

            is_distractor = (
                database_index >= original_count
            )

            ranked_results.append({
                "rank": rank,
                "database_index": database_index,
                "image_name": image_path.name,
                "image_path": str(image_path),
                "is_correct": is_correct,
                "is_distractor": is_distractor,
            })

        first_correct_rank = next(
            (
                item["rank"]
                for item in ranked_results
                if item["is_correct"]
            ),
            None,
        )

        query_diagnostics.append({
            "query_index": query_index,
            "query_name": query_path.name,
            "query_path": str(query_path),

            "correct_database_images": [
                all_database_paths[index].name
                for index in sorted(correct_indices)
            ],

            "first_correct_rank": first_correct_rank,

            "top1_correct": any(
                item["is_correct"]
                for item in ranked_results[:1]
            ),

            "top5_correct": any(
                item["is_correct"]
                for item in ranked_results[:5]
            ),

            "top10_correct": any(
                item["is_correct"]
                for item in ranked_results[:10]
            ),

            "distractors_top10": sum(
                item["is_distractor"]
                for item in ranked_results[:10]
            ),

            "ranked_results": ranked_results,
        })

    return query_diagnostics


def save_diagnostics(diagnostics_data):
    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    diagnostics_path = (
        OUTPUT_DIR
        / "patchnetvlad_distractor_diagnostics.json"
    )

    temporary_path = (
        OUTPUT_DIR
        / "patchnetvlad_distractor_diagnostics.tmp"
    )

    with open(
        temporary_path,
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            diagnostics_data,
            file,
            indent=4,
            ensure_ascii=False,
        )

    temporary_path.replace(diagnostics_path)

    print(
        "\nDetailed diagnostics saved:",
        diagnostics_path,
    )


# ---------------------------------------------------------
# Evaluation
# ---------------------------------------------------------

def evaluate_variants(
    global_features,
    database_paths,
    query_paths,
    coco_paths,
):
    original_count = len(database_paths)

    all_database_paths = (
        list(database_paths) + list(coco_paths)
    )

    expected_feature_count = (
        len(all_database_paths) + len(query_paths)
    )

    if global_features.shape != (
        expected_feature_count,
        512,
    ):
        raise RuntimeError(
            "Feature count does not match the dataset: "
            f"{global_features.shape}, "
            f"expected ({expected_feature_count}, 512)"
        )

    database_descriptors = global_features[
        :len(all_database_paths)
    ]

    query_descriptors = global_features[
        len(all_database_paths):
    ]

    database_tensor = torch.from_numpy(
        np.asarray(database_descriptors)
    ).float()

    query_tensor = torch.from_numpy(
        np.asarray(query_descriptors)
    ).float()

    database_tensor = F.normalize(
        database_tensor,
        p=2,
        dim=1,
    )

    query_tensor = F.normalize(
        query_tensor,
        p=2,
        dim=1,
    )

    # Dataset was created using the full database.
    work_dir = CACHE_DIR / "work"

    database_list = work_dir / "database.txt"
    queries_list = work_dir / "queries.txt"
    images_dir = work_dir / "images"

    for required_path in (
        database_list,
        queries_list,
        images_dir,
    ):
        if not required_path.exists():
            raise FileNotFoundError(
                f"Staging dataset is missing: {required_path}"
            )

    config = load_configuration()

    dataset = PlaceDataset(
        str(queries_list),
        str(database_list),
        str(images_dir),
        None,
        config["feature_extract"],
    )

    matcher_module = importlib.import_module(
        "patchnetvlad.models.local_matcher"
    )

    matcher_module.normalise_func = safe_normalise_func

    local_prefix = str(
        CACHE_DIR / "local_features" / "patchfeats"
    )

    ground_truth = load_ground_truth(
        [str(path) for path in database_paths],
        [str(path) for path in query_paths],
    )

    if len(ground_truth) != len(query_paths):
        raise RuntimeError(
            "Ground Truth count does not match query count"
        )

    results = []

    diagnostics_data = {
        "model": "patchnetvlad",
        "database_original_size": original_count,
        "query_count": len(query_paths),
        "settings": [],
    }

    for distractor_count in DISTRACTOR_SIZES:
        print("\n" + "=" * 65)
        print(
            f"PATCH-NETVLAD: {distractor_count} distractors"
        )
        print("=" * 65)

        database_size = original_count + distractor_count

        current_database = database_tensor[:database_size]

        similarities = torch.mm(
            query_tensor,
            current_database.T,
        ).numpy()

        candidate_count = min(
            TOP_K,
            database_size,
        )

        predictions = np.argsort(
            -similarities,
            axis=1,
        )[:, :candidate_count]

        print("Global retrieval completed")
        print("Running local patch matching...")

        reordered_predictions = (
            matcher_module.local_matcher(
                predictions,
                dataset,
                local_prefix,
                local_prefix,
                config,
                torch.device("cpu"),
            )
        )

        final_predictions = [
            [int(index) for index in ranked]
            for ranked in reordered_predictions
        ]

        metrics = calculate_metrics(
            final_predictions,
            ground_truth,
            RECALL_AT_N,
        )

        query_diagnostics = build_query_diagnostics(
            query_paths,
            all_database_paths,
            final_predictions,
            ground_truth,
            original_count,
        )

        diagnostics_data["settings"].append({
            "distractors": distractor_count,
            "database_size": database_size,
            "queries": query_diagnostics,
        })

        save_diagnostics(diagnostics_data)

        result = {
            "model": "patchnetvlad",
            "distractors": distractor_count,
            "database_size": database_size,
            "method": "global_retrieval_plus_local_reranking",
            "metrics": metrics,
        }

        results.append(result)

        print("\nMetrics:")

        for name, value in metrics.items():
            print(f"{name}: {value:.4f}")

        save_results(results)

    return results


# ---------------------------------------------------------
# Save aggregated results
# ---------------------------------------------------------

def save_results(results):
    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    json_path = (
        OUTPUT_DIR
        / "patchnetvlad_distractor_robustness.json"
    )

    csv_path = (
        OUTPUT_DIR
        / "patchnetvlad_distractor_robustness.csv"
    )

    with open(
        json_path,
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            results,
            file,
            indent=4,
            ensure_ascii=False,
        )

    rows = []

    for result in results:
        row = {
            "model": result["model"],
            "distractors": result["distractors"],
            "database_size": result["database_size"],
            "method": result["method"],
        }

        row.update(result["metrics"])
        rows.append(row)

    if rows:
        fieldnames = list(rows[0].keys())

        with open(
            csv_path,
            "w",
            newline="",
            encoding="utf-8-sig",
        ) as file:
            writer = csv.DictWriter(
                file,
                fieldnames=fieldnames,
            )

            writer.writeheader()
            writer.writerows(rows)

    print("\nResults saved:")
    print(json_path)
    print(csv_path)


# ---------------------------------------------------------
# Main
# ---------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Patch-NetVLAD distractor robustness experiment"
    )

    parser.add_argument(
        "--force",
        action="store_true",
        help="Force feature re-extraction",
    )

    args = parser.parse_args()

    start_time = time.time()

    torch.set_num_threads(
        max(1, min(4, __import__("os").cpu_count() or 1))
    )

    print("=" * 70)
    print("PATCH-NETVLAD DISTRACTOR ROBUSTNESS EXPERIMENT")
    print("=" * 70)

    database_paths = get_image_paths(DATABASE_DIR)
    query_paths = get_image_paths(QUERIES_DIR)
    coco_paths = get_coco_paths()

    if len(database_paths) != 60:
        raise ValueError(
            f"Expected 60 KubSU database images, got {len(database_paths)}"
        )

    if len(query_paths) != 20:
        raise ValueError(
            f"Expected 20 KubSU queries, got {len(query_paths)}"
        )

    print("KubSU database:", len(database_paths))
    print("KubSU queries:", len(query_paths))
    print("COCO distractors:", len(coco_paths))
    print(
        "Maximum database:",
        len(database_paths) + len(coco_paths),
    )

    config = load_configuration()

    global_features = prepare_features(
        database_paths,
        query_paths,
        coco_paths,
        config,
        force=args.force,
    )

    results = evaluate_variants(
        global_features,
        database_paths,
        query_paths,
        coco_paths,
    )

    elapsed = time.time() - start_time

    print("\n" + "=" * 70)
    print("PATCH-NETVLAD EXPERIMENT COMPLETED")
    print("=" * 70)
    print(f"Elapsed time: {elapsed / 60:.1f} minutes")
    print("Tested distractor counts:", DISTRACTOR_SIZES)
    print("Results directory:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
