import argparse
import csv
import json
import os
import random
import time
from pathlib import Path

import torch

from src.config import (
    ANNOTATIONS_DIR,
    DATABASE_DIR,
    DEVICE,
    FEATURES_DIR,
    RANDOM_SEED,
    RECALL_AT_N,
    RESULTS_DIR,
    TOP_K,
)
from src.evaluation import calculate_metrics, get_relative_path
from src.feature_extractor import FeatureExtractor
from src.model_manager import ModelManager
from src.retrieval import ImageRetriever


PROJECT_ROOT = Path(__file__).resolve().parents[1]

COCO_DIR = Path(
    os.environ.get(
        "VPR_COCO_DIR",
        str(PROJECT_ROOT / "external_data" / "coco-val2017" / "images" / "val2017"),
    )
)

CACHE_DIR = Path(
    os.environ.get(
        "VPR_CACHE_DIR",
        str(PROJECT_ROOT / "external_cache" / "COCO_descriptors"),
    )
)

OUTPUT_DIR = RESULTS_DIR / "kubsu" / "distractor_robustness"

DISTRACTOR_SIZES = [0, 500, 1000, 3000, 5000]

MODELS = [
    "cosplace_resnet18",
    "eigenplaces_resnet18",
    "mixvpr_resnet50_512",
    "netvlad_vgg16_pitts30k",
    "boq_resnet50_16384",
    "salad_dinov2",
    "cricavpr_dinov2",
    "megaloc_dinov2",
    "transvpr_pitts30k",
]


def load_baseline(model_name):
    path = FEATURES_DIR / "kubsu" / model_name / "experiment_results.pt"

    if not path.is_file():
        raise FileNotFoundError(f"Experiment file not found: {path}")

    data = torch.load(path, map_location="cpu", weights_only=True)

    required = {
        "database_paths",
        "database_descriptors",
        "query_descriptors",
        "query_paths",
    }

    missing = required - data.keys()

    if missing:
        raise ValueError(f"{model_name}: missing fields: {missing}")

    database_descriptors = data["database_descriptors"].float()
    query_descriptors = data["query_descriptors"].float()

    if database_descriptors.shape[0] != len(data["database_paths"]):
        raise ValueError(f"{model_name}: database descriptor count mismatch")

    if query_descriptors.shape[0] != len(data["query_paths"]):
        raise ValueError(f"{model_name}: query descriptor count mismatch")

    return data, database_descriptors, query_descriptors


def load_ground_truth(database_paths, query_paths):
    annotation_path = ANNOTATIONS_DIR / "ground_truth.json"

    with open(annotation_path, "r", encoding="utf-8") as file:
        annotations = json.load(file)

    database_names = [
        get_relative_path(path, DATABASE_DIR)
        for path in database_paths
    ]

    query_names = [
        get_relative_path(path, DATABASE_DIR.parent / "queries")
        for path in query_paths
    ]

    database_indices = {
        name: index
        for index, name in enumerate(database_names)
    }

    ground_truth = []

    for query_name in query_names:
        if query_name not in annotations:
            raise ValueError(f"Query missing from Ground Truth: {query_name}")

        correct_names = annotations[query_name]

        missing = [
            name for name in correct_names
            if name not in database_indices
        ]

        if missing:
            raise ValueError(
                f"Ground Truth images missing from database: {missing}"
            )

        ground_truth.append({
            database_indices[name] for name in correct_names
        })

    return ground_truth


def get_coco_paths():
    if not COCO_DIR.is_dir():
        raise FileNotFoundError(f"COCO directory not found: {COCO_DIR}")

    paths = sorted(
        path for path in COCO_DIR.iterdir()
        if path.is_file() and path.suffix.lower() == ".jpg"
    )

    if len(paths) < max(DISTRACTOR_SIZES):
        raise ValueError(
            f"Not enough COCO images: found {len(paths)}"
        )

    random.Random(RANDOM_SEED).shuffle(paths)

    print(f"COCO images found: {len(paths)}")
    print(f"Random seed: {RANDOM_SEED}")

    return paths




def extract_coco_descriptors(model_name, adapter, coco_paths, force=False):
    import gc

    CACHE_DIR.mkdir(parents=True, exist_ok=True)

    cache_path = CACHE_DIR / f"{model_name}_coco.pt"
    partial_path = CACHE_DIR / f"{model_name}_coco_partial.pt"

    expected_paths = [str(path) for path in coco_paths]

    # Проверяем полный кэш.
    if cache_path.is_file() and not force:
        print(f"Loading descriptor cache: {cache_path}")

        cache = torch.load(
            cache_path,
            map_location="cpu",
            weights_only=True,
        )

        if cache.get("paths") == expected_paths:
            descriptors = cache["descriptors"].float()

            if (
                descriptors.shape[0] == len(coco_paths)
                and torch.isfinite(descriptors).all()
            ):
                print("Complete cache is valid.")
                return descriptors

    if force:
        for path in (cache_path, partial_path):
            if path.exists():
                path.unlink()

    descriptors = None
    processed = 0

    # Восстанавливаем сохранённые дескрипторы.
    if partial_path.is_file():
        print(f"Loading partial cache: {partial_path}")

        partial = torch.load(
            partial_path,
            map_location="cpu",
            weights_only=True,
        )

        if partial.get("paths") == expected_paths:
            saved = partial["descriptors"].float()

            if (
                saved.ndim == 2
                and 0 < saved.shape[0] <= len(coco_paths)
                and torch.isfinite(saved).all()
            ):
                processed = saved.shape[0]

                descriptors = torch.empty(
                    (len(coco_paths), saved.shape[1]),
                    dtype=saved.dtype,
                )

                descriptors[:processed].copy_(saved)

                print(
                    f"Resuming from {processed}/{len(coco_paths)} images."
                )

            del saved
            del partial
            gc.collect()

    extractor = FeatureExtractor(adapter)

    chunk_size = 100
    started = time.time()
    newly_processed = 0

    for start in range(processed, len(coco_paths), chunk_size):
        batch_paths = coco_paths[start:start + chunk_size]

        batch = extractor.extract_batch(batch_paths).float()

        if not torch.isfinite(batch).all():
            raise ValueError(
                f"{model_name}: invalid descriptors at image {start}"
            )

        # Выделяем полный массив только при первом блоке.
        if descriptors is None:
            descriptors = torch.empty(
                (len(coco_paths), batch.shape[1]),
                dtype=batch.dtype,
            )

        if batch.shape[1] != descriptors.shape[1]:
            raise ValueError("Descriptor dimension changed.")

        end = start + batch.shape[0]
        descriptors[start:end].copy_(batch)

        processed = end
        newly_processed += batch.shape[0]

        del batch
        gc.collect()

        # Сохраняем промежуточный результат без torch.cat.
        temporary_path = partial_path.with_suffix(".tmp")

        torch.save(
            {
                "model": model_name,
                "paths": expected_paths,
                "descriptors": descriptors[:processed],
            },
            temporary_path,
        )

        temporary_path.replace(partial_path)

        elapsed = time.time() - started
        speed = newly_processed / elapsed if elapsed > 0 else 0

        print(
            f"COCO descriptors: {processed}/{len(coco_paths)} "
            f"| {speed:.2f} images/sec "
            f"| checkpoint saved"
        )

    if descriptors is None or processed != len(coco_paths):
        raise ValueError("Not all COCO descriptors were extracted.")

    if not torch.isfinite(descriptors).all():
        raise ValueError(f"{model_name}: invalid descriptors")

    # Сохраняем полный кэш.
    temporary_path = cache_path.with_suffix(".tmp")

    torch.save(
        {
            "model": model_name,
            "paths": expected_paths,
            "descriptors": descriptors,
        },
        temporary_path,
    )

    temporary_path.replace(cache_path)

    if partial_path.exists():
        partial_path.unlink()

    print(f"Descriptor cache saved: {cache_path}")
    print(f"Descriptor shape: {tuple(descriptors.shape)}")

    return descriptors

def run_model(model_name, manager, coco_paths, force=False):
    print("\n" + "=" * 70)
    print(f"MODEL: {model_name}")
    print("=" * 70)

    baseline_data, database_descriptors, query_descriptors = (
        load_baseline(model_name)
    )

    ground_truth = load_ground_truth(
        baseline_data["database_paths"],
        baseline_data["query_paths"],
    )

    print("Original database:", len(database_descriptors))
    print("Queries:", len(query_descriptors))
    print("Descriptor dimension:", database_descriptors.shape[1])

    adapter = manager.load_model(model_name)

    coco_descriptors = extract_coco_descriptors(
        model_name,
        adapter,
        coco_paths,
        force=force,
    )

    if coco_descriptors.shape[1] != database_descriptors.shape[1]:
        raise ValueError(
            f"Descriptor dimension mismatch for {model_name}: "
            f"COCO={coco_descriptors.shape[1]}, "
            f"KubSU={database_descriptors.shape[1]}"
        )

    model_results = []

    for distractor_count in DISTRACTOR_SIZES:
        print(f"\nTesting with {distractor_count} distractors...")

        if distractor_count == 0:
            combined_database = database_descriptors
        else:
            combined_database = torch.cat(
                [
                    database_descriptors,
                    coco_descriptors[:distractor_count],
                ],
                dim=0,
            )

        retriever = ImageRetriever(
            combined_database,
            device=DEVICE,
        )

        search_results = retriever.search_batch(
            query_descriptors,
            top_k=TOP_K,
        )

        predictions = [
            [index for index, score in results]
            for results in search_results
        ]

        metrics = calculate_metrics(
            predictions,
            ground_truth,
            RECALL_AT_N,
        )

        result = {
            "model": model_name,
            "distractors": distractor_count,
            "database_size": len(combined_database),
            "metrics": metrics,
        }

        model_results.append(result)

        print(f"Database size: {len(combined_database)}")

        for metric, value in metrics.items():
            print(f"{metric}: {value:.4f}")

    return model_results


def save_results(all_results):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    json_path = OUTPUT_DIR / "distractor_robustness.json"
    csv_path = OUTPUT_DIR / "distractor_robustness.csv"

    with open(json_path, "w", encoding="utf-8") as file:
        json.dump(
            all_results,
            file,
            indent=4,
            ensure_ascii=False,
        )

    rows = []

    for result in all_results:
        row = {
            "model": result["model"],
            "distractors": result["distractors"],
            "database_size": result["database_size"],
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
            writer = csv.DictWriter(file, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)

    print("\nResults saved:")
    print(json_path)
    print(csv_path)


def main():
    parser = argparse.ArgumentParser(
        description="VPR robustness test with COCO distractors"
    )

    parser.add_argument(
        "--model",
        default="cosplace_resnet18",
        choices=MODELS,
        help="Model to test",
    )

    parser.add_argument(
        "--all",
        action="store_true",
        help="Test all nine registered models",
    )

    parser.add_argument(
        "--force",
        action="store_true",
        help="Recalculate COCO descriptors even if cache exists",
    )

    args = parser.parse_args()

    print("=" * 70)
    print("VPR-KubSU: DISTRACTOR ROBUSTNESS EXPERIMENT")
    print("=" * 70)

    print("Device:", DEVICE)
    print("COCO directory:", COCO_DIR)
    print("Distractor sizes:", DISTRACTOR_SIZES)

    coco_paths = get_coco_paths()

    manager = ModelManager()

    selected_models = MODELS if args.all else [args.model]

    all_results = []

    for model_name in selected_models:
        try:
            results = run_model(
                model_name,
                manager,
                coco_paths,
                force=args.force,
            )

            all_results.extend(results)

            save_results(all_results)

        except Exception as error:
            print(f"\nERROR while processing {model_name}: {error}")
            raise

    print("\n" + "=" * 70)
    print("EXPERIMENT COMPLETED")
    print("=" * 70)

    save_results(all_results)


if __name__ == "__main__":
    main()
