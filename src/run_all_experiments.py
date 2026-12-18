
import gc
import subprocess
import sys
import random
from pathlib import Path

import numpy as np
import torch

from src.dataset_validator import validate_dataset

from src.config import (
    DATASET_NAME,
    PROJECT_ROOT,
    DATABASE_DIR,
    QUERIES_DIR,
    FEATURES_DIR,
    TOP_K,
    RANDOM_SEED,
)
from src.model_manager import ModelManager
from src.experiment import VPRExperiment
from src.evaluation import evaluate_experiment
from src.results_manager import ResultsManager


PATCHNETVLAD_DIR = (
    PROJECT_ROOT / "third_party" / "Patch-NetVLAD"
)

PATCHNETVLAD_RUNNER = (
    PATCHNETVLAD_DIR / "vpr_runner.py"
)

PATCHNETVLAD_CHECKPOINT = (
    PATCHNETVLAD_DIR
    / "patchnetvlad"
    / "pretrained_models"
    / "pittsburgh_WPCA512.pth.tar"
)

PATCHNETVLAD_CONFIG = (
    PATCHNETVLAD_DIR
    / "patchnetvlad"
    / "configs"
    / "speed.ini"
)

PATCHNETVLAD_OUTPUT = (
    FEATURES_DIR / DATASET_NAME / "patchnetvlad"
)

PIXI_EXE = (
    Path.home() / ".pixi" / "bin" / "pixi.exe"
)


def set_random_seed(seed=RANDOM_SEED):
    """Фиксация генераторов случайных чисел."""

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

    print(f"Random seed set to: {seed}")


def run_patchnetvlad():
    """Запуск Patch-NetVLAD в отдельном Pixi-окружении."""

    required_paths = [
        PATCHNETVLAD_DIR,
        PATCHNETVLAD_RUNNER,
        PATCHNETVLAD_CHECKPOINT,
        PATCHNETVLAD_CONFIG,
        DATABASE_DIR,
        QUERIES_DIR,
        PIXI_EXE,
    ]

    for path in required_paths:
        if not path.exists():
            raise FileNotFoundError(
                f"Required Patch-NetVLAD path not found: {path}"
            )

    command = [
        str(PIXI_EXE),
        "run",
        "--manifest-path",
        "pixi.toml",
        "python",
        "vpr_runner.py",
        "--database",
        str(DATABASE_DIR),
        "--queries",
        str(QUERIES_DIR),
        "--output",
        str(PATCHNETVLAD_OUTPUT),
        "--checkpoint",
        str(PATCHNETVLAD_CHECKPOINT),
        "--config",
        str(PATCHNETVLAD_CONFIG),
        "--top-k",
        str(TOP_K),
    ]

    print("\n" + "=" * 60)
    print("RUNNING PATCH-NETVLAD")
    print("=" * 60)

    subprocess.run(
        command,
        cwd=PATCHNETVLAD_DIR,
        check=True,
    )

    print("\nImporting Patch-NetVLAD results...")

    subprocess.run(
        [
            sys.executable,
            "-m",
            "src.import_patchnetvlad_results",
        ],
        cwd=PROJECT_ROOT,
        check=True,
    )

    print("Patch-NetVLAD experiment completed successfully.")


def run_all_experiments():

    set_random_seed()

    print("\n" + "=" * 60)
    print("VALIDATING DATASET")
    print("=" * 60)

    if not validate_dataset():
        print("\nPIPELINE STOPPED: Dataset validation failed.")
        return

    manager = ModelManager()

    model_names = list(manager.model_loaders.keys())
    all_model_names = model_names + ["patchnetvlad"]

    successful_models = []
    failed_experiments = []
    failed_evaluations = []

    print("\n" + "=" * 60)
    print("VPR-KubSU: COMPLETE EXPERIMENT PIPELINE")
    print("=" * 60)

    print(f"Dataset: {DATASET_NAME}")
    print(f"Models: {len(all_model_names)}")
    print("Registered models:", all_model_names)

    # Stage 1. Run standard models.

    for model_name in model_names:

        print("\n" + "-" * 60)
        print(f"RUNNING EXPERIMENT: {model_name}")
        print("-" * 60)

        experiment = None

        try:
            experiment = VPRExperiment(
                model_name=model_name
            )

            experiment.run()

            successful_models.append(model_name)

        except Exception as error:

            print(f"\nEXPERIMENT FAILED: {model_name}")
            print(f"Error: {error}")

            failed_experiments.append({
                "model": model_name,
                "error": str(error),
            })

        finally:
            if experiment is not None:
                del experiment

            gc.collect()
            print("Memory cleanup completed.")

    # Stage 2. Run Patch-NetVLAD separately.

    try:
        run_patchnetvlad()
        successful_models.append("patchnetvlad")

    except Exception as error:

        print("\nEXPERIMENT FAILED: patchnetvlad")
        print(f"Error: {error}")

        failed_experiments.append({
            "model": "patchnetvlad",
            "error": str(error),
        })

    gc.collect()

    # Stage 3. Evaluate successful experiments.

    print("\n" + "=" * 60)
    print("EVALUATING EXPERIMENTS")
    print("=" * 60)

    evaluated_models = []

    for model_name in successful_models:

        print(f"\nEvaluating: {model_name}")

        try:
            evaluate_experiment(model_name)
            evaluated_models.append(model_name)

        except Exception as error:

            print(f"\nEVALUATION FAILED: {model_name}")
            print(f"Error: {error}")

            failed_evaluations.append({
                "model": model_name,
                "error": str(error),
            })

    # Stage 4. Generate comparison.

    if evaluated_models:

        print("\n" + "=" * 60)
        print("GENERATING MODEL COMPARISON")
        print("=" * 60)

        try:
            results_manager = ResultsManager()
            comparison_path = results_manager.save_comparison()

            print(f"\nComparison file: {comparison_path}")

        except Exception as error:

            print("\nCOMPARISON GENERATION FAILED")
            print(f"Error: {error}")

    else:
        print("\nNo evaluated models available for comparison.")

    # Stage 5. Final report.

    print("\n" + "=" * 60)
    print("FINAL EXPERIMENT REPORT")
    print("=" * 60)

    print(f"Dataset: {DATASET_NAME}")
    print(f"Total models: {len(all_model_names)}")

    print("\nSuccessful experiments:")
    for model in successful_models:
        print(f"  + {model}")

    print("\nFailed experiments:")
    for item in failed_experiments:
        print(f"  - {item['model']}: {item['error']}")

    print("\nSuccessfully evaluated:")
    for model in evaluated_models:
        print(f"  + {model}")

    print("\nFailed evaluations:")
    for item in failed_evaluations:
        print(f"  - {item['model']}: {item['error']}")

    print("\n" + "=" * 60)
    print("PIPELINE COMPLETED")
    print("=" * 60)


if __name__ == "__main__":
    run_all_experiments()
