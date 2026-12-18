
from pathlib import Path
import torch

from src.visualization import visualize_all_results


def main():
    results_path = Path(
        "features/kubsu/patchnetvlad/experiment_results.pt"
    )

    print("Loading saved Patch-NetVLAD results...")

    data = torch.load(
        results_path,
        map_location="cpu",
        weights_only=False
    )

    if data["model"] != "patchnetvlad":
        raise ValueError(f"Unexpected model: {data['model']}")

    database_paths = [
        Path(path) for path in data["database_paths"]
    ]

    query_paths = [
        Path(path) for path in data["query_paths"]
    ]

    all_results = data["results"]

    print("Database images:", len(database_paths))
    print("Query images:", len(query_paths))
    print("Saved result lists:", len(all_results))

    visualize_all_results(
        query_paths=query_paths,
        database_paths=database_paths,
        all_results=all_results,
        model_name="patchnetvlad"
    )

    print("Patch-NetVLAD visualizations completed.")


if __name__ == "__main__":
    main()
