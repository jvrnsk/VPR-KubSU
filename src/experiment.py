
import torch

from src.model_manager import ModelManager
from src.feature_extractor import FeatureExtractor
from src.retrieval import ImageRetriever
from src.visualization import visualize_all_results

from src.config import (
    DATABASE_DIR,
    QUERIES_DIR,
    FEATURES_DIR,
    TOP_K,
    DATASET_NAME,
    DEVICE
)


class VPRExperiment:
    """
    Управление полным экспериментом VPR.
    """

    def __init__(
        self,
        model_name="cosplace_resnet18",
        manager=None
    ):

        self.manager = manager or ModelManager()

        self.model_name = model_name

        self.adapter = self.manager.load_model(model_name)

        self.extractor = FeatureExtractor(self.adapter)

        self.database_paths = []
        self.query_paths = []

        self.database_descriptors = None
        self.query_descriptors = None

        self.results = []

    def extract_features(self):
        """
        Извлечение признаков базы и запросов.
        """

        print("\nExtracting database features...")

        self.database_paths, self.database_descriptors = (
            self.extractor.extract_from_directory(DATABASE_DIR)
        )

        print("\nExtracting query features...")

        self.query_paths, self.query_descriptors = (
            self.extractor.extract_from_directory(QUERIES_DIR)
        )

        if (
            self.database_descriptors.shape[1]
            != self.query_descriptors.shape[1]
        ):
            raise ValueError(
                "Database and query descriptor dimensions do not match"
            )

        print("\nFeature extraction completed.")

    def run_retrieval(self):
        """
        Запуск поиска похожих изображений.
        """

        if self.database_descriptors is None:
            raise RuntimeError(
                "Database descriptors are missing"
            )

        if self.query_descriptors is None:
            raise RuntimeError(
                "Query descriptors are missing"
            )

        retriever = ImageRetriever(
            self.database_descriptors
        )

        self.results = retriever.search_batch(
            self.query_descriptors,
            top_k=TOP_K
        )

        print("\nRetrieval completed.")
        print("Number of queries:", len(self.results))

    def visualize_results(self):
        """
        Визуализация результатов поиска.
        """

        visualize_all_results(
            self.query_paths,
            self.database_paths,
            self.results,
            self.model_name
        )

    def save_results(self):
        """
        Сохранение результатов эксперимента и метаданных.
        """

        output_dir = (
            FEATURES_DIR
            / DATASET_NAME
            / self.model_name
        )

        output_dir.mkdir(
            parents=True,
            exist_ok=True
        )

        data = {
            "format_version": 2,

            "dataset": DATASET_NAME,
            "model": self.model_name,

            "device": str(DEVICE),

            "descriptor_dimension": (
                self.database_descriptors.shape[1]
            ),

            "number_of_database_images": len(
                self.database_paths
            ),

            "number_of_queries": len(
                self.query_paths
            ),

            "database_paths": [
                str(path) for path in self.database_paths
            ],

            "query_paths": [
                str(path) for path in self.query_paths
            ],

            "database_descriptors": (
                self.database_descriptors.cpu()
            ),

            "query_descriptors": (
                self.query_descriptors.cpu()
            ),

            "results": self.results
        }

        output_path = output_dir / "experiment_results.pt"

        torch.save(data, output_path)

        print(f"\nResults saved: {output_path}")

        return output_path

    def run(self):
        """
        Полный запуск эксперимента.
        """

        print("\n" + "=" * 50)
        print(f"DATASET: {DATASET_NAME}")
        print(f"MODEL: {self.model_name}")
        print("=" * 50)

        self.extract_features()

        self.run_retrieval()

        self.save_results()

        try:
            self.visualize_results()

        except Exception as error:
            print("\nWARNING: Visualization failed.")
            print(f"Error: {error}")
            print("Experiment results were saved successfully.")

        print("\nExperiment completed.")

        return self.results


if __name__ == "__main__":

    experiment = VPRExperiment(
        model_name="eigenplaces_resnet18"
    )

    experiment.run()
