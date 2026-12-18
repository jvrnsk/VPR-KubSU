
import tempfile
from pathlib import Path

from PIL import Image, ImageDraw
import torch

from src.model_manager import ModelManager
from src.feature_extractor import FeatureExtractor
from src.retrieval import ImageRetriever


def test_full_retrieval():
    # Создаём временную директорию для теста
    with tempfile.TemporaryDirectory() as temp_dir:
        test_dir = Path(temp_dir)

        database_dir = test_dir / "database"
        database_dir.mkdir()

        image_paths = []

        # Создаём три тестовых изображения
        for i, color in enumerate(["red", "green", "blue"]):
            image = Image.new("RGB", (640, 480), color=color)

            draw = ImageDraw.Draw(image)
            draw.text((50, 50), f"Test image {i}", fill="white")

            image_path = database_dir / f"image_{i}.jpg"
            image.save(image_path)

            image_paths.append(image_path)

        # Создаём запрос — копию первого изображения
        query_path = test_dir / "query.jpg"
        Image.open(image_paths[0]).save(query_path)

        # Загружаем CosPlace
        manager = ModelManager()
        adapter = manager.load_cosplace()

        extractor = FeatureExtractor(adapter)

        # Извлекаем дескрипторы базы
        database_descriptors = extractor.extract_batch(image_paths)

        assert database_descriptors.shape == (3, 512)
        assert torch.isfinite(database_descriptors).all()

        # Извлекаем дескриптор запроса
        query_descriptor = extractor.extract(query_path)

        assert query_descriptor.shape == (512,)
        assert torch.isfinite(query_descriptor).all()

        # Выполняем поиск
        retriever = ImageRetriever(database_descriptors)
        results = retriever.search(query_descriptor, top_k=3)

        # Проверяем результаты поиска
        assert len(results) == 3
        assert results[0][0] == 0

        for index, score in results:
            assert 0 <= index < len(image_paths)
            assert torch.isfinite(torch.tensor(score))

        print("Full retrieval test passed!")


if __name__ == "__main__":
    test_full_retrieval()
