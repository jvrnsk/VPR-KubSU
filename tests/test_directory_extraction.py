
import tempfile
from pathlib import Path

import torch
from PIL import Image

from src.model_manager import ModelManager
from src.feature_extractor import FeatureExtractor


def test_directory_extraction():
    # Создаём временную директорию для теста
    with tempfile.TemporaryDirectory() as temp_dir:
        test_dir = Path(temp_dir)

        image_dir = test_dir / "images"
        image_dir.mkdir()

        # Создаём три тестовых изображения
        for i in range(3):
            image = Image.new(
                "RGB",
                (640, 480),
                color=(i * 70, 100, 150)
            )
            image.save(image_dir / f"image_{i}.jpg")

        # Загружаем CosPlace
        manager = ModelManager()
        adapter = manager.load_cosplace()

        extractor = FeatureExtractor(adapter)

        # Извлекаем дескрипторы из всей папки
        image_paths, descriptors = extractor.extract_from_directory(
            image_dir
        )

        # Проверяем количество изображений
        assert len(image_paths) == 3

        # Проверяем размерность дескрипторов
        assert descriptors.shape == (3, 512)

        # Проверяем конечность значений
        assert torch.isfinite(descriptors).all()

        # Проверяем L2-норму каждого дескриптора
        norms = torch.linalg.vector_norm(descriptors, dim=1)

        assert torch.allclose(
            norms,
            torch.ones(3),
            atol=1e-4
        )

        # Проверяем сохранение и загрузку
        save_path = test_dir / "descriptors.pt"

        extractor.save_descriptors(
            descriptors,
            save_path
        )

        loaded_descriptors = extractor.load_descriptors(save_path)

        assert torch.equal(
            descriptors,
            loaded_descriptors
        )

        print("Directory extraction test passed!")


if __name__ == "__main__":
    test_directory_extraction()
