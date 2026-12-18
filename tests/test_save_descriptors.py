
import tempfile
from pathlib import Path

import torch
from PIL import Image

from src.model_manager import ModelManager
from src.feature_extractor import FeatureExtractor


def test_save_descriptors():
    # Создаём временную директорию
    with tempfile.TemporaryDirectory() as temp_dir:
        test_dir = Path(temp_dir)

        # Создаём тестовое изображение
        image_path = test_dir / "test_image.jpg"

        Image.new(
            "RGB",
            (640, 480),
            color="blue"
        ).save(image_path)

        # Загружаем CosPlace
        manager = ModelManager()
        adapter = manager.load_cosplace()

        # Создаём извлекатель признаков
        extractor = FeatureExtractor(adapter)

        # Извлекаем дескриптор
        descriptor = extractor.extract(image_path)

        print("\nOriginal descriptor shape:", descriptor.shape)

        # Сохраняем дескриптор
        save_path = test_dir / "test_descriptor.pt"

        extractor.save_descriptors(
            descriptor,
            save_path
        )

        # Проверяем существование файла
        assert save_path.exists()

        # Загружаем дескриптор
        loaded_descriptor = extractor.load_descriptors(save_path)

        print("Loaded descriptor shape:", loaded_descriptor.shape)

        # Проверяем размерность
        assert loaded_descriptor.shape == descriptor.shape

        # Проверяем совпадение
        assert torch.equal(
            descriptor,
            loaded_descriptor
        )

        print("Descriptors are equal:", True)
        print("Save and load test passed!")


if __name__ == "__main__":
    test_save_descriptors()
