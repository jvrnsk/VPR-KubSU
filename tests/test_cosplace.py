
import torch
from PIL import Image

from src.model_manager import ModelManager
from src.feature_extractor import FeatureExtractor


def test_cosplace():
    # Загружаем CosPlace через ModelManager
    manager = ModelManager()
    adapter = manager.load_cosplace()

    # Создаём искусственное изображение
    image = Image.new("RGB", (640, 480), color="blue")

    # Сохраняем изображение во временный файл
    image_path = "tests/cosplace_test_image.jpg"
    image.save(image_path)

    try:
        # Извлекаем дескриптор
        extractor = FeatureExtractor(adapter)
        descriptor = extractor.extract(image_path)

        # Проверяем размерность
        assert descriptor.shape == (512,)

        # Проверяем конечность значений
        assert torch.isfinite(descriptor).all()

        # Проверяем L2-нормализацию
        assert torch.isclose(
            descriptor.norm(),
            torch.tensor(1.0),
            atol=1e-4
        )

        print("CosPlace test passed!")

    finally:
        # Удаляем временное изображение
        import os
        if os.path.exists(image_path):
            os.remove(image_path)


if __name__ == "__main__":
    test_cosplace()
