
import tempfile
from pathlib import Path

import torch
from PIL import Image

from src.model_manager import ModelManager
from src.feature_extractor import FeatureExtractor


def test_feature_extractor():
    # Создаём временное изображение
    with tempfile.TemporaryDirectory() as temp_dir:
        image_path = Path(temp_dir) / "test_image.jpg"

        Image.new(
            "RGB",
            (640, 480),
            color="blue"
        ).save(image_path)

        # Загружаем CosPlace
        manager = ModelManager()
        adapter = manager.load_cosplace()

        extractor = FeatureExtractor(adapter)

        # Извлекаем дескриптор
        descriptor = extractor.extract(image_path)

        # Проверяем размерность
        assert descriptor.shape == (512,)

        # Проверяем конечность значений
        assert torch.isfinite(descriptor).all()

        # Проверяем норму дескриптора
        assert torch.isclose(
            descriptor.norm(),
            torch.tensor(1.0),
            atol=1e-4
        )

        print("Feature extractor test passed!")


if __name__ == "__main__":
    test_feature_extractor()
