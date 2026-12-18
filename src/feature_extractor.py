
from pathlib import Path
from typing import List

import torch
from PIL import Image

from src.config import IMAGE_EXTENSIONS
from src.model_adapters import ModelAdapter


class FeatureExtractor:
    """
    Извлечение дескрипторов изображений через ModelAdapter.
    """

    def __init__(self, adapter: ModelAdapter):

        if not isinstance(adapter, ModelAdapter):
            raise TypeError(
                "FeatureExtractor requires a ModelAdapter"
            )

        self.adapter = adapter
        self.model_name = adapter.model_name
        self.device = adapter.device

    def load_image(self, image_path: Path):
        """
        Загрузка изображения без предварительной обработки.
        Предобработка выполняется адаптером модели.
        """

        image_path = Path(image_path)

        if not image_path.exists():
            raise FileNotFoundError(image_path)

        with Image.open(image_path) as image:
            return image.convert("RGB").copy()

    def extract(self, image_path: Path):
        """
        Извлечение дескриптора одного изображения.
        """

        image = self.load_image(image_path)

        descriptor = self.adapter.extract(image)

        if not isinstance(descriptor, torch.Tensor):
            raise TypeError(
                f"Adapter '{self.model_name}' "
                "must return a torch.Tensor"
            )

        descriptor = descriptor.reshape(-1).cpu()

        if descriptor.numel() == 0:
            raise ValueError(
                f"Empty descriptor for image: {image_path}"
            )

        if not torch.isfinite(descriptor).all():
            raise ValueError(
                f"Invalid descriptor values for image: {image_path}"
            )

        return descriptor

    def extract_batch(self, image_paths: List[Path]):
        """
        Последовательное извлечение дескрипторов изображений.
        """

        if not image_paths:
            raise ValueError("Image paths list is empty")

        descriptors = []

        expected_dimension = None

        for image_path in image_paths:

            descriptor = self.extract(image_path)

            if expected_dimension is None:
                expected_dimension = descriptor.numel()

            elif descriptor.numel() != expected_dimension:
                raise ValueError(
                    f"Inconsistent descriptor dimensions: "
                    f"expected {expected_dimension}, "
                    f"got {descriptor.numel()} for {image_path}"
                )

            descriptors.append(descriptor)

        return torch.stack(descriptors)

    def extract_from_directory(self, directory: Path):
        """
        Извлечение дескрипторов всех изображений в папке.
        """

        directory = Path(directory)

        if not directory.exists():
            raise FileNotFoundError(
                f"Directory not found: {directory}"
            )

        if not directory.is_dir():
            raise NotADirectoryError(directory)

        image_paths = sorted([
            path
            for path in directory.rglob("*")
            if path.is_file()
            and path.suffix.lower() in IMAGE_EXTENSIONS
        ])

        if not image_paths:
            raise ValueError(
                f"No images found in: {directory}"
            )

        print(f"Found images: {len(image_paths)}")

        descriptors = self.extract_batch(image_paths)

        print(
            f"Descriptor dimension: {descriptors.shape[1]}"
        )

        return image_paths, descriptors

    def save_descriptors(self, descriptors, file_path: Path):
        """
        Сохранение дескрипторов на диск.
        """

        file_path = Path(file_path)

        file_path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        torch.save(descriptors.cpu(), file_path)

        print(f"Descriptors saved: {file_path}")

    def load_descriptors(self, file_path: Path):
        """
        Загрузка сохранённых дескрипторов.
        """

        file_path = Path(file_path)

        if not file_path.exists():
            raise FileNotFoundError(file_path)

        descriptors = torch.load(
            file_path,
            map_location="cpu",
            weights_only=True
        )

        if not isinstance(descriptors, torch.Tensor):
            raise TypeError(
                "Saved descriptors must be a torch.Tensor"
            )

        print(f"Descriptors loaded: {file_path}")

        return descriptors
