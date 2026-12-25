from abc import ABC, abstractmethod

import torch
from PIL import Image
from torchvision import transforms
from torchvision.transforms import InterpolationMode

from src.config import COSPLACE_EIGENPLACES_IMAGE_SIZE


class ModelAdapter(ABC):
    """
    Базовый интерфейс адаптера VPR-модели.
    """

    def __init__(self, model, device, model_name):

        self.model = model
        self.device = torch.device(device)
        self.model_name = model_name

        self.model = self.model.to(self.device)
        self.model.eval()

    @abstractmethod
    def preprocess(self, image: Image.Image):
        pass

    @abstractmethod
    def extract(self, image: Image.Image):
        pass


class TorchVPRAdapter(ModelAdapter):
    """
    Базовый адаптер для стандартных PyTorch VPR-моделей.
    """

    def __init__(self, model, device, model_name):

        super().__init__(
            model=model,
            device=device,
            model_name=model_name
        )

        self.transform = transforms.Compose([
            transforms.Resize(COSPLACE_EIGENPLACES_IMAGE_SIZE),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ])

    def preprocess(self, image: Image.Image):

        if not isinstance(image, Image.Image):
            raise TypeError("Input image must be a PIL Image")

        image = image.convert("RGB")
        tensor = self.transform(image)

        return tensor.unsqueeze(0).to(self.device)

    @torch.no_grad()
    def extract(self, image: Image.Image):

        tensor = self.preprocess(image)

        descriptor = self.model(tensor)

        if isinstance(descriptor, dict):
            descriptor = descriptor.get("descriptor")

        if descriptor is None:
            raise ValueError(
                f"Model '{self.model_name}' did not return a descriptor"
            )

        if not isinstance(descriptor, torch.Tensor):
            raise TypeError("Invalid descriptor type")

        descriptor = descriptor.reshape(-1)

        if descriptor.numel() == 0:
            raise ValueError("Empty descriptor")

        if not torch.isfinite(descriptor).all():
            raise ValueError("Descriptor contains invalid values")

        return descriptor.cpu()


class CosPlaceAdapter(TorchVPRAdapter):
    """
    Адаптер CosPlace.
    """

    def __init__(self, model, device):

        super().__init__(
            model=model,
            device=device,
            model_name="cosplace_resnet18"
        )


class EigenPlacesAdapter(TorchVPRAdapter):
    """
    Адаптер EigenPlaces.
    """

    def __init__(self, model, device):

        super().__init__(
            model=model,
            device=device,
            model_name="eigenplaces_resnet18"
        )


class MixVPRAdapter(ModelAdapter):
    """
    Адаптер MixVPR с отдельной предобработкой изображений.
    """

    def __init__(self, model, device):

        super().__init__(
            model=model,
            device=device,
            model_name="mixvpr_resnet50_512"
        )

        self.transform = transforms.Compose([
            transforms.Resize(
                (320, 320),
                interpolation=InterpolationMode.BICUBIC
            ),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ])

    def preprocess(self, image: Image.Image):

        if not isinstance(image, Image.Image):
            raise TypeError("Input image must be a PIL Image")

        image = image.convert("RGB")

        tensor = self.transform(image)

        return tensor.unsqueeze(0).to(self.device)

    @torch.no_grad()
    def extract(self, image: Image.Image):

        tensor = self.preprocess(image)

        descriptor = self.model(tensor)

        if not isinstance(descriptor, torch.Tensor):
            raise TypeError(
                "MixVPR must return a torch.Tensor"
            )

        descriptor = descriptor.reshape(-1)

        if descriptor.numel() != 512:
            raise ValueError(
                f"Expected 512-dimensional descriptor, "
                f"got {descriptor.numel()}"
            )

        if not torch.isfinite(descriptor).all():
            raise ValueError(
                "MixVPR returned invalid descriptor values"
            )

        return descriptor.cpu()
class NetVLADAdapter(ModelAdapter):
    """
    Адаптер NetVLAD с оригинальной предобработкой HLoc.
    """

    def __init__(self, model, device):

        super().__init__(
            model=model,
            device=device,
            model_name="netvlad_vgg16_pitts30k"
        )

    def preprocess(self, image: Image.Image):

        if not isinstance(image, Image.Image):
            raise TypeError("Input image must be a PIL Image")

        image = image.convert("RGB")

        tensor = self.model.preprocess_image(image)

        return tensor.to(self.device)

    @torch.no_grad()
    def extract(self, image: Image.Image):

        tensor = self.preprocess(image)

        descriptor = self.model(tensor)

        if not isinstance(descriptor, torch.Tensor):
            raise TypeError(
                "NetVLAD must return a torch.Tensor"
            )

        descriptor = descriptor.reshape(-1)

        if descriptor.numel() != 4096:
            raise ValueError(
                f"Expected 4096-dimensional descriptor, "
                f"got {descriptor.numel()}"
            )

        if not torch.isfinite(descriptor).all():
            raise ValueError(
                "NetVLAD returned invalid descriptor values"
            )

        return descriptor.cpu()

class BoQAdapter(ModelAdapter):
    """
    Adapter for Bag-of-Queries (BoQ) VPR model.
    """

    def __init__(self, model, device):
        super().__init__(
            model=model,
            device=device,
            model_name="boq_resnet50_16384"
        )

        self.transform = transforms.Compose([
            transforms.Resize(
                (384, 384),
                interpolation=InterpolationMode.BICUBIC,
                antialias=True
            ),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ])

    def preprocess(self, image: Image.Image):

        if not isinstance(image, Image.Image):
            raise TypeError("Input image must be a PIL Image")

        image = image.convert("RGB")
        tensor = self.transform(image)

        return tensor.unsqueeze(0).to(self.device)

    @torch.no_grad()
    def extract(self, image: Image.Image):

        tensor = self.preprocess(image)

        result = self.model(tensor)

        if not isinstance(result, tuple) or len(result) != 2:
            raise TypeError(
                "BoQ must return (descriptor, attention_maps)"
            )

        descriptor, attention_maps = result

        if not isinstance(descriptor, torch.Tensor):
            raise TypeError("BoQ descriptor must be a torch.Tensor")

        descriptor = descriptor.reshape(-1)

        if descriptor.numel() != 16384:
            raise ValueError(
                f"Expected 16384-dimensional descriptor, "
                f"got {descriptor.numel()}"
            )

        if not torch.isfinite(descriptor).all():
            raise ValueError(
                "BoQ returned invalid descriptor values"
            )

        return descriptor.cpu()

    
class SaladAdapter(ModelAdapter):
    """
    Adapter for SALAD with DINOv2 ViT-B/14 backbone.
    """

    def __init__(self, model, device):
        super().__init__(
            model=model,
            device=device,
            model_name="salad_dinov2"
        )

        self.transform = transforms.Compose([
            transforms.Resize(
                (322, 322),
                interpolation=InterpolationMode.BICUBIC
            ),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ])

    def preprocess(self, image: Image.Image):

        if not isinstance(image, Image.Image):
            raise TypeError("Input image must be a PIL Image")

        image = image.convert("RGB")
        tensor = self.transform(image)

        return tensor.unsqueeze(0).to(self.device)

    @torch.no_grad()
    def extract(self, image: Image.Image):

        tensor = self.preprocess(image)
        descriptor = self.model(tensor)

        if not isinstance(descriptor, torch.Tensor):
            raise TypeError("SALAD must return a torch.Tensor")

        descriptor = descriptor.reshape(-1)

        if descriptor.numel() != 8448:
            raise ValueError(
                f"Expected 8448-dimensional descriptor, "
                f"got {descriptor.numel()}"
            )

        if not torch.isfinite(descriptor).all():
            raise ValueError("SALAD returned invalid descriptor values")

        return descriptor.cpu()

class CricaVPRAdapter(ModelAdapter):
    """
    Adapter for CricaVPR with DINOv2 ViT-B/14.
    """

    def __init__(self, model, device):
        super().__init__(
            model=model,
            device=device,
            model_name="cricavpr_dinov2"
        )

        self.transform = transforms.Compose([
            transforms.Resize(
                (224, 224),
                interpolation=InterpolationMode.BICUBIC
            ),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ])

    def preprocess(self, image: Image.Image):
        if not isinstance(image, Image.Image):
            raise TypeError("Input image must be a PIL Image")

        image = image.convert("RGB")
        tensor = self.transform(image)

        return tensor.unsqueeze(0).to(self.device)

    @torch.no_grad()
    def extract(self, image: Image.Image):
        tensor = self.preprocess(image)

        descriptor = self.model(tensor)

        if not isinstance(descriptor, torch.Tensor):
            raise TypeError("CricaVPR must return a torch.Tensor")

        descriptor = descriptor.reshape(-1)

        if descriptor.numel() != 10752:
            raise ValueError(
                f"Expected 10752-dimensional descriptor, "
                f"got {descriptor.numel()}"
            )

        if not torch.isfinite(descriptor).all():
            raise ValueError("CricaVPR returned invalid descriptor values")

        return descriptor.cpu()


class MegaLocAdapter(ModelAdapter):
    """
    Adapter for MegaLoc with DINOv2.
    """

    def __init__(self, model, device):
        super().__init__(
            model=model,
            device=device,
            model_name="megaloc_dinov2"
        )

        self.transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            ),
            transforms.Resize(
                size=[322, 322],
                antialias=True
            )
        ])

    def preprocess(self, image: Image.Image):
        if not isinstance(image, Image.Image):
            raise TypeError("Input image must be a PIL Image")

        image = image.convert("RGB")
        tensor = self.transform(image)

        return tensor.unsqueeze(0).to(self.device)

    @torch.no_grad()
    def extract(self, image: Image.Image):
        tensor = self.preprocess(image)

        descriptor = self.model(tensor)

        if not isinstance(descriptor, torch.Tensor):
            raise TypeError("MegaLoc must return a torch.Tensor")

        descriptor = descriptor.reshape(-1)

        if descriptor.numel() != 8448:
            raise ValueError(
                f"Expected 8448-dimensional descriptor, "
                f"got {descriptor.numel()}"
            )

        if not torch.isfinite(descriptor).all():
            raise ValueError("MegaLoc returned invalid descriptor values")

        return descriptor.cpu()

class TransVPRAdapter(ModelAdapter):
    """
    Adapter for TransVPR with Pitts30k pretrained weights.
    Uses the global descriptor produced by the official POOL module.
    """

    def __init__(self, model, device):
        super().__init__(
            model=model,
            device=device,
            model_name="transvpr_pitts30k"
        )

        self.transform = transforms.Compose([
            transforms.Resize(
                (480, 640),
                interpolation=InterpolationMode.BILINEAR
            ),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ])

    def preprocess(self, image):
        if not isinstance(image, Image.Image):
            raise TypeError("Input must be a PIL Image")

        image = image.convert("RGB")
        tensor = self.transform(image)
        return tensor.unsqueeze(0).to(self.device)

    @torch.no_grad()
    def extract(self, image):
        tensor = self.preprocess(image)

        features = self.model(tensor)
        descriptor, _ = self.model.pool(features)

        if not isinstance(descriptor, torch.Tensor):
            raise TypeError("TransVPR must return a torch.Tensor descriptor")

        descriptor = descriptor.reshape(-1)

        if descriptor.numel() != 256:
            raise ValueError(
                f"Expected 256-dimensional descriptor, "
                f"got {descriptor.numel()}"
            )

        if not torch.isfinite(descriptor).all():
            raise ValueError("TransVPR descriptor contains NaN or Inf")

        return descriptor.cpu()
