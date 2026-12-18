
import torch
from PIL import Image

from src.model_manager import ModelManager


def test_netvlad_adapter():
    print("Initializing ModelManager...")

    manager = ModelManager()

    print("\nAvailable models:")
    print(manager.list_available_models())

    # Проверяем наличие NetVLAD
    assert "netvlad_vgg16_pitts30k" in manager.list_available_models()

    print("\nLoading NetVLAD through ModelManager...")

    adapter = manager.load_model(
        "netvlad_vgg16_pitts30k"
    )

    print("\nRegistered models:")
    print(manager.list_models())

    # Проверяем тип адаптера
    assert type(adapter).__name__ == "NetVLADAdapter"

    print("\nTesting descriptor extraction...")

    image = Image.open(
        "data/temporary/database/image_0.jpg"
    ).convert("RGB")

    descriptor = adapter.extract(image)

    # Проверяем размерность
    assert descriptor.shape == (4096,)

    # Проверяем конечность значений
    assert torch.isfinite(descriptor).all()

    # Проверяем L2-нормализацию
    assert torch.isclose(
        descriptor.norm(),
        torch.tensor(1.0),
        atol=1e-4
    )

    print("Adapter:", type(adapter).__name__)
    print("Descriptor shape:", descriptor.shape)
    print("Finite:", torch.isfinite(descriptor).all().item())
    print("Norm:", descriptor.norm().item())
    print("NetVLAD adapter test passed!")


if __name__ == "__main__":
    test_netvlad_adapter()
