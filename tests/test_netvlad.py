
from pathlib import Path

import torch
from PIL import Image

from src.netvlad_model import NetVLADNetwork


def test_netvlad():
    print("Creating NetVLAD model...")

    model = NetVLADNetwork(
        Path("models/netvlad/Pitts30K_struct.mat")
    )

    model.eval()

    print("Loading test image...")

    image = Image.open(
        "data/temporary/database/image_0.jpg"
    ).convert("RGB")

    tensor = model.preprocess_image(image)

    print("Input shape:", tensor.shape)
    print("Starting extraction...")

    with torch.inference_mode():
        descriptor = model(tensor)

    # Проверяем размерность дескриптора
    assert descriptor.shape == (1, 4096)

    # Проверяем конечность значений
    assert torch.isfinite(descriptor).all()

    # Проверяем L2-нормализацию
    norms = descriptor.norm(dim=1)

    assert torch.allclose(
        norms,
        torch.ones(1),
        atol=1e-4
    )

    print("Descriptor shape:", descriptor.shape)
    print("Finite:", torch.isfinite(descriptor).all().item())
    print("Norm:", norms.tolist())
    print("NetVLAD test passed!")


if __name__ == "__main__":
    test_netvlad()
