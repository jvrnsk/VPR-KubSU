
from typing import Dict, Optional

import torch

from src.config import PROJECT_ROOT
from src.mixvpr_model import MixVPRNetwork
from src.netvlad_model import NetVLADNetwork

from src.model_adapters import (
    ModelAdapter,
    CosPlaceAdapter,
    EigenPlacesAdapter,
    MixVPRAdapter,
    NetVLADAdapter,
    BoQAdapter,
    SaladAdapter,
    CricaVPRAdapter,
    MegaLocAdapter,
    TransVPRAdapter
)


class ModelManager:
    """
    Управление загрузкой и регистрацией VPR-моделей.
    """

    def __init__(self, device: Optional[str] = None):

        self.device = device or (
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        self.models: Dict[str, ModelAdapter] = {}

        self.model_loaders = {
            "cosplace_resnet18": self.load_cosplace,
            "eigenplaces_resnet18": self.load_eigenplaces,
            "mixvpr_resnet50_512": self.load_mixvpr,
            "netvlad_vgg16_pitts30k": self.load_netvlad,
            "boq_resnet50_16384": self.load_boq,
            "salad_dinov2": self.load_salad,
            "cricavpr_dinov2": self.load_cricavpr,
            "megaloc_dinov2": self.load_megaloc,
            "transvpr_pitts30k": self.load_transvpr
        }

        print(f"ModelManager initialized on: {self.device}")

    def register_model(self, name: str, adapter: ModelAdapter):

        if name in self.models:
            raise ValueError(
                f"Model '{name}' already registered"
            )

        if not isinstance(adapter, ModelAdapter):
            raise TypeError(
                "Registered object must be a ModelAdapter"
            )

        if adapter.model_name != name:
            raise ValueError(
                f"Adapter name mismatch: expected '{name}', "
                f"got '{adapter.model_name}'"
            )

        self.models[name] = adapter

        print(f"Model registered: {name}")

    def load_cosplace(self):

        print("Loading CosPlace...")

        model = torch.hub.load(
            "gmberton/CosPlace",
            "get_trained_model",
            backbone="ResNet18",
            fc_output_dim=512,
            trust_repo=True
        )

        adapter = CosPlaceAdapter(
            model=model,
            device=self.device
        )

        self.register_model(
            "cosplace_resnet18",
            adapter
        )

        return adapter

    def load_eigenplaces(self):

        print("Loading EigenPlaces...")

        torch.hub.load(
            "gmberton/cosplace",
            "get_trained_model",
            backbone="ResNet18",
            fc_output_dim=512,
            trust_repo=True
        )

        model = torch.hub.load(
            "gmberton/EigenPlaces",
            "get_trained_model",
            backbone="ResNet18",
            fc_output_dim=512,
            trust_repo=True
        )

        adapter = EigenPlacesAdapter(
            model=model,
            device=self.device
        )

        self.register_model(
            "eigenplaces_resnet18",
            adapter
        )

        return adapter

    def load_mixvpr(self):

        print("Loading MixVPR...")

        checkpoint_path = (
            PROJECT_ROOT
            / "models"
            / "mixvpr"
            / "resnet50_MixVPR_512_channels(256)_rows(2).ckpt"
        )

        if not checkpoint_path.exists():
            raise FileNotFoundError(
                f"MixVPR checkpoint not found: {checkpoint_path}"
            )

        print(f"Checkpoint: {checkpoint_path}")

        model = MixVPRNetwork()

        state_dict = torch.load(
            checkpoint_path,
            map_location="cpu",
            weights_only=True
        )

        model.load_state_dict(
            state_dict,
            strict=True
        )

        print("MixVPR checkpoint loaded successfully.")

        adapter = MixVPRAdapter(
            model=model,
            device=self.device
        )

        self.register_model(
            "mixvpr_resnet50_512",
            adapter
        )

        return adapter

    def load_netvlad(self):
        """
        Загрузка NetVLAD с предобученными весами Pitts30K.
        """

        print("Loading NetVLAD...")

        checkpoint_path = (
            PROJECT_ROOT
            / "models"
            / "netvlad"
            / "Pitts30K_struct.mat"
        )

        if not checkpoint_path.exists():
            raise FileNotFoundError(
                f"NetVLAD checkpoint not found: {checkpoint_path}"
            )

        print(f"Checkpoint: {checkpoint_path}")

        model = NetVLADNetwork(
            checkpoint_path=checkpoint_path
        )

        adapter = NetVLADAdapter(
            model=model,
            device=self.device
        )

        self.register_model(
            "netvlad_vgg16_pitts30k",
            adapter
        )

        return adapter

    def load_boq(self):
        """
        Загрузка BoQ ResNet50 с предобученными весами.
        """

        print("Loading BoQ ResNet50...")

        model = torch.hub.load(
            "amaralibey/bag-of-queries",
            "get_trained_boq",
            backbone_name="resnet50",
            output_dim=16384,
            trust_repo=True
        )

        adapter = BoQAdapter(
            model=model,
            device=self.device
        )

        self.register_model(
            "boq_resnet50_16384",
            adapter
        )

        return adapter

    def load_salad(self):
        """
        Load SALAD with pretrained DINOv2 ViT-B/14 weights.
        """

        print("Loading SALAD DINOv2...")

        model = torch.hub.load(
            "serizba/salad",
            "dinov2_salad",
            trust_repo=True
        )

        adapter = SaladAdapter(
            model=model,
            device=self.device
        )

        self.register_model(
            "salad_dinov2",
            adapter
        )

        return adapter

    def load_cricavpr(self):
        """
        Load CricaVPR with pretrained DINOv2 ViT-B/14 weights.
        """
        print("Loading CricaVPR DINOv2...")

        model = torch.hub.load(
            "Lu-Feng/CricaVPR",
            "trained_model",
            trust_repo=True
        )

        adapter = CricaVPRAdapter(
            model=model,
            device=self.device
        )

        self.register_model("cricavpr_dinov2", adapter)

        return adapter

    def load_megaloc(self):
        """
        Load MegaLoc with pretrained DINOv2 weights.
        """
        print("Loading MegaLoc DINOv2...")

        model = torch.hub.load(
            "gmberton/MegaLoc",
            "get_trained_model",
            trust_repo=True
        )

        adapter = MegaLocAdapter(
            model=model,
            device=self.device
        )

        self.register_model("megaloc_dinov2", adapter)

        return adapter

    def load_transvpr(self):
        """
        Load TransVPR with pretrained Pitts30k weights.
        """

        import sys

        print("Loading TransVPR Pitts30k...")

        transvpr_dir = PROJECT_ROOT / "models" / "transvpr"
        checkpoint_path = transvpr_dir / "TransVPR_Pitts30k.pth"

        if not checkpoint_path.exists():
            raise FileNotFoundError(
                f"TransVPR checkpoint not found: {checkpoint_path}"
            )

        if str(transvpr_dir) not in sys.path:
            sys.path.insert(0, str(transvpr_dir))

        from feature_extractor import Extractor_base
        from blocks import POOL

        model = Extractor_base()
        model.add_module("pool", POOL(model.embedding_dim))

        state_dict = torch.load(
            checkpoint_path,
            map_location="cpu",
            weights_only=True
        )

        model.load_state_dict(state_dict, strict=True)

        print("TransVPR checkpoint loaded successfully.")

        adapter = TransVPRAdapter(
            model=model,
            device=self.device
        )

        self.register_model(
            "transvpr_pitts30k",
            adapter
        )

        return adapter

    def load_model(self, name: str):

        if name in self.models:
            return self.models[name]

        if name not in self.model_loaders:
            raise ValueError(
                f"Unknown model: {name}. "
                f"Available models: {list(self.model_loaders.keys())}"
            )

        return self.model_loaders[name]()
        

    def get_model(self, name: str):

        if name not in self.models:
            raise KeyError(
                f"Model '{name}' not found"
            )

        return self.models[name]

    def list_models(self):

        return list(self.models.keys())

    def list_available_models(self):

        return list(self.model_loaders.keys())

    def is_registered(self, name: str) -> bool:

        return name in self.models

    def get_device(self):

        return self.device


if __name__ == "__main__":

    manager = ModelManager()

    adapter = manager.load_model("mixvpr_resnet50_512")

    print("Registered models:", manager.list_models())
    print("Adapter:", type(adapter).__name__)
