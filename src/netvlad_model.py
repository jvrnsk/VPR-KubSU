
from pathlib import Path
import gc

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from PIL import Image
from scipy.io import loadmat
from torchvision.models import vgg16


class NetVLADLayer(nn.Module):
    """
    NetVLAD aggregation layer.
    """

    def __init__(self, input_dim=512, num_clusters=64):
        super().__init__()

        self.input_dim = input_dim
        self.num_clusters = num_clusters

        self.score_proj = nn.Conv1d(
            input_dim,
            num_clusters,
            kernel_size=1,
            bias=False
        )

        self.centers = nn.Parameter(
            torch.empty(input_dim, num_clusters)
        )

        self.output_dim = input_dim * num_clusters

    def forward(self, x):
        batch_size = x.size(0)

        scores = self.score_proj(x)
        scores = F.softmax(scores, dim=1)

        differences = (
            x.unsqueeze(2)
            - self.centers.unsqueeze(0).unsqueeze(-1)
        )

        descriptors = (
            scores.unsqueeze(1) * differences
        ).sum(dim=-1)

        # Intra-normalization
        descriptors = F.normalize(descriptors, dim=1)

        # Flatten
        descriptors = descriptors.reshape(batch_size, -1)

        # L2 normalization
        descriptors = F.normalize(descriptors, dim=1)

        return descriptors


class NetVLADNetwork(nn.Module):
    """
    Pretrained VGG16-NetVLAD model.

    Checkpoint:
        VGG16-NetVLAD-Pitts30K

    Output dimension:
        4096
    """

    def __init__(self, checkpoint_path):
        super().__init__()

        self.checkpoint_path = Path(checkpoint_path)

        if not self.checkpoint_path.exists():
            raise FileNotFoundError(
                f"NetVLAD checkpoint not found: "
                f"{self.checkpoint_path}"
            )

        print("Initializing NetVLAD...")
        print("Building VGG16 backbone...")

        # VGG16 without classification head.
        # Remove the final ReLU and MaxPool layers.
        backbone = vgg16(weights=None).features

        self.backbone = nn.Sequential(
            *list(backbone.children())[:-2]
        )

        # NetVLAD aggregation
        self.netvlad = NetVLADLayer(
            input_dim=512,
            num_clusters=64
        )

        # Whitening layer
        self.whiten = nn.Linear(
            self.netvlad.output_dim,
            4096
        )

        # ImageNet preprocessing is NOT used here.
        self.register_buffer(
            "image_mean",
            torch.zeros(1, 3, 1, 1)
        )

        self._load_checkpoint()

        self.output_dim = 4096

        print("NetVLAD initialized successfully.")

    def _load_checkpoint(self):
        print("Loading MATLAB checkpoint...")
        print(f"Checkpoint: {self.checkpoint_path}")

        mat = loadmat(
            self.checkpoint_path,
            struct_as_record=False,
            squeeze_me=True
        )

        try:
            if "net" not in mat:
                raise ValueError(
                    "Checkpoint does not contain 'net'."
                )

            net = mat["net"]
            layers = np.atleast_1d(net.layers)

            if len(layers) < 34:
                raise ValueError(
                    f"Unexpected checkpoint structure: "
                    f"{len(layers)} layers."
                )

            print("Loading VGG16 weights...")

            # Load convolutional weights.
            for layer, mat_layer in zip(
                self.backbone.children(),
                layers
            ):
                if isinstance(layer, nn.Conv2d):
                    weights = mat_layer.weights

                    weight = np.asarray(weights[0])
                    bias = np.asarray(weights[1])

                    # MATLAB: H x W x IN x OUT
                    # PyTorch: OUT x IN x H x W
                    weight = weight.transpose(
                        3, 2, 0, 1
                    )

                    weight = torch.from_numpy(
                        np.ascontiguousarray(weight)
                    ).float()

                    bias = torch.from_numpy(
                        np.ascontiguousarray(bias)
                    ).float()

                    if weight.shape != layer.weight.shape:
                        raise ValueError(
                            "VGG16 weight shape mismatch: "
                            f"{weight.shape} vs "
                            f"{layer.weight.shape}"
                        )

                    layer.weight = nn.Parameter(weight)
                    layer.bias = nn.Parameter(bias)

            print("Loading NetVLAD weights...")

            # Layer 30 contains NetVLAD parameters.
            netvlad_weights = layers[30].weights

            score_weights = np.asarray(
                netvlad_weights[0]
            )

            center_weights = -np.asarray(
                netvlad_weights[1]
            )

            # K x D x 1
            score_weights = score_weights.T[:, :, None]

            score_weights = torch.from_numpy(
                np.ascontiguousarray(score_weights)
            ).float()

            center_weights = torch.from_numpy(
                np.ascontiguousarray(center_weights)
            ).float()

            if score_weights.shape != self.netvlad.score_proj.weight.shape:
                raise ValueError(
                    "NetVLAD score weight shape mismatch."
                )

            if center_weights.shape != self.netvlad.centers.shape:
                raise ValueError(
                    "NetVLAD centers shape mismatch."
                )

            self.netvlad.score_proj.weight = nn.Parameter(
                score_weights
            )

            self.netvlad.centers = nn.Parameter(
                center_weights
            )

            print("Loading whitening weights...")

            # Layer 33 contains whitening parameters.
            whitening_weights = layers[33].weights

            weight = np.asarray(
                whitening_weights[0]
            ).squeeze().T

            bias = np.asarray(
                whitening_weights[1]
            ).squeeze()

            weight = torch.from_numpy(
                np.ascontiguousarray(weight)
            ).float()

            bias = torch.from_numpy(
                np.ascontiguousarray(bias)
            ).float()

            if weight.shape != self.whiten.weight.shape:
                raise ValueError(
                    "Whitening weight shape mismatch: "
                    f"{weight.shape} vs "
                    f"{self.whiten.weight.shape}"
                )

            self.whiten.weight = nn.Parameter(weight)
            self.whiten.bias = nn.Parameter(bias)

            # Original image normalization mean.
            mean = np.asarray(
                net.meta.normalization.averageImage[0, 0],
                dtype=np.float32
            )

            if mean.shape != (3,):
                raise ValueError(
                    f"Unexpected image mean shape: {mean.shape}"
                )

            self.image_mean.copy_(
                torch.from_numpy(mean).view(1, 3, 1, 1)
            )

            print("All checkpoint weights loaded.")

        finally:
            del mat
            gc.collect()

    @staticmethod
    def preprocess_image(image, resize_max=1024):
        """
        HLoc-compatible image preprocessing.

        Input:
            PIL RGB image

        Output:
            Tensor [1, 3, H, W], values in [0, 1]
        """

        if not isinstance(image, Image.Image):
            raise TypeError(
                "Expected a PIL.Image.Image object."
            )

        image = image.convert("RGB")

        image_array = np.asarray(image)

        height, width = image_array.shape[:2]

        max_dimension = max(height, width)

        if max_dimension > resize_max:
            scale = resize_max / max_dimension

            new_width = int(round(width * scale))
            new_height = int(round(height * scale))

            image_array = cv2.resize(
                image_array,
                (new_width, new_height),
                interpolation=cv2.INTER_AREA
            )

        image_array = image_array.astype(np.float32) / 255.0

        image_array = image_array.transpose(2, 0, 1)

        image_tensor = torch.from_numpy(
            np.ascontiguousarray(image_array)
        )

        return image_tensor.unsqueeze(0)

    def forward(self, image):
        """
        Extract global image descriptors.

        Input:
            [B, 3, H, W], RGB values in [0, 1]

        Output:
            [B, 4096]
        """

        if image.ndim != 4:
            raise ValueError(
                "Expected input shape [B, 3, H, W]."
            )

        if image.shape[1] != 3:
            raise ValueError(
                "Expected RGB images with 3 channels."
            )

        if not torch.isfinite(image).all():
            raise ValueError(
                "Input image contains non-finite values."
            )

        # Convert [0, 1] to [0, 255].
        image = torch.clamp(
            image * 255.0,
            min=0.0,
            max=255.0
        )

        # Subtract checkpoint-specific RGB mean.
        image = image - self.image_mean

        # VGG16 feature extraction.
        features = self.backbone(image)

        batch_size, channels, height, width = features.shape

        features = features.reshape(
            batch_size,
            channels,
            height * width
        )

        # Pre-normalization.
        features = F.normalize(
            features,
            p=2,
            dim=1
        )

        # NetVLAD aggregation.
        descriptors = self.netvlad(features)

        # Whitening.
        descriptors = self.whiten(descriptors)

        # Final L2 normalization.
        descriptors = F.normalize(
            descriptors,
            p=2,
            dim=1
        )

        return descriptors
