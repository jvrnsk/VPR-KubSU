
from typing import List, Tuple

import torch
import torch.nn.functional as F

from src.config import DEVICE, TOP_K


class ImageRetriever:
    """
    Поиск наиболее похожих изображений по дескрипторам.
    """

    def __init__(self, database_descriptors: torch.Tensor,
                 device=DEVICE):

        self.device = device

        self.database_descriptors = F.normalize(
            database_descriptors.to(device),
            p=2,
            dim=1
        )

    def search(self, query_descriptor: torch.Tensor,
               top_k: int = TOP_K) -> List[Tuple[int, float]]:
        """
        Поиск top-k наиболее похожих изображений.
        """

        query_descriptor = query_descriptor.to(self.device)

        query_descriptor = F.normalize(
            query_descriptor.reshape(1, -1),
            p=2,
            dim=1
        )

        similarities = torch.mm(
            query_descriptor,
            self.database_descriptors.T
        ).squeeze(0)

        k = min(top_k, len(similarities))

        scores, indices = torch.topk(
            similarities,
            k=k
        )

        return [
            (int(index), float(score))
            for index, score in zip(indices, scores)
        ]

    def search_batch(
        self,
        query_descriptors: torch.Tensor,
        top_k: int = TOP_K
    ):
        """
        Поиск похожих изображений для нескольких запросов.
        """

        query_descriptors = F.normalize(
            query_descriptors.to(self.device),
            p=2,
            dim=1
        )

        similarities = torch.mm(
            query_descriptors,
            self.database_descriptors.T
        )

        k = min(top_k, self.database_descriptors.shape[0])

        scores, indices = torch.topk(
            similarities,
            k=k,
            dim=1
        )

        results = []

        for query_scores, query_indices in zip(scores, indices):

            query_results = [
                (int(index), float(score))
                for index, score in zip(
                    query_indices,
                    query_scores
                )
            ]

            results.append(query_results)

        return results
