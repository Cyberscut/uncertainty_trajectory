from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import Dataset

from .synthetic_degradation import DEGRADATION_TYPES


TYPE_TO_INDEX = {name: index for index, name in enumerate(DEGRADATION_TYPES)}


class VariantQualityDataset(Dataset):
    def __init__(
        self,
        path,
        mean: np.ndarray | None = None,
        std: np.ndarray | None = None,
    ) -> None:
        data = np.load(path, allow_pickle=False)
        self.inputs = data["inputs"].astype(np.float32)
        self.severity = data["severity"].astype(np.int64)
        self.branch_mask = data["branch_mask"].astype(np.float32)
        self.type_index = np.asarray(
            [TYPE_TO_INDEX[str(value)] for value in data["degradation_type"]],
            dtype=np.int64,
        )
        if mean is None:
            mean = self.inputs.reshape(-1, self.inputs.shape[-1]).mean(axis=0)
        if std is None:
            std = self.inputs.reshape(-1, self.inputs.shape[-1]).std(axis=0)
        self.mean = mean.astype(np.float32)
        self.std = np.maximum(std, 1e-5).astype(np.float32)
        self.inputs = (self.inputs - self.mean) / self.std

    def __len__(self) -> int:
        return len(self.inputs)

    def __getitem__(self, index: int):
        return (
            torch.from_numpy(self.inputs[index]),
            torch.from_numpy(self.severity[index]),
            torch.from_numpy(self.branch_mask[index]),
            torch.tensor(self.type_index[index], dtype=torch.long),
        )
