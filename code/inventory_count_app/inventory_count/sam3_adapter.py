from __future__ import annotations

from typing import Protocol

import numpy as np


class SAM3AdapterProtocol(Protocol):
    def segment_box(self, image: np.ndarray, bbox: tuple[int, int, int, int], label: str) -> np.ndarray | None:
        ...


class MissingSAM3Adapter:
    def segment_box(self, image: np.ndarray, bbox: tuple[int, int, int, int], label: str) -> np.ndarray | None:
        return None


ADAPTER_CONTRACT = "SAM3Adapter.segment_box(image: np.ndarray, bbox: tuple[int,int,int,int], label: str) -> np.ndarray | None"
