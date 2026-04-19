from __future__ import annotations

import random
import numpy as np
import torch


def set_global_seed(seed: int) -> None:
    """Set global RNG seeds for reproducible baseline runs."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(device: str) -> str:
    """Resolve runtime device, falling back to CPU when CUDA is unavailable."""
    if device.startswith("cuda") and not torch.cuda.is_available():
        return "cpu"
    return device
