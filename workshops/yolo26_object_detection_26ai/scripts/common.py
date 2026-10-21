"""Small helpers shared by the workshop scripts."""
from __future__ import annotations

import torch

# Fixed BGR colours (OpenCV order!) so class colours are the same in every script.
# mask = green, no_mask = red; further classes cycle through the rest.
PALETTE_BGR = [(0, 200, 0), (0, 0, 230), (230, 160, 0), (0, 200, 230), (200, 0, 200), (200, 200, 0)]


def pick_device(requested: str = "auto") -> str:
    """'auto' -> CUDA GPU 0, else Apple MPS, else CPU. Anything else is passed through."""
    if requested != "auto":
        return requested
    if torch.cuda.is_available():
        return "0"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"
