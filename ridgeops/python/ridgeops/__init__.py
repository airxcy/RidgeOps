"""On-device linear DCF and ridge regression on PyTorch tensors."""

from .dcf import LinearDCF, Localization
from .device import resolve_device
from .patches import extract_bgr_patches
from .ridge import ridge_fit, rolling_ridge

__all__ = [
    "LinearDCF", "Localization", "extract_bgr_patches", "resolve_device",
    "ridge_fit", "rolling_ridge",
]
