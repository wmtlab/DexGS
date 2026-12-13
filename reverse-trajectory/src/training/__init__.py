"""Training-side utilities: run configuration and logging.

Intentionally torch-free at import time so ``scripts/train.py`` can parse
``--device-id`` and export ``CUDA_VISIBLE_DEVICES`` before CUDA is initialised.
"""

from .config import Config, EnvConfig, TensorboardConfig, WandbConfig, apply_device_selection
from .logger import Logger

__all__ = [
    "Config",
    "EnvConfig",
    "TensorboardConfig",
    "WandbConfig",
    "Logger",
    "apply_device_selection",
]
