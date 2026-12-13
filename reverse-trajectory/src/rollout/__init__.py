"""Rollout data collection for the reverse (retreat-from-grasp) policy.

``config`` is strictly torch-free at import time so ``scripts/collect.py`` can
parse CLI flags and export ``CUDA_VISIBLE_DEVICES`` before importing torch.
"""

from .config import CollectConfig, EpisodeSpec, expand_episode_specs

__all__ = ["CollectConfig", "EpisodeSpec", "expand_episode_specs"]
