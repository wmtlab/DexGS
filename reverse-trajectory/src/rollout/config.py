"""Torch-free collection configuration, episode specs and grasp selection."""

from __future__ import annotations

import re
import time
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path

from ..training.config import apply_device_selection


@dataclass(frozen=True)
class EpisodeSpec:
    """One rollout: a DexGraspNet row (object code + row index) and a rollout index."""

    code: str
    grasp_idx: int
    rollout: int
    scale: float = 0.0

    @property
    def group(self) -> str:
        return f"{self.code}/g{self.grasp_idx:04d}/r{self.rollout:02d}"


@dataclass
class CollectConfig:
    """CLI configuration for reverse-trajectory rollout collection."""

    checkpoint: str = ""
    """Policy checkpoint written by scripts/train.py."""
    output_dir: str = "datasets"
    """Directory receiving the output HDF5 file(s)."""
    objects: str = "all"
    """Object codes: 'all', comma-separated codes, or comma-separated regexes."""
    grasp_start: int = 0
    """First grasp index per object (inclusive)."""
    grasp_end: int | None = None
    """Last grasp index per object (exclusive); None means to the end."""
    rollouts: int = 1
    """Independent reverse rollouts per grasp."""
    seed: int = 0
    """Base seed; batch i uses seed + i for deterministic scene/goal sampling."""
    num_envs: int = 256
    """Parallel environments per batch (can pack multiple objects together)."""
    device_id: str = "0"
    """Comma-separated GPU ids to expose via CUDA_VISIBLE_DEVICES."""
    deterministic: bool = True
    """Use policy mean instead of sampling."""
    max_steps: int = 200
    """Step cap per episode; must match the environment time limit."""
    compression_level: int = 9
    """zstd compression level for HDF5 datasets (1 fast, 19 smallest)."""
    shard_size: int = 0
    """Episodes per shard file; 0 writes one file per object."""
    data_path: str | None = None
    """Grasp .pt file; None uses the bundled demo dataset."""
    obj_dir: str | None = None
    """Object mesh directory; None uses the bundled demo meshes."""
    control_mode: str = "pd_joint_delta_root_vel"
    """Finger control paired with the free-root velocity controller."""
    root_lin_limit: float | None = 0.08
    """Optional L2 cap on root linear velocity (m/s); None keeps controller default."""
    root_ang_limit: float | None = 0.25
    """Optional L2 cap on root angular velocity (rad/s); None keeps controller default."""
    limit_until_first_goal: bool = True
    """Apply root_*_limit only before reaching the first waypoint (smoothly releasing over 10 steps after)."""
    filter_online: bool = True
    """Drop unsafe/off-goal episodes and trim frames with ||p|| > max_dist before writing."""
    max_force: float = 10.0
    """Maximum allowed per-link contact/self-collision force (N) when filter_online=True."""
    max_dist: float = 1.0
    """Maximum allowed hand-to-object displacement (m) per frame when filter_online=True."""

    _timestamp: str = field(default="", init=False, repr=False)

    def __post_init__(self) -> None:
        if not self.checkpoint:
            raise ValueError("--checkpoint is required.")
        if self.rollouts < 1:
            raise ValueError(f"--rollouts must be >= 1, got {self.rollouts}.")
        if self.num_envs < 1:
            raise ValueError(f"--num-envs must be >= 1, got {self.num_envs}.")
        if self.grasp_start < 0:
            raise ValueError(f"--grasp-start must be >= 0, got {self.grasp_start}.")
        if self.grasp_end is not None and self.grasp_end <= self.grasp_start:
            raise ValueError(f"empty grasp slice: start={self.grasp_start} end={self.grasp_end}.")
        if self.shard_size < 0:
            raise ValueError(f"--shard-size must be >= 0, got {self.shard_size}.")
        if self.root_lin_limit is not None and self.root_lin_limit <= 0:
            raise ValueError(f"--root-lin-limit must be > 0, got {self.root_lin_limit}.")
        if self.root_ang_limit is not None and self.root_ang_limit <= 0:
            raise ValueError(f"--root-ang-limit must be > 0, got {self.root_ang_limit}.")
        self._timestamp = time.strftime("%Y%m%d-%H%M%S")
        apply_device_selection(self.device_id)

    def run_stem(self) -> str:
        end = "end" if self.grasp_end is None else str(self.grasp_end)
        return f"g{self.grasp_start}-{end}_roll{self.rollouts}_n{self.num_envs}_s{self.seed}_{self._timestamp}"

    def output_path(self, name: str) -> Path:
        return Path(self.output_dir) / f"{name}_{self.run_stem()}.h5"


def expand_episode_specs(cfg: CollectConfig, grasp_table: Mapping[str, Mapping]) -> list[EpisodeSpec]:
    """Resolve ``cfg.objects`` and expand grasp slices into an ordered spec list."""
    all_codes = list(grasp_table)
    raw = cfg.objects.strip()
    if raw == "all":
        selected_codes = all_codes
    else:
        known = set(all_codes)
        tokens = [tok.strip() for tok in raw.split(",") if tok.strip()]
        if not tokens:
            raise KeyError("empty --objects selector")
        selected_codes: list[str] = []
        seen: set[str] = set()
        for token in tokens:
            matches = [token] if token in known else [c for c in all_codes if re.search(token, c)]
            if not matches:
                raise KeyError(f"no object code matches {token!r}")
            for code in matches:
                if code not in seen:
                    seen.add(code)
                    selected_codes.append(code)

    specs: list[EpisodeSpec] = []
    skipped = 0
    for code in selected_codes:
        entry = grasp_table[code]
        num_grasps = int(len(entry["qpos"]))
        end = num_grasps if cfg.grasp_end is None else min(cfg.grasp_end, num_grasps)
        if cfg.grasp_start >= end:
            skipped += 1
            continue
        scales = entry["scale"]
        for grasp_idx in range(cfg.grasp_start, end):
            scale = float(scales[grasp_idx])
            for rollout in range(cfg.rollouts):
                specs.append(EpisodeSpec(code=code, grasp_idx=grasp_idx, rollout=rollout, scale=scale))
    if skipped:
        print(f"note: skipped {skipped} object(s) with <= {cfg.grasp_start} grasp(s).", flush=True)
    return specs
