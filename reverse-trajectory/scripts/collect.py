#!/usr/bin/env python
"""Collect reverse-policy rollout trajectories into zstd-compressed HDF5.

Every episode starts exactly on a DexGraspNet row (one object scale + one grasp),
runs the reverse policy, and streams finished episodes into:

    <output_dir>/<object_code>_<stem>.h5        (default, --shard-size 0)
    <output_dir>/shard_0000_<stem>.h5           (when --shard-size > 0)

Also exposes a ``plan`` sub-mode used by ``scripts/collect_dgn.sh`` to audit
resumable chunks and pack remaining objects into grasp-balanced workers.

Import order is load-bearing: ``--device-id`` exports ``CUDA_VISIBLE_DEVICES``
inside ``CollectConfig.__post_init__``, so CLI parsing must run before ``torch``
is imported.

Examples
--------
python scripts/collect.py --checkpoint runs/<run>/ckpt/ckpt.pt --objects core-bottle-d1792e --grasp-start 0 --grasp-end 10 --rollouts 4
python scripts/collect.py --checkpoint runs/<run>/ckpt/ckpt.pt --objects all --rollouts 1 --num-envs 1024 --shard-size 5000 --device-id 0
"""

# fmt: off
from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import tyro

from src.rollout.config import CollectConfig, expand_episode_specs


@dataclass
class PlanConfig:
    """Emit resumable chunk/worker schedule (TSV) for ``scripts/collect_dgn.sh``."""

    data_path: str
    """Grasp .pt table path."""
    out_root: str = "datasets"
    """Root output directory for per-chunk folders."""
    start: int = 0
    """Start object index (inclusive)."""
    end: int = 100
    """End object index (exclusive, clamped to dataset length)."""
    num_envs: int = 4096
    """Parallel environments per scene."""
    scenes_per_worker: int = 2
    """Maximum scenes packed into one worker process."""
    split: bool = False
    """Split [start, end) into folders of ``split_size`` objects each."""
    split_size: int = 100
    """Objects per folder when ``--split`` is set."""

    def __post_init__(self) -> None:
        if self.start < 0:
            raise ValueError(f"--start must be >= 0, got {self.start}.")
        if self.split_size < 1:
            raise ValueError(f"--split-size must be >= 1, got {self.split_size}.")
        if self.num_envs < 1 or self.scenes_per_worker < 1:
            raise ValueError("--num-envs and --scenes-per-worker must be >= 1.")


def run_plan(cfg: PlanConfig) -> None:
    """Audit existing .h5 files and print a chunk/worker TSV plan to stdout."""
    import h5py
    import hdf5plugin  # noqa: F401
    import torch

    table = torch.load(cfg.data_path, map_location="cpu", weights_only=False)
    all_codes = list(table.keys())
    total = len(all_codes)
    end = min(cfg.end, total)
    if cfg.start >= end:
        print(f"EMPTY\t{total}\t{cfg.start}\t{end}")
        return

    chunks = (
        [(s, min(s + cfg.split_size, end)) for s in range(cfg.start, end, cfg.split_size)]
        if cfg.split
        else [(cfg.start, end)]
    )
    out_root = Path(cfg.out_root)
    cap = cfg.num_envs * cfg.scenes_per_worker

    for idx, (c_start, c_end) in enumerate(chunks, 1):
        out_dir = out_root / f"{c_start:04d}_{c_end - 1:04d}"
        target = all_codes[c_start:c_end]

        done: set[str] = set()
        if out_dir.exists():
            for fpath in sorted(out_dir.glob("*.h5")):
                ok = False
                code: str | None = None
                try:
                    with h5py.File(fpath, "r") as f:
                        if "data" in f and "object_code" in f["data"] and "lengths" in f["data"] and len(f["data"]["lengths"]) > 0:
                            raw_code = f["data"]["object_code"][0]
                            code = raw_code.decode() if isinstance(raw_code, (bytes, bytearray)) else str(raw_code)
                            ok = bool(f.attrs.get("complete", False))
                except (OSError, KeyError):
                    ok = False
                if ok and code is not None:
                    done.add(code)
                else:
                    print(f"Removing incomplete file: {out_dir / fpath.name}", file=sys.stderr)
                    fpath.unlink()

        rem = [c for c in target if c not in done]
        if done and rem:
            print(
                f"Resuming {out_dir}: {len(done)}/{len(target)} objects already complete, {len(rem)} remaining.",
                file=sys.stderr,
            )

        workers: list[tuple[list[str], int]] = []
        cur_objs: list[str] = []
        cur_g = 0
        for code in rem:
            g = int(len(table[code]["qpos"]))
            if cur_objs and cur_g + g > cap:
                workers.append((cur_objs, cur_g))
                cur_objs, cur_g = [], 0
            cur_objs.append(code)
            cur_g += g
        if cur_objs:
            workers.append((cur_objs, cur_g))

        print(f"CHUNK\t{idx}\t{len(chunks)}\t{c_start}\t{c_end}\t{total}\t{out_dir}\t{len(rem)}\t{len(workers)}")
        for w_idx, (objs, g) in enumerate(workers, 1):
            print(f"WORKER\t{w_idx}\t{len(workers)}\t{len(objs)}\t{g}\t{','.join(objs)}")


def run_collect(cfg: CollectConfig) -> None:
    """Load grasp table once, expand episode specs, and run batched collection."""
    import torch

    from src.rollout.runner import collect
    from src.tasks.reverse_grasp import DEFAULT_DATA_PATH

    table = torch.load(cfg.data_path or DEFAULT_DATA_PATH, map_location="cpu", weights_only=False)
    specs = expand_episode_specs(cfg, table)
    print(f"device        : {cfg.device_id} ({torch.cuda.device_count()} visible)")
    print(f"checkpoint    : {cfg.checkpoint}")
    print(f"episodes      : {len(specs)} over {len({s.code for s in specs})} object(s)")
    print(f"num_envs      : {cfg.num_envs}")
    print(f"output        : {cfg.output_dir}" + (f" (shard_size={cfg.shard_size})" if cfg.shard_size else " (per-object)"))
    print(f"file stem     : {cfg.run_stem()}")
    if not specs:
        raise SystemExit("nothing to collect: the selection is empty.")

    written = collect(cfg, specs, grasp_table=table)
    print(f"\nwrote {len(written)} file(s):")
    for path in written[:20]:
        print(f"  {path}")
    if len(written) > 20:
        print(f"  ... ({len(written) - 20} more)")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "plan":
        run_plan(tyro.cli(PlanConfig, args=sys.argv[2:]))
    else:
        run_collect(tyro.cli(CollectConfig))  # must parse before torch is imported
# fmt: on
