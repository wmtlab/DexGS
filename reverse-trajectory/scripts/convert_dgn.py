#!/usr/bin/env python
"""Convert official DexGraspNet per-object .npy files into a single .pt table.

Official DexGraspNet stores 5,355 per-object ``.npy`` pickle arrays in palm-frame
Euler angles (``WRJTx..WRJRz``) and 22 MuJoCo-convention finger joints.  This
script converts them once into ShadowHand forearm-frame 6D rotations + 24 URDF
joint angles ``(N, 33)`` and packs everything into one ``.pt`` file for fast
loading (~0.5 s vs ~30 s scanning 5,355 ``.npy`` files on every run).

Example
-------
python scripts/convert_dgn.py \
    --npy-dir /path/to/dexgraspnet \
    --output /path/to/dexgraspnet_shadow.pt
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import tyro
from scipy.spatial.transform import Rotation

# Official DexGraspNet 22 finger joints -> ShadowHand URDF order and sign.
_JOINT_MAP: tuple[tuple[str, float], ...] = (
    ("robot0:FFJ3", -1.0),
    ("robot0:FFJ2", 1.0),
    ("robot0:FFJ1", 1.0),
    ("robot0:FFJ0", 1.0),
    ("robot0:MFJ3", -1.0),
    ("robot0:MFJ2", 1.0),
    ("robot0:MFJ1", 1.0),
    ("robot0:MFJ0", 1.0),
    ("robot0:RFJ3", 1.0),
    ("robot0:RFJ2", 1.0),
    ("robot0:RFJ1", 1.0),
    ("robot0:RFJ0", 1.0),
    ("robot0:LFJ4", 1.0),
    ("robot0:LFJ3", 1.0),
    ("robot0:LFJ2", 1.0),
    ("robot0:LFJ1", 1.0),
    ("robot0:LFJ0", 1.0),
    ("robot0:THJ4", 1.0),
    ("robot0:THJ3", 1.0),
    ("robot0:THJ2", 1.0),
    ("robot0:THJ1", -1.0),
    ("robot0:THJ0", 1.0),
)
# ShadowHand URDF offset from palm (DexGraspNet root) to forearm root.
_PALM_TO_FOREARM = np.array([0.0, 0.01, -0.247], dtype=np.float64)


@dataclass
class ConvertConfig:
    npy_dir: str
    """Directory containing official DexGraspNet per-object .npy files."""
    output: str
    """Destination .pt file path."""


def convert_object(npy_path: Path) -> dict[str, torch.Tensor]:
    """Convert one DexGraspNet ``<object_code>.npy`` file to ``{'qpos', 'scale'}``."""
    entries = np.load(npy_path, allow_pickle=True)
    n = len(entries)
    if n == 0:
        return {"qpos": torch.zeros((0, 33), dtype=torch.float32), "scale": torch.zeros((0,), dtype=torch.float64)}
    eulers = np.empty((n, 3), dtype=np.float64)
    trans = np.empty((n, 3), dtype=np.float64)
    joints = np.empty((n, len(_JOINT_MAP)), dtype=np.float64)
    scales = np.empty(n, dtype=np.float64)

    for i, item in enumerate(entries):
        qp = item["qpos"]
        scales[i] = item["scale"]
        eulers[i] = (qp["WRJRx"], qp["WRJRy"], qp["WRJRz"])
        trans[i] = (qp["WRJTx"], qp["WRJTy"], qp["WRJTz"])
        joints[i] = [sgn * qp[k] for k, sgn in _JOINT_MAP]

    mats = Rotation.from_euler("xyz", eulers).as_matrix()  # (N, 3, 3)
    forearm_t = trans + mats @ _PALM_TO_FOREARM
    qpos = np.zeros((n, 33), dtype=np.float32)
    qpos[:, 0:3] = forearm_t
    qpos[:, 3:6] = mats[:, :, 0]
    qpos[:, 6:9] = mats[:, :, 1]
    # qpos[:, 9:11] = 0.0 (WRJ2, WRJ1)
    qpos[:, 11:33] = joints
    return {"qpos": torch.from_numpy(qpos), "scale": torch.from_numpy(scales)}


def main() -> None:
    cfg = tyro.cli(ConvertConfig)
    npy_files = sorted(Path(cfg.npy_dir).glob("*.npy"))
    if not npy_files:
        raise SystemExit(f"no .npy files found in {cfg.npy_dir}")

    table: dict[str, dict[str, torch.Tensor]] = {}
    total_grasps = 0
    for idx, fpath in enumerate(npy_files, 1):
        entry = convert_object(fpath)
        table[fpath.stem] = entry
        total_grasps += len(entry["scale"])
        if idx % 500 == 0 or idx == len(npy_files):
            print(f"[{idx}/{len(npy_files)}] {total_grasps:,} grasps")

    out_path = Path(cfg.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(table, out_path)
    print(f"Saved {len(table):,} objects ({total_grasps:,} grasps) to {out_path} ({out_path.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
