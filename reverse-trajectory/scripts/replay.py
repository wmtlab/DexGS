#!/usr/bin/env python
"""Pure kinematic SAPIEN replay of a collected HDF5 episode (no physics step).

Examples
--------
python scripts/replay.py --h5-path datasets/0000_0099/<file>.h5 --episode 0 --direction forward \
    --data-path /path/to/dexgraspnet_shadow.pt \
    --obj-dir /path/to/meshdata
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import tyro

from src.rollout.replay import ReplayConfig, replay_episode


def main() -> None:
    cfg = tyro.cli(ReplayConfig)
    out = replay_episode(cfg)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
