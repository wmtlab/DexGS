"""zstd-compressed ragged HDF5 storage for reverse-policy trajectories.

Alignment convention (``reverse_trajectory.rollout.v3``):
- For an episode of ``L`` steps, every per-step dataset has length ``L``:
  - ``root_pose[t]``, ``qpos[t]`` are the state *before* step ``t``'s action
    (so index ``0`` is the exact DexGraspNet grasp pose).
  - ``force_on_obj[t]``, ``force_self_collision[t]``, ``elapsed_steps[t]``,
    ``success[t]``, ``fail[t]`` are the outcome *after* step ``t``'s action
    (i.e. transitioning into state ``t + 1``).
- Per-episode ``final_root_pose``, ``final_qpos`` hold terminal state ``L``
  (after the final action), so concatenating ``[root_pose, final_root_pose]``
  recovers all ``L + 1`` frames without dropping either endpoint.
"""

from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
from typing import TYPE_CHECKING, Any, Iterable, Self

import h5py
import hdf5plugin
import numpy as np

from ..robots.config import hand_joints_name
from .config import CollectConfig, EpisodeSpec

if TYPE_CHECKING:
    from .env import ReverseGraspCollectEnv

FIELDS = (
    "root_pose",
    "qpos",
    "force_on_obj",
    "force_self_collision",
    "elapsed_steps",
    "success",
    "fail",
)
"""Per-step ragged datasets (all of length L for an L-step episode)."""

PER_EPISODE = (
    "goal_first",
    "goal_final",
    "final_root_pose",
    "final_qpos",
)
"""Fixed-shape per-episode datasets written into the episode index."""

EPISODE_FLAGS = ("success_once", "fail_once", "success_at_end", "fail_at_end")


def file_metadata(cfg: CollectConfig, env: ReverseGraspCollectEnv) -> dict[str, Any]:
    """Shared dataset metadata written once to ``metadata.json`` (not duplicated per .h5)."""
    robot = env.agent.robot
    return {
        "format": "reverse_trajectory.rollout.v3",
        "compression": f"zstd/{cfg.compression_level}+shuffle",
        "control_mode": cfg.control_mode,
        "root_lin_limit": cfg.root_lin_limit,
        "root_ang_limit": cfg.root_ang_limit,
        "limit_until_first_goal": cfg.limit_until_first_goal,
        "filter_online": cfg.filter_online,
        "max_force": cfg.max_force,
        "max_dist": cfg.max_dist,
        "control_freq": int(env.control_freq),
        "sim_freq": int(env.sim_freq),
        "max_episode_steps": cfg.max_steps,
        "deterministic": cfg.deterministic,
        "seed": cfg.seed,
        "checkpoint": str(cfg.checkpoint),
        "coordinate_frame": "object frame at origin [0, 0, 0] with identity rotation [1, 0, 0, 0]",
        "root_pose_layout": ["px", "py", "pz", "qw", "qx", "qy", "qz"],
        "quat_order": "wxyz",
        "joint_names": list(hand_joints_name),
        "joint_names_note": "controller/URDF order, matching qpos and final_qpos",
        "alignment_note": "root_pose/qpos[t] is pre-action state s_t (t=0 is exact DGN grasp); force/success/fail[t] is post-action outcome; final_* is terminal s_L",
        "force_on_obj_note": "hand-on-object contact force (N, 3), same sign & >1000N spike filter as ReverseGraspEnv.evaluate()",
        "force_on_obj_links": list(env.agent.need_force_links_name),
        "force_self_collision_pairs": [f"{a}|{b}" for a, b in env.agent.pair_links_name],
        "dims": {
            "root_pose": 7,
            "qpos": int(robot.max_dof),
            "force_on_obj": [len(env.agent.need_force_links_name), 3],
            "force_self_collision": [len(env.agent.pair_links_name), 3],
        },
        "traceability_note": "Each .h5 stores data/object_code, data/grasp_idx, data/rollout, data/scale, data/specs so episodes remain traceable even if filenames change.",
    }


def write_metadata_json(output_dir: Path, metadata: dict[str, Any]) -> Path:
    """Write ``metadata.json`` once (reuses parent ``metadata.json`` if present)."""
    parent_meta = output_dir.parent / "metadata.json"
    target = parent_meta if parent_meta.exists() else output_dir / "metadata.json"
    if not target.exists():
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(metadata, indent=2, ensure_ascii=False) + "\n")
    return target


class H5EpisodeWriter:
    """Append finished episodes into a single zstd-compressed ragged HDF5 file."""

    def __init__(self, path: Path, compression_level: int = 9):
        self.path = Path(path)
        if self.path.exists():
            raise FileExistsError(f"refusing to overwrite {self.path}")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.compression = hdf5plugin.Zstd(clevel=compression_level)
        self.file = h5py.File(self.path, "w")
        self.file.attrs["format"] = "reverse_trajectory.rollout.v3"
        self.file.attrs["compression"] = f"zstd/{compression_level}"

        self.data = self.file.create_group("data")
        self.rows = 0
        self.count = 0
        self.specs: list[str] = []
        self.object_codes: list[str] = []
        self.grasp_idx: list[int] = []
        self.rollout_idx: list[int] = []
        self.scale: list[float] = []
        self.lengths: list[int] = []
        self.seed: list[int] = []
        self.flags: dict[str, list[bool]] = {k: [] for k in EPISODE_FLAGS}
        self.per_episode: dict[str, list[np.ndarray]] = {k: [] for k in PER_EPISODE}

    def _append(self, key: str, values: np.ndarray) -> None:
        if key not in self.data:
            dim = values.shape[1:]
            self.data.create_dataset(
                key,
                shape=(0, *dim),
                maxshape=(None, *dim),
                dtype=values.dtype,
                chunks=(2048, *dim),
                shuffle=True,
                **self.compression,
            )
        ds = self.data[key]
        ds.resize((self.rows + values.shape[0], *values.shape[1:]))
        ds[self.rows : self.rows + values.shape[0]] = values

    def write(self, payload: dict) -> str:
        """Append one finished episode payload."""
        self.write_batch([payload])
        return payload["spec"].group

    def write_batch(self, payloads: list[dict]) -> None:
        """Append a batch of episodes with one resize/write per dataset (avoids repeated chunk recompression)."""
        if not payloads:
            return
        for key in FIELDS:
            self._append(key, np.concatenate([np.asarray(ep[key]) for ep in payloads], axis=0))
        for ep in payloads:
            spec: EpisodeSpec = ep["spec"]
            length = int(ep["qpos"].shape[0])
            for key in PER_EPISODE:
                self.per_episode[key].append(np.asarray(ep[key]))
            self.specs.append(spec.group)
            self.object_codes.append(spec.code)
            self.grasp_idx.append(int(spec.grasp_idx))
            self.rollout_idx.append(int(spec.rollout))
            self.scale.append(float(spec.scale))
            self.lengths.append(length)
            self.seed.append(int(ep["seed"]))
            for key in EPISODE_FLAGS:
                self.flags[key].append(bool(ep[key]))
            self.rows += length
            self.count += 1

    def _write_index(self) -> None:
        self.data.create_dataset("specs", data=np.array(self.specs, dtype=h5py.string_dtype()))
        self.data.create_dataset("object_code", data=np.array(self.object_codes, dtype=h5py.string_dtype()))
        self.data.create_dataset("grasp_idx", data=np.array(self.grasp_idx, dtype=np.int64))
        self.data.create_dataset("rollout", data=np.array(self.rollout_idx, dtype=np.int64))
        self.data.create_dataset("scale", data=np.array(self.scale, dtype=np.float64))
        self.data.create_dataset("lengths", data=np.array(self.lengths, dtype=np.int64))
        self.data.create_dataset("seed", data=np.array(self.seed, dtype=np.int64))
        for key, values in self.flags.items():
            self.data.create_dataset(key, data=np.array(values, dtype=bool))
        for key, values in self.per_episode.items():
            self.data.create_dataset(key, data=np.stack(values), **self.compression)

    def flush(self) -> None:
        self.file.flush()

    def close(self) -> None:
        if not self.file.id.valid:
            return
        if "specs" not in self.data and self.count:
            self._write_index()
        self.file.attrs["complete"] = True
        self.file.close()

    def abort(self) -> None:
        """Close and delete an incomplete file on abnormal exit."""
        if self.file.id.valid:
            self.file.close()
        self.path.unlink(missing_ok=True)

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc_info) -> None:
        if exc_info[0] is not None:
            self.abort()
        else:
            self.close()


class EpisodeSink:
    """Route finished episodes either to one HDF5 per object or to fixed-size shards.

    In per-object mode, each object's file is closed as soon as all of its
    scheduled episodes have been written, keeping open file descriptors bounded
    even when batches pack multiple objects together.
    """

    def __init__(self, cfg: CollectConfig, metadata: dict[str, Any], specs: Iterable[EpisodeSpec]):
        self.cfg = cfg
        self.metadata = metadata
        self.shard_size = cfg.shard_size
        self.remaining_per_object = Counter(spec.code for spec in specs)
        self._object_writers: dict[str, H5EpisodeWriter] = {}
        self._shard_writer: H5EpisodeWriter | None = None
        self._shard_idx = 0
        self.written_paths: list[str] = []
        write_metadata_json(Path(cfg.output_dir), metadata)

    def write(self, payload: dict) -> None:
        self.write_batch([payload])

    def write_batch(self, payloads: list[dict], finished_specs: Iterable[EpisodeSpec] | None = None) -> None:
        if self.shard_size > 0:
            idx = 0
            while idx < len(payloads):
                if self._shard_writer is None or self._shard_writer.count >= self.shard_size:
                    if self._shard_writer is not None:
                        self._shard_writer.close()
                    path = self.cfg.output_path(f"shard_{self._shard_idx:04d}")
                    self._shard_writer = H5EpisodeWriter(path, self.cfg.compression_level)
                    self.written_paths.append(str(path))
                    self._shard_idx += 1
                room = self.shard_size - self._shard_writer.count
                chunk = payloads[idx : idx + room]
                self._shard_writer.write_batch(chunk)
                idx += len(chunk)
            return

        grouped: dict[str, list[dict]] = {}
        for ep in payloads:
            grouped.setdefault(ep["spec"].code, []).append(ep)
        for code, group in grouped.items():
            writer = self._object_writers.get(code)
            if writer is None:
                path = self.cfg.output_path(code)
                writer = H5EpisodeWriter(path, self.cfg.compression_level)
                self._object_writers[code] = writer
                self.written_paths.append(str(path))
            writer.write_batch(group)

        done_counts = Counter(s.code for s in finished_specs) if finished_specs is not None else Counter(ep["spec"].code for ep in payloads)
        for code, cnt in done_counts.items():
            self.remaining_per_object[code] -= cnt
            if self.remaining_per_object[code] <= 0 and code in self._object_writers:
                self._object_writers[code].close()
                del self._object_writers[code]

    def close(self, abort_incomplete: bool = False) -> None:
        if self._shard_writer is not None:
            if abort_incomplete:
                self._shard_writer.abort()
            else:
                self._shard_writer.close()
            self._shard_writer = None
        for writer in list(self._object_writers.values()):
            if abort_incomplete:
                writer.abort()
            else:
                writer.close()
        self._object_writers.clear()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close(abort_incomplete=exc_type is not None)


def read_episode(path: str | Path, index: int) -> dict:
    """Read episode ``index`` back from an HDF5 file written by :class:`H5EpisodeWriter`."""
    with h5py.File(path, "r") as f:
        data = f["data"]
        lengths = data["lengths"][:]
        start = int(lengths[:index].sum())
        stop = start + int(lengths[index])
        out: dict = {key: data[key][start:stop] for key in FIELDS if key in data}
        raw_spec = data["specs"][index]
        out["spec"] = raw_spec.decode() if isinstance(raw_spec, (bytes, np.bytes_)) else str(raw_spec)
        if "object_code" in data:
            raw_code = data["object_code"][index]
            out["object_code"] = raw_code.decode() if isinstance(raw_code, (bytes, np.bytes_)) else str(raw_code)
        out["grasp_idx"] = int(data["grasp_idx"][index])
        if "rollout" in data:
            out["rollout"] = int(data["rollout"][index])
        out["scale"] = float(data["scale"][index])
        out["seed"] = int(data["seed"][index])
        for key in EPISODE_FLAGS:
            out[key] = bool(data[key][index])
        for key in PER_EPISODE:
            if key in data:
                out[key] = data[key][index]
        return out
