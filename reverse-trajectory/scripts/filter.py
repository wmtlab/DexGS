#!/usr/bin/env python
"""Post-collection filtering for reverse-trajectory HDF5 datasets.

Four filtering steps (supports recursive subdirs and parallel execution):
1. Safety & success: keep only episodes that reached the goal (``goal_mode``)
   and never exceeded ``max_force`` (default 10.0 N) on object or self-collision.
2. Displacement trim: prefix-truncate frames once hand-to-object distance
   ``||p|| > max_dist`` (1.0 m).
2b. Still-tail trim (default on): drop trailing frames where palm translation
    falls below ``still_pos`` (1 mm/step), keeping ``still_keep`` (5) margin frames.
3. Sequence length outlier removal: keep episodes whose remaining length falls
   within global ``[p_low, p_high]`` percentiles (default 0.1% - 99.9%).

Examples
--------
# Dry-run statistics across all subdirectories
python scripts/filter.py --input-dir datasets --dry-run

# Filter and write to a separate directory
python scripts/filter.py --input-dir datasets/0000_0099 --output-dir datasets/0000_0099_filtered

# Atomic in-place filtering across the full dataset (skips unchanged files)
python scripts/filter.py --input-dir datasets --in-place --report-path datasets/filter_report.txt
"""

from __future__ import annotations

import os
import shutil
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import h5py
import hdf5plugin  # noqa: F401
import numpy as np
import tyro

from src.rollout.config import EpisodeSpec
from src.rollout.storage import FIELDS, H5EpisodeWriter


@dataclass
class FilterConfig:
    """CLI configuration for dataset filtering."""

    input_dir: str
    """Directory containing collected .h5 files (searched recursively)."""
    output_dir: str = ""
    """Directory for filtered .h5 files (ignored when --dry-run or --in-place is set)."""
    in_place: bool = False
    """Atomically overwrite files in place via temporary file + os.replace (skips unchanged files)."""
    max_force: float = 10.0
    """Maximum allowed per-link contact or self-collision force (N)."""
    max_dist: float = 1.0
    """Prefix-trim frames once hand-to-object displacement exceeds max_dist (m)."""
    goal_mode: Literal["first", "final", "none"] = "first"
    """Goal criterion: 'first' (reached goal_first < 0.1m), 'final' (success_once), or 'none'."""
    first_goal_tol: float = 0.1
    """Distance threshold (m) for reaching goal_first when goal_mode='first'."""
    len_pct_low: float = 0.1
    """Lower percentile bound for global sequence length filtering."""
    len_pct_high: float = 99.9
    """Upper percentile bound for global sequence length filtering."""
    compression_level: int = 9
    """zstd compression level for output HDF5 files."""
    workers: int = min(16, os.cpu_count() or 1)
    """Number of worker processes for parallel scan and rewrite."""
    report_path: str = ""
    """Optional path to save the filtering summary report."""
    dry_run: bool = False
    """Only compute and print filtering statistics without writing files."""
    trim_still_tail: bool = True
    """Drop trailing frames where the palm no longer translates (hand parked at the goal)."""
    still_pos: float = 1e-3
    """Palm translation per step (m) below which a step counts as still."""
    still_rot: float | None = None
    """If set, a step only counts as still when palm rotation per step (rad) is also below this."""
    still_keep: int = 5
    """Still frames kept after the last moving step as a margin."""


def _trim_still_tail(seg_pose: np.ndarray, still_pos: float, still_rot: float | None, keep: int) -> int:
    """Return the episode length after removing the trailing run of still steps."""
    moving = np.linalg.norm(np.diff(seg_pose[:, :3].astype(np.float64), axis=0), axis=-1) >= still_pos
    if still_rot is not None:
        quat = seg_pose[:, 3:].astype(np.float64)
        sign = np.sign((quat[1:] * quat[:-1]).sum(-1, keepdims=True))
        sign[sign == 0] = 1.0
        moving |= 2.0 * np.linalg.norm(quat[1:] * sign - quat[:-1], axis=-1) >= still_rot
    idx = np.flatnonzero(moving)
    last_move = int(idx[-1]) if len(idx) else -1
    return min(len(seg_pose), last_move + 2 + keep)


def _scan_file(task: tuple) -> tuple[int, int, int, int, int, int, list[tuple[int, int]], bool, int]:
    """Pass 1 worker: evaluate stage 1 & 2 (and optional still-tail trim) on one .h5 file."""
    fpath, max_force, max_dist, goal_mode, first_goal_tol, trim_still, still_pos, still_rot, still_keep = task
    total_eps = 0
    safe_only = 0
    goal_only = 0
    stage1_eps = 0
    stage1_frames = 0
    stage2_frames = 0
    still_frames = 0
    surv: list[tuple[int, int]] = []
    unchanged = True

    with h5py.File(fpath, "r") as f:
        d = f["data"]
        lengths = d["lengths"][:]
        succ_once = d["success_once"][:]
        fail_once = d["fail_once"][:]
        root_pose = d["root_pose"][:]
        final_rp = d["final_root_pose"][:]
        goal_first = d["goal_first"][:]
        f_obj = d["force_on_obj"][:]
        f_self = d["force_self_collision"][:]

        f_obj_max = np.linalg.norm(f_obj, axis=-1).max(axis=-1)
        f_self_max = np.linalg.norm(f_self, axis=-1).max(axis=-1)
        dist = np.linalg.norm(root_pose[:, :3], axis=-1)
        offs = np.concatenate([[0], np.cumsum(lengths)])

        for i in range(len(lengths)):
            total_eps += 1
            s, e = int(offs[i]), int(offs[i + 1])
            ep_len = e - s
            if ep_len == 0:
                unchanged = False
                continue
            is_safe = (
                (not bool(fail_once[i]))
                and (float(f_obj_max[s:e].max()) <= max_force)
                and (float(f_self_max[s:e].max()) <= max_force)
            )
            if goal_mode == "first":
                pts = np.concatenate([root_pose[s:e, :3], final_rp[i : i + 1, :3]], axis=0)
                reached_goal = bool((np.linalg.norm(pts - goal_first[i], axis=-1) < first_goal_tol).any())
            elif goal_mode == "final":
                reached_goal = bool(succ_once[i])
            else:
                reached_goal = True

            if is_safe:
                safe_only += 1
            if reached_goal:
                goal_only += 1
            if not (is_safe and reached_goal):
                unchanged = False
                continue

            stage1_eps += 1
            stage1_frames += ep_len
            exceed = np.flatnonzero(dist[s:e] > max_dist)
            cut_len = int(exceed[0]) if len(exceed) else ep_len
            if cut_len == 0:
                unchanged = False
                continue
            if cut_len != ep_len:
                unchanged = False
            stage2_frames += cut_len
            if trim_still:
                new_len = _trim_still_tail(root_pose[s : s + cut_len], still_pos, still_rot, still_keep)
                if new_len != cut_len:
                    unchanged = False
                cut_len = new_len
            still_frames += cut_len
            surv.append((i, cut_len))

    return total_eps, safe_only, goal_only, stage1_eps, stage1_frames, stage2_frames, surv, unchanged, still_frames


def _write_file(task: tuple[Path, Path, bool, list[tuple[int, int]], bool, int]) -> tuple[int, int, int, int]:
    """Pass 2 worker: rewrite one .h5 file (atomic tmp+replace when in_place)."""
    src_path, dst_path, in_place, kept, skip_unchanged, comp_level = task
    if skip_unchanged and in_place:
        return len(kept), 0, 1, 0

    if not kept:
        if in_place:
            src_path.unlink()
            return 0, 0, 0, 1
        return 0, 0, 0, 0

    with h5py.File(src_path, "r") as f:
        d = f["data"]
        lengths = d["lengths"][:]
        offs = np.concatenate([[0], np.cumsum(lengths)])
        all_fields = {k: d[k][:] for k in FIELDS if k in d}
        codes_raw = [x.decode() for x in d["object_code"][:]]
        grasp_idxs = d["grasp_idx"][:]
        rollouts = d["rollout"][:]
        scales = d["scale"][:]
        seeds = d["seed"][:]
        goal_first = d["goal_first"][:]
        goal_final = d["goal_final"][:]
        final_rp = d["final_root_pose"][:]
        final_qp = d["final_qpos"][:]

    payloads: list[dict] = []
    for i, cut_len in kept:
        s, e = int(offs[i]), int(offs[i + 1])
        ep = {k: all_fields[k][s : s + cut_len] for k in all_fields}
        ep["success_once"] = bool(ep["success"].any())
        ep["fail_once"] = bool(ep["fail"].any())
        ep["success_at_end"] = bool(ep["success"][-1])
        ep["fail_at_end"] = bool(ep["fail"][-1])
        ep["goal_first"] = goal_first[i]
        ep["goal_final"] = goal_final[i]
        if cut_len == (e - s):
            ep["final_root_pose"] = final_rp[i]
            ep["final_qpos"] = final_qp[i]
        else:
            ep["final_root_pose"] = all_fields["root_pose"][s + cut_len]
            ep["final_qpos"] = all_fields["qpos"][s + cut_len]
        ep["spec"] = EpisodeSpec(code=codes_raw[i], grasp_idx=int(grasp_idxs[i]), rollout=int(rollouts[i]), scale=float(scales[i]))
        ep["seed"] = int(seeds[i])
        payloads.append(ep)

    dst_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dst_path.with_suffix(".h5.tmp") if in_place else dst_path
    with H5EpisodeWriter(tmp_path, comp_level) as writer:
        writer.write_batch(payloads)
        count = writer.count

    if in_place:
        with h5py.File(tmp_path, "r") as check_f:
            if not bool(check_f.attrs.get("complete", False)) or len(check_f["data"]["lengths"]) != count:
                tmp_path.unlink(missing_ok=True)
                raise RuntimeError(f"integrity check failed for {tmp_path}")
        os.replace(tmp_path, dst_path)

    return count, 1, 0, 0


def _pct(n: int, denom: int) -> float:
    return 100.0 * n / max(denom, 1)


def main() -> None:
    cfg = tyro.cli(FilterConfig)
    in_dir = Path(cfg.input_dir)
    files = sorted(in_dir.rglob("*.h5"))
    if not files:
        raise SystemExit(f"no .h5 files found in {in_dir}")
    if not cfg.dry_run and not cfg.in_place and not cfg.output_dir:
        raise SystemExit("pass --output-dir, --in-place, or --dry-run")
    if cfg.in_place and cfg.output_dir:
        raise SystemExit("pass either --in-place or --output-dir, not both")

    bytes_before = sum(p.stat().st_size for p in files)

    # Pass 1: evaluate stage 1 & 2 across all files in parallel.
    scan_tasks = [
        (p, cfg.max_force, cfg.max_dist, cfg.goal_mode, cfg.first_goal_tol, cfg.trim_still_tail, cfg.still_pos, cfg.still_rot, cfg.still_keep)
        for p in files
    ]
    if cfg.workers > 1 and len(files) > 1:
        with ProcessPoolExecutor(max_workers=cfg.workers) as ex:
            results = list(ex.map(_scan_file, scan_tasks, chunksize=max(1, len(files) // (cfg.workers * 4))))
    else:
        results = [_scan_file(t) for t in scan_tasks]

    total_eps = sum(r[0] for r in results)
    safe_only_eps = sum(r[1] for r in results)
    goal_only_eps = sum(r[2] for r in results)
    stage1_eps = sum(r[3] for r in results)
    total_frames_stage1 = sum(r[4] for r in results)
    kept_frames_stage2 = sum(r[5] for r in results)
    survivors_per_file = [r[6] for r in results]
    unchanged_s12 = [r[7] for r in results]
    kept_frames_still = sum(r[8] for r in results)
    stage2_lengths = [cut_len for surv in survivors_per_file for _, cut_len in surv]

    arr_len = np.asarray(stage2_lengths, dtype=np.int64)
    lo = float(np.percentile(arr_len, cfg.len_pct_low)) if len(arr_len) else 0.0
    hi = float(np.percentile(arr_len, cfg.len_pct_high)) if len(arr_len) else 0.0
    stage3_mask = (arr_len >= lo) & (arr_len <= hi)
    final_eps = int(stage3_mask.sum())
    final_frames = int(arr_len[stage3_mask].sum()) if len(arr_len) else 0

    lines = [
        f"Scanned {len(files):,} file(s) in {in_dir}, {total_eps:,} episodes total ({bytes_before / 1e9:.2f} GB):",
        f"  [Breakdown] safe (force <= {cfg.max_force:g}N & !fail) : {safe_only_eps:,} / {total_eps:,} ({_pct(safe_only_eps, total_eps):.2f}%)",
        f"  [Breakdown] goal ({cfg.goal_mode})                        : {goal_only_eps:,} / {total_eps:,} ({_pct(goal_only_eps, total_eps):.2f}%)",
        f"  Stage 1 (safe + goal={cfg.goal_mode})                  : {stage1_eps:,} / {total_eps:,} ({_pct(stage1_eps, total_eps):.2f}%)",
        (
            f"  Stage 2 (dist <= {cfg.max_dist:g}m frame trim)         : {len(arr_len):,} eps, "
            f"{kept_frames_stage2:,} / {total_frames_stage1:,} frames ({_pct(kept_frames_stage2, total_frames_stage1):.2f}%)"
        ),
    ]
    if cfg.trim_still_tail:
        rot_txt = f", rot<{cfg.still_rot:g}rad" if cfg.still_rot is not None else ""
        lines.append(
            f"  Stage 2b (still-tail trim, dp<{cfg.still_pos:g}m/step{rot_txt}, keep {cfg.still_keep}) : "
            f"{kept_frames_still:,} / {kept_frames_stage2:,} frames ({_pct(kept_frames_still, kept_frames_stage2):.2f}%)"
        )
    lines.append(
        f"  Stage 3 (len in [{lo:.1f}, {hi:.1f}], p{cfg.len_pct_low}-p{cfg.len_pct_high}) : "
        f"{final_eps:,} / {total_eps:,} ({_pct(final_eps, total_eps):.2f}%), {final_frames:,} frames"
    )
    for line in lines:
        print(line)

    if cfg.dry_run:
        if cfg.report_path:
            rp = Path(cfg.report_path)
            rp.parent.mkdir(parents=True, exist_ok=True)
            rp.write_text("\n".join(lines) + "\n")
        return

    # Pass 2: write filtered HDF5 files in parallel.
    out_root = in_dir if cfg.in_place else Path(cfg.output_dir)
    if not cfg.in_place:
        for meta_src in in_dir.rglob("metadata.json"):
            meta_dst = out_root / meta_src.relative_to(in_dir)
            meta_dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(meta_src, meta_dst)
    write_tasks = []
    for fpath, file_surv, s12_ok in zip(files, survivors_per_file, unchanged_s12):
        kept = [(i, cut_len) for i, cut_len in file_surv if lo <= cut_len <= hi]
        skip_unchanged = s12_ok and (len(kept) == len(file_surv))
        dst = fpath if cfg.in_place else (out_root / fpath.relative_to(in_dir))
        write_tasks.append((fpath, dst, cfg.in_place, kept, skip_unchanged, cfg.compression_level))

    if cfg.workers > 1 and len(write_tasks) > 1:
        with ProcessPoolExecutor(max_workers=cfg.workers) as ex:
            write_res = list(ex.map(_write_file, write_tasks, chunksize=max(1, len(write_tasks) // (cfg.workers * 4))))
    else:
        write_res = [_write_file(t) for t in write_tasks]

    written_eps = sum(r[0] for r in write_res)
    rewritten_files = sum(r[1] for r in write_res)
    skipped_files = sum(r[2] for r in write_res)
    deleted_files = sum(r[3] for r in write_res)
    bytes_after = sum(p.stat().st_size for p in out_root.rglob("*.h5"))

    summary = (
        f"Done ({'in-place' if cfg.in_place else out_root}): "
        f"{written_eps:,} episodes kept, {rewritten_files:,} file(s) rewritten, "
        f"{skipped_files:,} unchanged skipped, {deleted_files:,} empty removed, "
        f"disk {bytes_before / 1e9:.2f} GB -> {bytes_after / 1e9:.2f} GB"
    )
    print(summary)
    lines.append(summary)
    if cfg.report_path:
        rp = Path(cfg.report_path)
        rp.parent.mkdir(parents=True, exist_ok=True)
        rp.write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
