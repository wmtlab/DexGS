"""Pure kinematic SAPIEN replay (no physics simulation) with per-frame HUD overlay.

Reads episodes written by :mod:`src.rollout.storage`, sets robot
``root_pose`` and ``qpos`` directly on each frame without calling ``env.step()``,
renders via SAPIEN, and draws recorded force / state / flag metrics onto the frame.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Literal

import cv2
import gymnasium as gym
import h5py
import hdf5plugin  # noqa: F401
import imageio.v2 as imageio
import numpy as np
import torch
from mani_skill.utils.structs.pose import Pose

from ..tasks.reverse_grasp import DEFAULT_DATA_PATH, DEFAULT_OBJ_DIR
from .env import ReverseGraspCollectEnv  # noqa: F401  registers ReverseGraspCollect-v1
from .storage import read_episode


@dataclass
class ReplayConfig:
    """CLI configuration for pure-kinematic SAPIEN trajectory replay."""

    h5_path: str
    """HDF5 file produced by scripts/collect.py."""
    episode: int = 0
    """Episode index inside the HDF5 file."""
    output: str = ""
    """Output .mp4 path (empty saves next to the .h5 file)."""
    direction: Literal["forward", "reverse"] = "forward"
    """'forward' plays s_L -> s_0 (approach & grasp); 'reverse' plays s_0 -> s_L."""
    fps: int = 20
    """Output video frame rate (matches control_freq=20 by default)."""
    show_goals: bool = True
    """Show the waypoint (red) and final goal (green) spheres."""
    data_path: str | None = None
    """Grasp .pt file matching the dataset; None uses the bundled demo."""
    obj_dir: str | None = None
    """Object mesh directory; None uses the bundled demo meshes."""


def _draw_hud(frame: np.ndarray, lines: list[tuple[str, tuple[int, int, int]]]) -> np.ndarray:
    """Draw a semi-transparent HUD panel in the top-left corner of an RGB frame."""
    img = frame.copy()
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale, thickness, line_h = 0.48, 1, 20
    pad_x, pad_y = 10, 10
    box_w = min(img.shape[1] - 16, max(cv2.getTextSize(t, font, scale, thickness)[0][0] for t, _ in lines) + 2 * pad_x)
    box_h = len(lines) * line_h + 2 * pad_y

    overlay = img.copy()
    cv2.rectangle(overlay, (8, 8), (8 + box_w, 8 + box_h), (18, 18, 24), -1)
    cv2.addWeighted(overlay, 0.72, img, 0.28, 0, img)

    for idx, (text, color) in enumerate(lines):
        y = 8 + pad_y + (idx + 1) * line_h - 4
        cv2.putText(img, text, (8 + pad_x, y), font, scale, color, thickness, cv2.LINE_AA)
    return img


def replay_episode(cfg: ReplayConfig) -> Path:
    """Render one recorded episode kinematically (no physics step) to an MP4 file."""
    h5_path = Path(cfg.h5_path)
    ep = read_episode(h5_path, cfg.episode)

    obj_links: list[str] = []
    coll_pairs: list[str] = []
    for meta_file in (h5_path.parent / "metadata.json", h5_path.parent.parent / "metadata.json"):
        if meta_file.is_file():
            meta_json = json.loads(meta_file.read_text())
            obj_links = list(meta_json.get("force_on_obj_links", []))
            coll_pairs = list(meta_json.get("force_self_collision_pairs", []))
            break
    if not obj_links:
        with h5py.File(h5_path, "r") as f:
            if "metadata" in f:
                meta = f["metadata"]
                obj_links = meta["force_on_obj_links"][()].decode().split() if "force_on_obj_links" in meta else []
                coll_pairs = meta["force_self_collision_pairs"][()].decode().split() if "force_self_collision_pairs" in meta else []

    code = ep.get("object_code") or ep["spec"].split("/")[0]
    grasp_idx = int(ep["grasp_idx"])

    # Build a single-env CPU scene purely for SAPIEN rendering (zero PhysX stepping).
    env = gym.make(
        "ReverseGraspCollect-v1",
        num_envs=1,
        rows=[(code, grasp_idx)],
        data_path=cfg.data_path or str(DEFAULT_DATA_PATH),
        obj_dir=cfg.obj_dir or str(DEFAULT_OBJ_DIR),
        robot_uids="shadowhand",
        control_mode="pd_joint_delta_root_vel",
        obs_mode="state_dict",
        render_mode="rgb_array",
        sim_backend="cpu",
        reconfiguration_freq=0,
    )
    base_env = env.unwrapped
    assert isinstance(base_env, ReverseGraspCollectEnv)
    env.reset(seed=0)

    # Position goal markers (unhide if requested).
    if cfg.show_goals:
        base_env._hidden_objects.clear()
        if "goal_first" in ep:
            base_env.goal_site_first.set_pose(Pose.create_from_pq(p=torch.as_tensor(ep["goal_first"], dtype=torch.float32).unsqueeze(0)))
        if "goal_final" in ep:
            base_env.goal_site.set_pose(Pose.create_from_pq(p=torch.as_tensor(ep["goal_final"], dtype=torch.float32).unsqueeze(0)))

    # Assemble all L + 1 kinematic states: s_0..s_{L-1} plus terminal s_L (if v3).
    root_poses = np.asarray(ep["root_pose"], dtype=np.float32)
    qposes = np.asarray(ep["qpos"], dtype=np.float32)
    force_obj = np.asarray(ep["force_on_obj"], dtype=np.float32)
    force_self = np.asarray(ep["force_self_collision"], dtype=np.float32)
    succ_flags = np.asarray(ep["success"], dtype=bool)
    fail_flags = np.asarray(ep["fail"], dtype=bool)
    num_steps = len(qposes)

    if "final_root_pose" in ep:
        root_poses = np.concatenate([root_poses, ep["final_root_pose"][None]], axis=0)
        qposes = np.concatenate([qposes, ep["final_qpos"][None]], axis=0)

    n_frames = len(root_poses)
    order = list(range(n_frames - 1, -1, -1)) if cfg.direction == "forward" else list(range(n_frames))

    out_path = Path(cfg.output) if cfg.output else h5_path.with_name(f"{h5_path.stem}_ep{cfg.episode}_{cfg.direction}.mp4")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    robot = base_env.agent.robot
    white = (240, 240, 240)
    green = (100, 235, 130)
    yellow = (255, 215, 80)
    red = (255, 95, 95)

    writer = imageio.get_writer(out_path, fps=cfg.fps, macro_block_size=1)
    try:
        for play_idx, orig_t in enumerate(order):
            pose_t = torch.from_numpy(root_poses[orig_t]).unsqueeze(0)
            qpos_t = torch.from_numpy(qposes[orig_t]).unsqueeze(0)
            robot.set_root_pose(Pose.create(pose_t))
            robot.set_qpos(qpos_t)
            base_env.scene.update_render()

            raw = env.render()
            frame = raw.cpu().numpy() if isinstance(raw, torch.Tensor) else np.asarray(raw)
            if frame.ndim == 4:
                frame = frame[0]
            frame = np.ascontiguousarray(frame, dtype=np.uint8)

            # Transition index for forces/actions/flags (clamped for terminal frame s_L).
            step_i = min(orig_t, num_steps - 1)
            f_obj_norm = np.linalg.norm(force_obj[step_i], axis=-1)
            f_self_norm = np.linalg.norm(force_self[step_i], axis=-1)
            obj_sum, obj_max, obj_argmax = float(f_obj_norm.sum()), float(f_obj_norm.max()), int(f_obj_norm.argmax())
            self_sum, self_max, self_argmax = float(f_self_norm.sum()), float(f_self_norm.max()), int(f_self_norm.argmax())
            obj_link = obj_links[obj_argmax] if obj_max > 0 and obj_argmax < len(obj_links) else "-"
            self_pair = coll_pairs[self_argmax] if self_max > 0 and self_argmax < len(coll_pairs) else "-"

            is_succ = bool(succ_flags[step_i])
            is_fail = bool(fail_flags[step_i])
            p = root_poses[orig_t, :3]
            prev_t = order[play_idx - 1] if play_idx > 0 else orig_t
            v_lin = float(np.linalg.norm(root_poses[orig_t, :3] - root_poses[prev_t, :3]) * cfg.fps)
            dq_deg = float(np.rad2deg(np.abs(qposes[orig_t] - qposes[prev_t]).max()))

            lines = [
                (f"[{cfg.direction.upper()}] {ep['spec']}  scale={ep['scale']:.3f}", white),
                (f"frame {play_idx + 1:03d}/{n_frames:03d}  (orig t={orig_t:03d}/{n_frames - 1:03d})", white),
                (
                    f"succ={is_succ}  fail={is_fail}  (ep: succ_once={ep['success_once']}, fail_once={ep['fail_once']})",
                    red if is_fail else (green if is_succ else white),
                ),
                (
                    f"force_obj : sum={obj_sum:6.2f}N  max={obj_max:5.2f}N  link={obj_link}",
                    red if obj_max > 10.0 else (yellow if obj_max > 0.0 else green),
                ),
                (
                    f"force_self: sum={self_sum:6.2f}N  max={self_max:5.2f}N  pair={self_pair}",
                    red if self_max > 10.0 else (yellow if self_max > 0.0 else green),
                ),
                (f"root_p=({p[0]:+.3f}, {p[1]:+.3f}, {p[2]:+.3f})  v={v_lin:.3f}m/s  dq_max={dq_deg:.2f}deg", white),
            ]
            writer.append_data(_draw_hud(frame, lines))
    finally:
        writer.close()
        env.close()
    return out_path
