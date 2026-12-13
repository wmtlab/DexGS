"""Deterministic collection environment and recording ``gym.Wrapper``."""

from __future__ import annotations

from typing import Dict, List, Optional

import gymnasium as gym
import torch
from mani_skill.utils.registration import register_env
from mani_skill.utils.structs.types import GPUMemoryConfig, SimConfig

from ..tasks.reverse_grasp import ReverseGraspEnv
from .config import CollectConfig, EpisodeSpec


@register_env("ReverseGraspCollect-v1", max_episode_steps=200)
class ReverseGraspCollectEnv(ReverseGraspEnv):
    """ReverseGraspEnv driven by explicit ``(object_code, row_idx)`` pairs."""

    def __init__(
        self,
        *args,
        rows: list[tuple[str, int]] | None = None,
        include_extra_qvel: bool = False,
        **kwargs,
    ):
        self.rows: list[tuple[str, int]] = [(code, int(row)) for code, row in (rows or [])]
        self.include_extra_qvel = include_extra_qvel
        super().__init__(*args, **kwargs)

    def set_rows(self, rows: list[tuple[str, int]]) -> None:
        """Bind a new batch of ``(code, row)`` pairs before the next reconfigure reset."""
        if not rows or len(rows) > self.num_envs:
            raise ValueError(f"rows length must be in [1, {self.num_envs}], got {len(rows)}.")
        self.rows = [(code, int(row)) for code, row in rows]

    def _select_env_grasps(self) -> List[tuple[str, float, torch.Tensor]]:
        if not self.rows:
            raise RuntimeError("ReverseGraspCollectEnv requires non-empty `rows`.")
        padded = self.rows + [self.rows[-1]] * (self.num_envs - len(self.rows))
        return [
            (code, float(self.grasp_data[code]["scale"][row]), self.grasp_data[code]["qpos"][row : row + 1])
            for code, row in padded
        ]

    def _get_obs_extra(self, info: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        obs = super()._get_obs_extra(info)
        if self.include_extra_qvel and "state" in self.obs_mode:
            obs["qvel"] = info["qvel"] / 10.0
        return obs

    def _initialize_episode(self, env_idx: torch.Tensor, options: dict):
        super()._initialize_episode(env_idx, options)
        self.agent.controller.reset()

    def compute_dense_reward(self, obs, action, info) -> torch.Tensor:
        return torch.zeros(self.num_envs, device=self.device)

    def compute_normalized_dense_reward(self, obs, action, info) -> torch.Tensor:
        return self.compute_dense_reward(obs, action, info)

    @property
    def _default_sim_config(self) -> SimConfig:
        cfg = super()._default_sim_config
        if self.num_envs > 1024:
            scale = max(2, (self.num_envs + 1023) // 1024)
            g = cfg.gpu_memory_config
            cfg.gpu_memory_config = GPUMemoryConfig(
                found_lost_pairs_capacity=g.found_lost_pairs_capacity * scale,
                max_rigid_patch_count=g.max_rigid_patch_count * scale,
                max_rigid_contact_count=g.max_rigid_contact_count * scale,
            )
        return cfg


class RolloutRecordWrapper(gym.Wrapper):
    """Gym wrapper that records each parallel batch into GPU buffers on every ``step()``
    with branch-free GPU tracking (no per-step GPU->CPU syncs) and GPU-vectorized
    online safety / goal / prefix-distance filtering.
    """

    def __init__(
        self,
        env: gym.Env,
        max_steps: int,
        filter_online: bool = True,
        max_force: float = 10.0,
        max_dist: float = 1.0,
    ):
        super().__init__(env)
        base_env = env.unwrapped
        assert isinstance(base_env, ReverseGraspCollectEnv)
        self.base_env: ReverseGraspCollectEnv = base_env
        self.max_steps = max_steps
        self.filter_online = filter_online
        self.max_force = max_force
        self.max_dist = max_dist

        num_envs = base_env.num_envs
        device = base_env.device
        dof = int(base_env.agent.robot.max_dof)
        self.buffers = {
            "root_pose": torch.empty((num_envs, max_steps, 7), dtype=torch.float32, device=device),
            "qpos": torch.empty((num_envs, max_steps, dof), dtype=torch.float32, device=device),
            "force_on_obj": torch.empty((num_envs, max_steps, len(base_env.agent.need_force_links_name), 3), dtype=torch.float32, device=device),
            "force_self_collision": torch.empty((num_envs, max_steps, len(base_env.agent.pair_links_name), 3), dtype=torch.float32, device=device),
            "elapsed_steps": torch.empty((num_envs, max_steps), dtype=torch.int32, device=device),
            "success": torch.empty((num_envs, max_steps), dtype=torch.bool, device=device),
            "fail": torch.empty((num_envs, max_steps), dtype=torch.bool, device=device),
        }
        self._done_mask = torch.zeros(num_envs, dtype=torch.bool, device=device)
        self._lengths = torch.full((num_envs,), max_steps, dtype=torch.long, device=device)
        self._first_exceed = torch.full((num_envs,), max_steps, dtype=torch.long, device=device)
        self._ever_fail = torch.zeros(num_envs, dtype=torch.bool, device=device)
        self._reached_first = torch.zeros(num_envs, dtype=torch.bool, device=device)
        self._max_force = torch.zeros(num_envs, dtype=torch.float32, device=device)
        self._final_root_pose = torch.zeros((num_envs, 7), device=device)
        self._final_qpos = torch.zeros((num_envs, dof), device=device)
        self._specs: list[EpisodeSpec] = []
        self._batch_seed: int = 0
        self._step_idx: int = 0
        self._goal_first = None
        self._goal_final = None
        self.all_done: bool = False

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        opts = dict(options) if options else {}
        specs: list[EpisodeSpec] | None = opts.pop("specs", None)
        if specs is not None:
            self._specs = list(specs)
            self.base_env.set_rows([(s.code, s.grasp_idx) for s in self._specs])
        self._batch_seed = int(seed) if seed is not None else 0
        if seed is not None:
            torch.manual_seed(self._batch_seed)

        obs, info = super().reset(seed=seed, options=opts or None)

        n_active = len(self._specs) or self.base_env.num_envs
        self._done_mask.zero_()
        self._lengths.fill_(self.max_steps)
        self._first_exceed.fill_(self.max_steps)
        self._ever_fail.zero_()
        init_p = self.base_env.agent.robot.get_root_pose().p
        self._reached_first = (init_p - self.base_env.target_robot_poses_first).norm(dim=-1) < 0.1
        self._max_force.zero_()
        self._step_idx = 0
        self.all_done = False
        self._goal_first = self.base_env.target_robot_poses_first[:n_active].clone().cpu().numpy()
        self._goal_final = self.base_env.target_robot_poses[:n_active].clone().cpu().numpy()
        return obs, info

    def step(self, action: torch.Tensor):
        step = self._step_idx
        robot = self.base_env.agent.robot
        pose = robot.get_root_pose()
        self.buffers["root_pose"][:, step] = torch.cat([pose.p, pose.q], dim=-1)
        self.buffers["qpos"][:, step] = robot.get_qpos()

        # Track first step where hand displacement exceeds max_dist (prefix truncation, no holes).
        active = ~self._done_mask
        exceeded_now = active & (self._first_exceed == self.max_steps) & (pose.p.norm(dim=-1) > self.max_dist)
        self._first_exceed = torch.where(exceeded_now, step, self._first_exceed)

        obs, reward, terminated, truncated, info = super().step(action)

        f_obj = info["link_forces_on_obj"]
        f_self = info["link_forces_collision"]
        self.buffers["force_on_obj"][:, step] = f_obj
        self.buffers["force_self_collision"][:, step] = f_self
        self.buffers["elapsed_steps"][:, step] = self.base_env.elapsed_steps.to(torch.int32)
        self.buffers["success"][:, step] = info["success"]
        self.buffers["fail"][:, step] = info["fail"]

        # Branch-free GPU tracking of safety, goal_first, and terminal states (zero per-step sync).
        self._ever_fail |= info["fail"] & active
        self._reached_first |= self.base_env.move_to_first_goal & active
        step_max_f = torch.maximum(f_obj.norm(dim=-1).max(dim=-1).values, f_self.norm(dim=-1).max(dim=-1).values)
        self._max_force = torch.where(active, torch.maximum(self._max_force, step_max_f), self._max_force)

        step_done = torch.logical_or(terminated, truncated)
        newly_done = step_done & active
        nd_2d = newly_done.unsqueeze(-1)
        post_pose = torch.cat([info["agent_pos"], info["agent_quat"]], dim=-1)
        self._final_root_pose = torch.where(nd_2d, post_pose, self._final_root_pose)
        self._final_qpos = torch.where(nd_2d, robot.get_qpos(), self._final_qpos)
        self._lengths = torch.where(newly_done, step + 1, self._lengths)
        self._done_mask |= step_done

        self._step_idx = step + 1
        # Check all_done only periodically to avoid 200 GPU->CPU syncs per batch.
        if self._step_idx == self.max_steps or (self._step_idx % 20 == 0):
            n_active = len(self._specs) or self.base_env.num_envs
            self.all_done = bool(self._done_mask[:n_active].all())
        return obs, reward, terminated, truncated, info

    def collect_payloads(self) -> tuple[list[dict], int]:
        """Filter on GPU, bulk-transfer kept episodes to CPU, and return ``(payloads, successes)``."""
        n_active = len(self._specs)
        if n_active == 0:
            return [], 0

        still_running = ~self._done_mask
        sr_2d = still_running.unsqueeze(-1)
        robot = self.base_env.agent.robot
        post_pose = robot.get_root_pose()
        self._final_root_pose = torch.where(sr_2d, torch.cat([post_pose.p, post_pose.q], dim=-1), self._final_root_pose)
        self._final_qpos = torch.where(sr_2d, robot.get_qpos(), self._final_qpos)

        ep_lens = self._lengths[:n_active]
        if self.filter_online:
            cut_lens = torch.minimum(ep_lens, self._first_exceed[:n_active])
            keep_mask = (
                (~self._ever_fail[:n_active])
                & (self._max_force[:n_active] <= self.max_force)
                & self._reached_first[:n_active]
                & (cut_lens > 0)
            )
            keep_idx = torch.nonzero(keep_mask, as_tuple=False).squeeze(-1)
        else:
            cut_lens = ep_lens
            keep_idx = torch.arange(n_active, device=ep_lens.device)

        if keep_idx.numel() == 0:
            self._specs = []
            return [], 0

        kept_cut = cut_lens[keep_idx]
        kept_orig = ep_lens[keep_idx]
        max_len = int(kept_cut.max().item())

        # Bulk GPU->CPU transfer for kept episodes only.
        keep_idx_cpu = keep_idx.cpu().tolist()
        cut_cpu = kept_cut.cpu().tolist()
        cpu_bufs = {k: v[keep_idx, :max_len].cpu().numpy() for k, v in self.buffers.items()}
        trimmed = (kept_cut < kept_orig).unsqueeze(-1)
        term_idx = kept_cut.clamp(max=self.max_steps - 1)
        final_rp = torch.where(trimmed, self.buffers["root_pose"][keep_idx, term_idx], self._final_root_pose[keep_idx]).cpu().numpy()
        final_qp = torch.where(trimmed, self.buffers["qpos"][keep_idx, term_idx], self._final_qpos[keep_idx]).cpu().numpy()

        payloads: list[dict] = []
        successes = 0
        assert self._goal_first is not None and self._goal_final is not None
        for row_i, (orig_i, ep_len) in enumerate(zip(keep_idx_cpu, cut_cpu)):
            ep = {k: cpu_bufs[k][row_i, :ep_len] for k in cpu_bufs}
            ep["success_once"] = bool(ep["success"].any())
            ep["fail_once"] = bool(ep["fail"].any())
            ep["success_at_end"] = bool(ep["success"][-1])
            ep["fail_at_end"] = bool(ep["fail"][-1])
            ep["goal_first"] = self._goal_first[orig_i]
            ep["goal_final"] = self._goal_final[orig_i]
            ep["final_root_pose"] = final_rp[row_i]
            ep["final_qpos"] = final_qp[row_i]
            ep["spec"] = self._specs[orig_i]
            ep["seed"] = self._batch_seed
            successes += int(ep["success_once"])
            payloads.append(ep)

        self._specs = []
        return payloads, successes


def build_collect_env(
    cfg: CollectConfig,
    num_envs: int,
    rows: list[tuple[str, int]],
    grasp_data: Optional[Dict[str, Dict[str, torch.Tensor]]] = None,
    include_extra_qvel: bool = False,
) -> gym.Env:
    """Create the gym-wrapped :class:`ReverseGraspCollectEnv`."""
    return gym.make(
        "ReverseGraspCollect-v1",
        num_envs=num_envs,
        rows=rows,
        data_path=cfg.data_path,
        obj_dir=cfg.obj_dir,
        grasp_data=grasp_data,
        include_extra_qvel=include_extra_qvel,
        robot_uids="shadowhand",
        control_mode=cfg.control_mode,
        obs_mode="state_dict",
        render_mode=None,
        render_backend="none",
        sim_backend="physx_cuda",
        reconfiguration_freq=0,
    )
