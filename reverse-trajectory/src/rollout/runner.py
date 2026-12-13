"""Policy loading and batched rollout collection."""

from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
import time
import tomllib
from pathlib import Path
from typing import Dict

import torch

from ..models import DictTransformerPolicy, MlpPolicy
from .config import CollectConfig, EpisodeSpec
from .env import ReverseGraspCollectEnv, RolloutRecordWrapper, build_collect_env
from .storage import EpisodeSink, file_metadata


def build_policy(
    state: dict[str, torch.Tensor],
    checkpoint_path: str | Path,
    obs_spec: Dict[str, torch.Tensor],
    action_space,
):
    """Reconstruct the exact policy architecture using ``config.toml`` + checkpoint shapes."""
    keys = list(state)
    if any(k.startswith("embed_layers.") for k in keys):
        policy = DictTransformerPolicy(obs_spec, action_space, d_model=64, nhead=2, num_layers=1)
        policy.load_state_dict(state)
        return policy

    run_cfg: dict = {}
    ckpt = Path(checkpoint_path)
    for candidate in (ckpt.parent / "config.toml", ckpt.parent.parent / "config.toml"):
        if candidate.is_file():
            with open(candidate, "rb") as f:
                run_cfg = tomllib.load(f)
            break

    shared = any(k.startswith("backbone.") for k in keys)
    residual = any(".skip." in k for k in keys)

    if shared:
        if residual:
            idxs = sorted({int(k.split(".")[1]) for k in state if k.startswith("backbone.") and k.endswith(".block.0.weight")})
            hidden_dims = tuple(int(state[f"backbone.{i}.block.0.weight"].shape[0]) for i in idxs)
        else:
            ws = sorted((int(k.split(".")[1]), v) for k, v in state.items() if k.startswith("backbone.") and k.endswith(".weight") and v.ndim == 2)
            hidden_dims = tuple(int(v.shape[0]) for _, v in ws)
    else:
        ws = sorted((int(k.split(".")[2]), v) for k, v in state.items() if k.startswith("actor_mean.0.") and k.endswith(".weight") and v.ndim == 2)
        hidden_dims = tuple(int(v.shape[0]) for _, v in (ws if "actor_mean.1.weight" in state else ws[:-1]))

    norm = run_cfg.get("mlp_norm")
    if norm is None:
        has_norm = any(k.startswith(("backbone.", "actor_mean.0.")) and k.endswith(".weight") and v.ndim == 1 for k, v in state.items())
        norm = "layernorm" if has_norm else "none"

    is_legacy_dual = not shared and "actor_mean.1.weight" not in state
    activation = run_cfg.get("mlp_activation") or ("Tanh" if is_legacy_dual else "ReLU")

    # Remap legacy dual-tower keys (pre-backbone split) to current MlpPolicy layout.
    adapted = state
    if is_legacy_dual:
        last_actor = max(int(k.split(".")[2]) for k in state if k.startswith("actor_mean.0.") and k.endswith(".weight"))
        last_critic = max(int(k.split(".")[1]) for k in state if k.startswith("critic.") and k.endswith(".weight"))
        adapted = {}
        for k, v in state.items():
            if k.startswith(f"actor_mean.0.{last_actor}."):
                adapted[f"actor_mean.1.{k.split('.')[-1]}"] = v
            elif k.startswith(f"critic.{last_critic}."):
                adapted[f"critic.1.{k.split('.')[-1]}"] = v
            elif k.startswith("critic."):
                adapted[f"critic.0.{k[len('critic.'):]}"] = v
            else:
                adapted[k] = v

    policy = MlpPolicy(
        obs_spec,
        action_space,
        hidden_dims=hidden_dims,
        activation=activation,
        shared_backbone=shared,
        norm=norm,
        residual=residual,
    )
    policy.load_state_dict(adapted)
    return policy


def collect(
    cfg: CollectConfig,
    specs: list[EpisodeSpec],
    grasp_table: dict[str, dict] | None = None,
) -> list[str]:
    """Run all ``specs`` through one reused PhysX env and stream episodes to HDF5."""
    if not specs:
        return []

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt_state = torch.load(cfg.checkpoint, map_location=device, weights_only=False)["model"]
    needs_extra_qvel = "obs_rms_layer.extra/qvel.running_mean" in ckpt_state

    # Group by (code, grasp_idx) so each scene reconfigure can run all rollouts
    # in place without rebuilding PhysX (cuts reconfigure count by cfg.rollouts).
    grasp_groups: dict[tuple[str, int], list[EpisodeSpec]] = {}
    for spec in specs:
        grasp_groups.setdefault((spec.code, spec.grasp_idx), []).append(spec)
    unique_grasps = list(grasp_groups.values())

    # Reuse each scene across all rollouts whenever total episodes exceed num_envs;
    # only flatten all specs into a single pass when everything fits in one scene.
    # Each schedule entry: (need_reconfigure, scene_idx, num_scenes, rollout_idx, num_rollouts, specs)
    schedule: list[tuple[bool, int, int, int, int, list[EpisodeSpec]]] = []
    if len(specs) > cfg.num_envs and cfg.rollouts > 1:
        num_envs = min(cfg.num_envs, len(unique_grasps))
        num_scenes = (len(unique_grasps) + num_envs - 1) // num_envs
        for scene_i in range(num_scenes):
            group_chunk = unique_grasps[scene_i * num_envs : (scene_i + 1) * num_envs]
            max_r = max(len(g) for g in group_chunk)
            for r in range(max_r):
                round_specs = [g[r] for g in group_chunk if r < len(g)]
                schedule.append((r == 0, scene_i + 1, num_scenes, r + 1, max_r, round_specs))
        print(
            f"plan          : {len(unique_grasps):,} grasps -> {num_scenes} scene(s) x {cfg.rollouts} rollout(s) "
            f"= {len(schedule)} pass(es) (num_envs={num_envs})",
            flush=True,
        )
    else:
        num_envs = min(cfg.num_envs, len(specs))
        num_scenes = (len(specs) + num_envs - 1) // num_envs
        for scene_i in range(num_scenes):
            round_specs = specs[scene_i * num_envs : (scene_i + 1) * num_envs]
            schedule.append((True, scene_i + 1, num_scenes, 1, 1, round_specs))
        print(
            f"plan          : {len(unique_grasps):,} grasps ({len(specs):,} eps packed) -> "
            f"{num_scenes} scene(s) = {len(schedule)} pass(es) (num_envs={num_envs})",
            flush=True,
        )

    raw_env = build_collect_env(
        cfg,
        num_envs=num_envs,
        rows=[(s.code, s.grasp_idx) for s in schedule[0][5]],
        grasp_data=grasp_table,
        include_extra_qvel=needs_extra_qvel,
    )
    base_env = raw_env.unwrapped
    assert isinstance(base_env, ReverseGraspCollectEnv)

    # Read the TimeLimitWrapper cap from the wrapper chain.
    limit = None
    cur = raw_env
    while cur is not None:
        if (limit := getattr(cur, "_max_episode_steps", None)) is not None:
            break
        cur = getattr(cur, "env", None)
    if limit is None or int(limit) != cfg.max_steps:
        raise ValueError(f"env time limit is {limit}, but --max-steps is {cfg.max_steps}.")
    max_steps = int(limit)

    obs_spec = {k: torch.zeros(v.shape[1:]) for k, v in base_env._init_raw_obs_dict.items()}
    policy = build_policy(ckpt_state, cfg.checkpoint, obs_spec, base_env.single_action_space).to(device).eval()

    # Read base controller root velocity limits for optional L2 speed capping.
    root_ctrl = base_env.agent.controller.controllers["root_vel"]
    base_lin_lim = float(root_ctrl.config.root_linear_vel_upper)
    base_ang_lim = float(root_ctrl.config.root_angular_vel_upper)

    total_done = 0
    total_kept = 0
    t0 = time.time()
    with EpisodeSink(cfg, file_metadata(cfg, base_env), specs) as sink, ThreadPoolExecutor(max_workers=1) as io_pool:
        env = RolloutRecordWrapper(
            raw_env,
            max_steps=max_steps,
            filter_online=cfg.filter_online,
            max_force=cfg.max_force,
            max_dist=cfg.max_dist,
        )
        pending_write: Future | None = None
        for batch_idx, (need_reconfigure, scene_i, n_scenes, roll_i, n_rolls, batch_specs) in enumerate(schedule):
            b_start = time.time()
            if need_reconfigure:
                torch.cuda.empty_cache()
            # First batch already built its scene in gym.make(), so skip redundant reconfigure on batch 0.
            reconf = need_reconfigure and batch_idx > 0
            obs, _ = env.reset(seed=cfg.seed + batch_idx, options={"reconfigure": reconf, "specs": batch_specs})
            after_first_steps = torch.zeros(num_envs, dtype=torch.float32, device=base_env.device)
            with torch.no_grad():
                for _ in range(max_steps):
                    action = torch.clamp(policy.get_action(obs, deterministic=cfg.deterministic), -1.0, 1.0)
                    if cfg.root_lin_limit is not None or cfg.root_ang_limit is not None:
                        if cfg.limit_until_first_goal:
                            after_first_steps += base_env.move_to_first_goal.float()
                            # Ramp from 0 (capped) to 1 (uncapped) over 10 steps after reaching first goal.
                            release = (after_first_steps / 10.0).clamp(0.0, 1.0).unsqueeze(-1)
                        else:
                            release = None

                        if cfg.root_lin_limit is not None:
                            v = action[:, 24:27] * base_lin_lim
                            v_norm = v.norm(dim=-1, keepdim=True).clamp(min=1e-8)
                            v_capped = v * (cfg.root_lin_limit / v_norm).clamp(max=1.0)
                            v_out = v_capped if release is None else v_capped + release * (v - v_capped)
                            action[:, 24:27] = v_out / base_lin_lim
                        if cfg.root_ang_limit is not None:
                            w = action[:, 27:30] * base_ang_lim
                            w_norm = w.norm(dim=-1, keepdim=True).clamp(min=1e-8)
                            w_capped = w * (cfg.root_ang_limit / w_norm).clamp(max=1.0)
                            w_out = w_capped if release is None else w_capped + release * (w - w_capped)
                            action[:, 27:30] = w_out / base_ang_lim
                    obs, _, _, _, _ = env.step(action)
                    if env.all_done:
                        break
            payloads, batch_succ = env.collect_payloads()
            if pending_write is not None:
                pending_write.result()
            pending_write = io_pool.submit(sink.write_batch, payloads, batch_specs)
            total_done += len(batch_specs)
            total_kept += len(payloads)
            b_elapsed = time.time() - b_start
            print(
                f"[scene {scene_i}/{n_scenes} | rollout {roll_i}/{n_rolls}{' | reconf' if reconf else ''}] "
                f"+{len(payloads)}/{len(batch_specs)} kept ({batch_succ} succ) in {b_elapsed:.1f}s | "
                f"total {total_done}/{len(specs)} ({total_done / max(time.time() - t0, 1e-9):.1f} ep/s, kept {total_kept})",
                flush=True,
            )
        if pending_write is not None:
            pending_write.result()

    raw_env.close()
    return sink.written_paths
