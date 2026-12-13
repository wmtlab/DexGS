#!/usr/bin/env python
"""PPO training for reverse-trajectory dexterous grasping.

The environment starts every episode from a recorded DexGraspNet grasp and
rewards the hand for retracting, opening and settling away from the object.  The
learned policy is therefore the *reverse* of an approach-and-grasp trajectory.

Import order is load-bearing
----------------------------
``--device-id`` works by exporting ``CUDA_VISIBLE_DEVICES``, which the CUDA
driver only honours until the first CUDA allocation.  ``training`` is torch-free
by design, so this script parses the CLI *before* importing torch:

    import tyro
    from src.training import Config  # torch-free
    args = tyro.cli(Config)                         # exports CUDA_VISIBLE_DEVICES
    import torch                                    # only now

``src.training.config.apply_device_selection`` raises instead of letting a
mis-ordered import silently pin the run to the wrong GPU.

Examples
--------
python scripts/train.py --num-train-envs 64 --total-timesteps 10240
python scripts/train.py --num-train-envs 1024 --writer both
python scripts/train.py --evaluate --checkpoint runs/<run>/ckpt/ckpt_40.pt
"""

# fmt: off
from __future__ import annotations
import math
import random
import shutil
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, Optional
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import gymnasium as gym
import numpy as np
import tyro
from src.training import Config
args = tyro.cli(Config)  # must run before torch is imported; see the module docstring
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.optim as optim  # noqa: E402
from src.models import DictTransformerPolicy, MlpPolicy  # noqa: E402
from src.training import Logger  # noqa: E402
from src.utils import CUDAGraphRunner, ManiSkillVectorEnv  # noqa: E402
# fmt: on


def build_policy(args: Config, obs_spec: Dict[str, torch.Tensor], action_space) -> nn.Module:
    """Instantiate the policy selected by ``args.model``."""
    if args.model == "transformer":
        return DictTransformerPolicy(obs_spec, action_space, d_model=64, nhead=2, num_layers=1, action_std=0.0)
    if args.model == "mlp":
        return MlpPolicy(
            obs_spec,
            action_space,
            hidden_dims=(512, 512, 256, 256),
            activation=args.mlp_activation,
            action_std=0.0,
            shared_backbone=args.mlp_shared_backbone,
            norm=args.mlp_norm,
            residual=args.mlp_residual,
        )
    raise ValueError(f"Unsupported model: {args.model!r}")


def set_seed(seed: int) -> None:
    """Seed python, numpy and torch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def setup_envs(args: Config):
    """Build the train and eval vector envs.

    Args:
        args: parsed run configuration.

    Returns:
        ``(train_envs, eval_envs)``; ``train_envs`` is ``None`` when
        ``args.evaluate`` is set.
    """
    # Importing the task module registers "ReverseGrasp-v1" with gymnasium.
    import src.tasks  # noqa: F401

    env_kwargs = vars(args.env)
    eval_envs = gym.make(
        args.env.env_id,
        num_envs=args.num_eval_envs,
        reconfiguration_freq=args.eval_reconfiguration_freq,
        **env_kwargs,
    )
    if args.evaluate:
        assert args.checkpoint is not None, "A checkpoint must be given when --evaluate is set."
        train_envs = None
    else:
        train_envs = gym.make(
            args.env.env_id,
            num_envs=args.num_train_envs,
            reconfiguration_freq=args.reconfiguration_freq,
            **env_kwargs,
        )

    if args.capture_video:
        from mani_skill.utils.wrappers.record import RecordEpisode

        current_log_dir = Path(args.current_log_dir)
        eval_videos_dir = current_log_dir / "eval_videos"
        if args.evaluate:
            eval_videos_dir = eval_videos_dir / Path(args.checkpoint).stem
        elif args.save_train_video_freq and train_envs is not None:
            def save_video_trigger(x: int) -> bool:
                return (x // args.num_steps) % args.save_train_video_freq == 0

            train_envs = RecordEpisode(
                train_envs,
                output_dir=current_log_dir / "train_videos",
                save_trajectory=False,
                save_video_trigger=save_video_trigger,
                max_steps_per_video=args.num_steps,
                video_fps=30,
            )
        print(f"Saving eval videos to {eval_videos_dir}")
        eval_envs = RecordEpisode(
            eval_envs,
            output_dir=eval_videos_dir,
            save_trajectory=True,
            trajectory_name="trajectory",
            max_steps_per_video=args.num_eval_steps,
            video_fps=30,
        )

    if train_envs is not None:
        train_envs = ManiSkillVectorEnv(
            train_envs,
            args.num_train_envs,
            ignore_terminations=not args.partial_reset,
            record_metrics=True,
            record_rewards=True,
        )
    eval_envs = ManiSkillVectorEnv(
        eval_envs,
        args.num_eval_envs,
        ignore_terminations=not args.eval_partial_reset,
        record_metrics=True,
        record_rewards=True,
    )
    return train_envs, eval_envs


def _per_env_obs_spec(raw_obs: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    """Drop the leading ``num_envs`` axis so each entry is the per-env feature shape."""
    return {k: torch.zeros(v.shape[1:]) for k, v in raw_obs.items()}


def compute_gae(
    rewards: torch.Tensor,
    values: torch.Tensor,
    dones: torch.Tensor,
    next_value: torch.Tensor,
    next_done: torch.Tensor,
    final_values: torch.Tensor,
    gamma: float,
    gae_lambda: float,
    finite_horizon: bool = False,
) -> torch.Tensor:
    """Generalised advantage estimation over a ``[T, N]`` rollout.

    ``final_values`` carries the bootstrap value for envs that terminated inside
    the rollout, so a truncated episode is not credited with the value of the
    freshly reset state.
    """
    num_steps = rewards.shape[0]
    advantages = torch.zeros_like(rewards)
    lastgaelam = 0
    lam_coef_sum = reward_term_sum = value_term_sum = 0.0
    for t in reversed(range(num_steps)):
        if t == num_steps - 1:
            next_not_done = 1.0 - next_done
            nextvalues = next_value
        else:
            next_not_done = 1.0 - dones[t + 1]
            nextvalues = values[t + 1]
        real_next_values = next_not_done * nextvalues + final_values[t]

        if finite_horizon:
            # Normalise the lambda-weighted sum by sum(lambda**i) instead of 1-lambda.
            if t == num_steps - 1:
                lam_coef_sum = reward_term_sum = value_term_sum = 0.0
            lam_coef_sum = lam_coef_sum * next_not_done
            reward_term_sum = reward_term_sum * next_not_done
            value_term_sum = value_term_sum * next_not_done
            lam_coef_sum = 1 + gae_lambda * lam_coef_sum
            reward_term_sum = gae_lambda * gamma * reward_term_sum + lam_coef_sum * rewards[t]
            value_term_sum = gae_lambda * gamma * value_term_sum + gamma * real_next_values
            advantages[t] = (reward_term_sum + value_term_sum) / lam_coef_sum - values[t]
        else:
            delta = rewards[t] + gamma * real_next_values - values[t]
            advantages[t] = lastgaelam = delta + gamma * gae_lambda * next_not_done * lastgaelam
    return advantages


def _save_code_snapshot(log_dir: Path) -> Path:
    """Copy Python source files into ``<log_dir>/code_snapshot`` for reproducibility."""
    project_root = Path(__file__).resolve().parent.parent
    snapshot_dir = log_dir / "code_snapshot"
    snapshot_dir.mkdir(parents=True, exist_ok=True)

    def _ignore(_dir: str, names: list[str]) -> set[str]:
        return {n for n in names if n in {"__pycache__", "assets", ".ruff_cache"} or n.endswith(".pyc")}

    shutil.copytree(project_root / "src", snapshot_dir / "src", ignore=_ignore, dirs_exist_ok=True)
    scripts_dst = snapshot_dir / "scripts"
    scripts_dst.mkdir(exist_ok=True)
    for src in (project_root / "scripts").iterdir():
        if src.suffix in {".py", ".sh"}:
            shutil.copy2(src, scripts_dst / src.name)
    return snapshot_dir


def main(args: Config):
    set_seed(args.seed)
    torch.backends.cudnn.deterministic = args.torch_deterministic

    logger = Logger(args, log_console=True)
    print("--" * 20)
    print(f"log dir      : {logger.current_log_dir}")
    print(f"writer       : {args.writer}")
    args.save_to_toml(Path(logger.current_log_dir) / "config.toml")
    print(f"config saved : {Path(logger.current_log_dir) / 'config.toml'}")
    if args.save_code:
        snapshot_dir = _save_code_snapshot(Path(logger.current_log_dir))
        print(f"code saved   : {snapshot_dir}")
    print("--" * 20)

    envs, eval_envs = setup_envs(args)
    device = torch.device("cuda" if torch.cuda.is_available() and args.cuda else "cpu")

    save_model_dir: Optional[Path] = None
    if args.save_model:
        save_model_dir = Path(logger.current_log_dir) / "ckpt"
        save_model_dir.mkdir(parents=True, exist_ok=True)

    if args.evaluate:
        agent = build_policy(args, _per_env_obs_spec(eval_envs.base_env._init_raw_obs_dict), eval_envs.single_action_space).to(device)
        agent.load_state_dict(torch.load(args.checkpoint, map_location=device)["model"])
        evaluate(agent, args, eval_envs, logger, global_step=0)
        eval_envs.close()
        logger.close()
        return

    assert isinstance(envs.single_action_space, gym.spaces.Box), "only continuous action spaces are supported"
    num_envs = args.num_train_envs
    # The rollout length is resampled every iteration, so freeze the iteration
    # count here; recomputing it from a long rollout would yield zero.
    num_iterations = args.num_iterations

    obs_spec = _per_env_obs_spec(envs.base_env._init_raw_obs_dict)
    agent = build_policy(args, obs_spec, envs.single_action_space).to(device)
    use_cudagraphs = args.cudagraphs and device.type == "cuda"
    lr = torch.tensor(args.learning_rate, device=device) if use_cudagraphs else args.learning_rate
    optimizer = optim.RAdam(agent.parameters(), lr=lr, capturable=use_cudagraphs)

    graph_pool = torch.cuda.graph_pool_handle() if use_cudagraphs else None

    def _rollout_forward(obs: Dict[str, torch.Tensor]):
        with torch.no_grad():
            return agent.get_action_and_value(obs)

    def _ppo_update_step(
        mb_obs: Dict[str, torch.Tensor],
        mb_actions: torch.Tensor,
        mb_logprobs: torch.Tensor,
        mb_values: torch.Tensor,
        mb_advantages: torch.Tensor,
        mb_returns: torch.Tensor,
    ):
        _, newlogprob, entropy, newvalue = agent.get_action_and_value(mb_obs, mb_actions)
        logratio = newlogprob - mb_logprobs
        ratio = logratio.exp()

        with torch.no_grad():
            approx_kl = ((ratio - 1) - logratio).mean()
            clipfrac = ((ratio - 1.0).abs() > args.clip_coef).float().mean()

        pg_loss = torch.max(-mb_advantages * ratio, -mb_advantages * torch.clamp(ratio, 1 - args.clip_coef, 1 + args.clip_coef)).mean()

        newvalue = newvalue.view(-1)
        if args.clip_vloss:
            v_unclipped = (newvalue - mb_returns) ** 2
            v_clipped = mb_values + torch.clamp(newvalue - mb_values, -args.clip_coef, args.clip_coef)
            v_loss = 0.5 * torch.max(v_unclipped, (v_clipped - mb_returns) ** 2).mean()
        else:
            v_loss = 0.5 * ((newvalue - mb_returns) ** 2).mean()

        entropy_loss = entropy.mean()
        loss = pg_loss - args.ent_coef * entropy_loss + v_loss * args.vf_coef
        optimizer.zero_grad(set_to_none=False)
        loss.backward()
        nn.utils.clip_grad_norm_(agent.parameters(), args.max_grad_norm)
        optimizer.step()
        return pg_loss.detach(), v_loss.detach(), entropy_loss.detach(), approx_kl, clipfrac

    rollout_policy = CUDAGraphRunner(_rollout_forward, enabled=use_cudagraphs, warmup=2, pool=graph_pool)
    ppo_update = CUDAGraphRunner(_ppo_update_step, enabled=use_cudagraphs, warmup=3, max_cached_graphs=128, pool=graph_pool)

    if args.checkpoint:
        agent.load_state_dict(torch.load(args.checkpoint, map_location=device)["model"])
        print(f"resumed from {args.checkpoint}")

    print(f"device        : {device}")
    print(f"model         : {args.model}")
    print(f"cudagraphs    : {use_cudagraphs}")
    print(f"num_envs      : {num_envs}")
    print(f"num_eval_envs : {args.num_eval_envs}")
    print(f"action dim    : {int(np.prod(envs.single_action_space.shape))}")
    print(f"obs keys      : {len(obs_spec)}")
    print(f"iterations    : {num_iterations}")

    low = torch.as_tensor(envs.single_action_space.low, device=device, dtype=torch.float32)
    high = torch.as_tensor(envs.single_action_space.high, device=device, dtype=torch.float32)

    def clip_action(action: torch.Tensor) -> torch.Tensor:
        return torch.clamp(action.detach(), low, high)

    next_obs, _ = envs.reset(seed=args.seed)
    next_done = torch.zeros(num_envs, device=device)
    global_step = 0
    start_time = time.time()

    for iteration in range(1, num_iterations + 1):
        if args.reconfigure_iter_freq and iteration > 1 and (iteration - 1) % args.reconfigure_iter_freq == 0:
            reconfig_start = time.time()
            next_obs, _ = envs.reset(options={"reconfigure": True})
            next_done.zero_()
            print(f"reconfigured train envs at iter {iteration} in {time.time() - reconfig_start:.2f}s")

        # Evaluate and checkpoint periodically (including iteration 1).
        if (iteration - 1) % args.eval_freq == 0:
            evaluate(agent, args, eval_envs, logger, global_step)
            if args.save_model:
                save_path = save_model_dir / f"ckpt_{iteration}.pt"
                torch.save(
                    {
                        "model": agent.state_dict(),
                        "optimizer": optimizer.state_dict(),
                        "iteration": iteration,
                        "global_step": global_step,
                    },
                    save_path,
                )
                print(f"model saved to {save_path}")

        if args.anneal_lr:
            progress = (iteration - 1.0) / max(1, num_iterations - 1)
            lr_now = args.min_learning_rate + 0.5 * (args.learning_rate - args.min_learning_rate) * (1.0 + math.cos(math.pi * progress))
            if use_cudagraphs:
                optimizer.param_groups[0]["lr"].fill_(lr_now)
            else:
                optimizer.param_groups[0]["lr"] = lr_now

        # The rollout length is resampled every iteration so the value function
        # does not overfit a single horizon.
        args.num_steps = int(np.random.randint(5, 50))
        num_steps = args.num_steps
        # Only the rollout shape changes; ``num_iterations`` stays frozen.
        batch_size = num_steps * num_envs
        minibatch_size = max(2, batch_size // args.num_minibatches)

        obs_buf = {k: torch.zeros((num_steps, num_envs, *v.shape), device=device) for k, v in obs_spec.items()}
        actions = torch.zeros((num_steps, num_envs, *envs.single_action_space.shape), device=device)
        logprobs = torch.zeros((num_steps, num_envs), device=device)
        rewards = torch.zeros((num_steps, num_envs), device=device)
        dones = torch.zeros((num_steps, num_envs), device=device)
        values = torch.zeros((num_steps, num_envs), device=device)
        final_values = torch.zeros((num_steps, num_envs), device=device)

        agent.eval()
        rollout_start = time.time()
        for step in range(num_steps):
            global_step += num_envs
            for k in obs_buf:
                obs_buf[k][step] = next_obs[k]
            dones[step] = next_done

            action, logprob, _, value = rollout_policy(next_obs)
            values[step] = value.flatten()
            actions[step] = action
            logprobs[step] = logprob

            next_obs, reward, terminations, truncations, infos = envs.step(clip_action(action))
            next_done = torch.logical_or(terminations, truncations).to(torch.float32)
            rewards[step] = reward.view(-1) * args.reward_scale

            if "final_info" in infos:
                done_mask = infos["_final_info"]
                train_metrics = {f"train/{k}": v[done_mask].float() for k, v in infos["final_info"]["episode"].items()}
                logger.log(train_metrics, global_step, False, wait=False)
                with torch.no_grad():
                    final_obs = infos["final_observation"]
                    idx = torch.arange(num_envs, device=device)[done_mask]
                    final_values[step, idx] = agent.get_value({k: v[done_mask] for k, v in final_obs.items()}).view(-1)
        rollout_time = time.time() - rollout_start

        with torch.no_grad():
            next_value = agent.get_value(next_obs).reshape(-1)
            advantages = compute_gae(rewards, values, dones, next_value, next_done, final_values, args.gamma, args.gae_lambda, args.finite_horizon_gae)
            returns = advantages + values

        b_obs = {k: v.reshape((num_steps * num_envs,) + v.shape[2:]) for k, v in obs_buf.items()}
        b_actions = actions.reshape((num_steps * num_envs,) + envs.single_action_space.shape)
        b_logprobs = logprobs.reshape(-1)
        b_values = values.reshape(-1)
        b_advantages = advantages.reshape(-1)
        b_returns = returns.reshape(-1)
        if args.norm_adv:
            b_advantages = (b_advantages - b_advantages.mean()) / (b_advantages.std() + 1e-8)

        b_inds = np.arange(batch_size)
        clipfracs = []
        agent.train()
        update_start = time.time()
        for epoch in range(args.update_epochs):
            if epoch > 0:
                agent.obs_rms_layer.eval()  # freeze the normaliser after the first epoch
            epoch_approx_kls = []
            np.random.shuffle(b_inds)
            rms_tag = "rms_train" if epoch == 0 else "rms_eval"
            for start_i in range(0, batch_size, minibatch_size):
                mb = b_inds[start_i : start_i + minibatch_size]
                pg_loss, v_loss, entropy_loss, approx_kl, clipfrac = ppo_update(
                    {k: v[mb] for k, v in b_obs.items()},
                    b_actions[mb],
                    b_logprobs[mb],
                    b_values[mb],
                    b_advantages[mb],
                    b_returns[mb],
                    _graph_tag=rms_tag,
                )
                clipfracs.append(clipfrac.item())
                approx_kl_val = approx_kl.item()
                epoch_approx_kls.append(approx_kl_val)
                if args.target_kl is not None and approx_kl_val > args.target_kl:
                    break

            if args.target_kl is not None and np.mean(epoch_approx_kls) > args.target_kl:
                break
        update_time = time.time() - update_start

        y_pred, y_true = b_values.cpu().numpy(), b_returns.cpu().numpy()
        var_y = np.var(y_true)
        explained_var = np.nan if var_y == 0 else 1 - np.var(y_true - y_pred) / var_y

        log_info = {
            "charts/learning_rate": float(optimizer.param_groups[0]["lr"]),
            "charts/args.num_steps": num_steps,
            "charts/SPS": int(global_step / (time.time() - start_time)),
            "losses/value_loss": v_loss.item(),
            "losses/policy_loss": pg_loss.item(),
            "losses/entropy": entropy_loss.item(),
            "losses/approx_kl": approx_kl.item(),
            "losses/clipfrac": float(np.mean(clipfracs)),
            "losses/explained_variance": explained_var,
            "charts/return": rewards.sum(0).mean().item(),
            "time/rollout_time": rollout_time,
            "time/update_time": update_time,
            "time/step": global_step,
        }
        logger.log(log_info, global_step, print_log=True, wait=True)
        print(
            f"iter {iteration}/{num_iterations}  steps={num_steps}  "
            f"return={log_info['charts/return']:+.4f}  "
            f"value={b_values.mean().item():+.4f}  "
            f"pg_loss={pg_loss.item():+.4f}  v_loss={v_loss.item():+.4f}  "
            f"entropy={entropy_loss.item():+.4f}  "
            f"rollout={rollout_time:.2f}s  update={update_time:.2f}s"
        )

    if args.save_model:
        save_path = save_model_dir / f"ckpt_{num_iterations}.pt"
        torch.save(
            {"model": agent.state_dict(), "optimizer": optimizer.state_dict(), "iteration": num_iterations, "global_step": global_step},
            save_path,
        )
        print(f"checkpoint   : {save_path}")

    envs.close()
    eval_envs.close()
    logger.close()
    print(f"done in {time.time() - start_time:.1f}s")


def evaluate(agent: nn.Module, args: Config, eval_envs, logger, global_step: int = 0) -> None:
    """Roll the greedy policy through ``eval_envs`` and log episode statistics.

    Args:
        agent: the policy to evaluate; its weights are used as-is.
        args: run configuration, for the evaluation length.
        eval_envs: the vector env built with ``eval_partial_reset``.
        logger: sink for the ``eval/*`` scalars.
        global_step: step number recorded alongside the metrics.
    """
    was_training = agent.training
    agent.eval()

    def _eval_action(obs: Dict[str, torch.Tensor]) -> torch.Tensor:
        with torch.no_grad():
            return agent.get_action(obs, deterministic=True)

    use_cudagraphs = args.cudagraphs and torch.cuda.is_available() and args.cuda
    eval_policy = CUDAGraphRunner(_eval_action, enabled=use_cudagraphs, warmup=2)

    eval_obs, _ = eval_envs.reset()
    eval_metrics = defaultdict(list)
    num_episodes = 0
    for _ in range(args.num_eval_steps):
        with torch.no_grad():
            eval_obs, _, _, _, eval_infos = eval_envs.step(eval_policy(eval_obs))
            if "final_info" in eval_infos:
                mask = eval_infos["_final_info"]
                num_episodes += mask.sum()
                for k, v in eval_infos["final_info"]["episode"].items():
                    eval_metrics[f"eval/{k}"].extend(v[mask].tolist())
    print(f"Evaluated {args.num_eval_steps * args.num_eval_envs} steps resulting in {num_episodes} episodes")
    logger.log(eval_metrics, global_step, True, wait=False)

    if was_training:
        agent.train()


if __name__ == "__main__":
    main(args)
