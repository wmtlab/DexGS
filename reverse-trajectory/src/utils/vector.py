"""A vector-env wrapper that records per-reward-term episode statistics.

ManiSkill ships ``mani_skill.vector.wrappers.gymnasium.ManiSkillVectorEnv``, which
tracks return and success.  Training the reverse task also needs the individual
reward terms (``rewards_verbose``) so the shaping can be inspected, and it needs
``success`` to be rewarded with the remaining episode budget so that a policy
that finishes early is not penalised.  This wrapper adds both.
"""

from __future__ import annotations

from collections import defaultdict
from typing import TYPE_CHECKING, Dict, List, Optional, Tuple, Union

import gymnasium as gym
import torch
from gymnasium.vector import VectorEnv

from mani_skill.utils.common import torch_clone_dict
from mani_skill.utils.structs.types import Array

if TYPE_CHECKING:
    from mani_skill.envs.sapien_env import BaseEnv


def _find_max_episode_steps(env) -> int:
    """Walk the wrapper chain for the episode limit.

    ``env.spec.max_episode_steps`` is ``None`` here: ManiSkill registers the limit
    on the ``TimeLimitWrapper`` it inserts, not on the gymnasium ``EnvSpec``.
    """
    cur = env
    while cur is not None:
        limit = getattr(cur, "_max_episode_steps", None)
        if limit is not None:
            return limit
        cur = getattr(cur, "env", None)
    raise RuntimeError("could not determine max_episode_steps from the environment")


class ManiSkillVectorEnv(VectorEnv):
    """Gymnasium vector env for a GPU-parallel ManiSkill environment.

    Args:
        env: an environment from ``gym.make``, or an id to pass to ``gym.make``.
        num_envs: number of parallel envs; only used when ``env`` is a string.
        auto_reset: whether to reset finished envs automatically.
        ignore_terminations: treat every episode as running to the time limit.
        record_metrics: attach ``episode`` statistics to ``info``.
        record_rewards: additionally break the return down per reward term.
    """

    def __init__(
        self,
        env: Union["BaseEnv", str],
        num_envs: int = None,
        auto_reset: bool = True,
        ignore_terminations: bool = False,
        record_metrics: bool = False,
        record_rewards: bool = False,
        **kwargs,
    ):
        if isinstance(env, str):
            self._env = gym.make(env, num_envs=num_envs, **kwargs)
        else:
            self._env = env
            num_envs = self.base_env.num_envs
        self.auto_reset = auto_reset
        self.ignore_terminations = ignore_terminations
        self.record_metrics = record_metrics
        self.record_rewards = record_metrics and record_rewards
        self.spec = self._env.spec
        self.max_episode_steps = _find_max_episode_steps(self._env)
        super().__init__(
            num_envs,
            self._env.get_wrapper_attr("single_observation_space"),
            self._env.get_wrapper_attr("single_action_space"),
        )
        if not self.ignore_terminations and auto_reset:
            assert (
                self.base_env.reconfiguration_freq == 0 or self.base_env.num_envs == 1
            ), "With partial resets, environment cannot be reconfigured automatically"

        if self.record_metrics:
            self.success_once = torch.zeros(self.num_envs, device=self.base_env.device, dtype=torch.bool)
            self.fail_once = torch.zeros(self.num_envs, device=self.base_env.device, dtype=torch.bool)
            self.returns = torch.zeros(self.num_envs, device=self.base_env.device, dtype=torch.float32)
        if self.record_rewards:
            self.rewards_verbose: Dict[str, torch.Tensor] = defaultdict(
                lambda: torch.zeros(self.num_envs, device=self.base_env.device, dtype=torch.float32)
            )

    @property
    def device(self):
        return self.base_env.device

    @property
    def base_env(self) -> "BaseEnv":
        return self._env.unwrapped

    @property
    def unwrapped(self):
        return self.base_env

    def _reset_stats(self, mask: Optional[torch.Tensor] = None) -> None:
        """Zero the running episode statistics, for all envs or just ``mask``."""
        if not self.record_metrics:
            return
        if mask is None:
            self.success_once[:] = False
            self.fail_once[:] = False
            self.returns[:] = 0
            if self.record_rewards:
                for v in self.rewards_verbose.values():
                    v[:] = 0
            return
        self.success_once[mask] = False
        self.fail_once[mask] = False
        self.returns[mask] = 0
        if self.record_rewards:
            for v in self.rewards_verbose.values():
                v[mask] = 0

    def reset(self, *, seed: Optional[Union[int, List[int]]] = None, options: Optional[dict] = None):
        obs, info = self._env.reset(seed=seed, options=options)
        if options and "env_idx" in options:
            mask = torch.zeros(self.num_envs, dtype=bool, device=self.base_env.device)
            mask[options["env_idx"]] = True
            self._reset_stats(mask)
        else:
            self._reset_stats()
        return obs, info

    def _accumulate_rewards(self) -> None:
        """Add this step's ``rewards_verbose`` terms to the running totals."""
        if not self.record_rewards:
            return
        rewards_verbose: Dict[str, torch.Tensor] = self.base_env.get_wrapper_attr("rewards_verbose")
        if not rewards_verbose:
            self.record_rewards = False
            return
        for k, v in rewards_verbose.items():
            self.rewards_verbose[k] += v.float()

    def _build_episode_info(self) -> dict:
        """Snapshot the running statistics as this episode's summary."""
        episode_info = dict()
        episode_info["episode_len"] = self.base_env.elapsed_steps.clone()
        if "success" in self._last_infos:
            self.success_once = self.success_once | self._last_infos["success"]
            episode_info["success_once"] = self.success_once.clone()
        if "fail" in self._last_infos:
            self.fail_once = self.fail_once | self._last_infos["fail"]
            episode_info["fail_once"] = self.fail_once.clone()

        # Credit a success with the steps it saved, so finishing early is not worse.
        if not self.ignore_terminations:
            bonus = self._last_infos["success"] * (self.max_episode_steps - episode_info["episode_len"])
            self.returns += bonus
        episode_info["return"] = self.returns.clone()
        episode_info["reward"] = episode_info["return"] / self.max_episode_steps
        if self.record_rewards:
            for k, v in self.rewards_verbose.items():
                if not self.ignore_terminations:
                    v += self._last_infos["success"] * (self.max_episode_steps - episode_info["episode_len"])
                episode_info[f"rewards/{k}"] = v / self.max_episode_steps
        return episode_info

    def step(self, actions: Union[Array, Dict]) -> Tuple[Array, Array, Array, Array, Dict]:
        obs, rew, terminations, truncations, infos = self._env.step(actions)
        self._accumulate_rewards()

        if self.record_metrics:
            self._last_infos = infos
            self.returns += rew
            episode_info = self._build_episode_info()

        if isinstance(terminations, bool):
            terminations = torch.tensor([terminations], device=self.device)

        if self.ignore_terminations:
            terminations[:] = False
            if self.record_metrics:
                if "success" in infos:
                    episode_info["success_at_end"] = infos["success"].clone()
                if "fail" in infos:
                    episode_info["fail_at_end"] = infos["fail"].clone()
        if self.record_metrics:
            infos["episode"] = episode_info

        dones = torch.logical_or(terminations, truncations)
        if dones.any() and self.auto_reset:
            final_obs = torch_clone_dict(obs)
            env_idx = torch.arange(0, self.num_envs, device=self.device)[dones]
            final_info = torch_clone_dict(infos)
            obs, infos = self.reset(options=dict(env_idx=env_idx))
            infos["final_observation"] = final_obs
            infos["final_info"] = final_info
            infos["_final_info"] = dones
            infos["_final_observation"] = dones
            infos["_elapsed_steps"] = dones
        return obs, rew, terminations, truncations, infos

    def close(self):
        return self._env.close()

    def call(self, name: str, *args, **kwargs):
        """Forward a method call to the wrapped environment."""
        return getattr(self._env, name)(*args, **kwargs)
