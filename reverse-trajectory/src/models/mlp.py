"""An MLP actor-critic over ManiSkill's dict observations.

Normalises each observation key with :class:`~src.models.RunningMeanStd`,
concatenates them in a fixed key order, and feeds the flat vector into separate
(or optionally shared) actor and critic MLPs.  Exposes the same interface as
:class:`~src.models.DictTransformerPolicy` so ``scripts/train.py``
can swap between them with ``--model mlp``.
"""

from typing import Dict, Literal, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Normal
from torch.nn.modules import activation as torch_activation

from .normalizer import RunningMeanStd
from .transformer import orthogonal_init


class _ResidualBlock(nn.Module):
    """Linear -> optional norm -> activation with a residual skip connection."""

    def __init__(self, in_dim: int, out_dim: int, norm_layer: nn.Module | None, activation_fn: type[nn.Module]):
        super().__init__()
        layers: list[nn.Module] = [orthogonal_init(nn.Linear(in_dim, out_dim))]
        if norm_layer is not None:
            layers.append(norm_layer)
        layers.append(activation_fn())
        self.block = nn.Sequential(*layers)
        self.skip = nn.Identity() if in_dim == out_dim else orthogonal_init(nn.Linear(in_dim, out_dim, bias=False))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.skip(x) + self.block(x)


class MlpPolicy(nn.Module):
    """MLP actor-critic over dict observations (dual-tower by default).

    Args:
        obs_spec: per-env observation shapes, ``{key: tensor with no batch axis}``.
        action_space: the environment's single action space; used for the output
            dimension and for the ``action_scale``/``action_min`` buffers.
        hidden_dims: hidden layer widths for the actor/critic MLP(s).
        activation: name of an activation class in ``torch.nn``.
        action_std: initial log standard deviation of the action distribution.
        shared_backbone: if ``True``, actor and critic share the hidden layers;
            if ``False`` (default), they use separate towers.
        norm: optional normalisation layer placed after each hidden linear layer
            (``"none"``, ``"layernorm"``, ``"rmsnorm"``, or ``"groupnorm"``).
        residual: if ``True``, add residual skip connections across hidden layers.
    """

    def __init__(
        self,
        obs_spec: Dict[str, torch.Tensor],
        action_space,
        hidden_dims: Sequence[int] = (512, 512, 256, 256),
        activation: str = "ReLU",
        action_std: float = 0.0,
        shared_backbone: bool = False,
        norm: Literal["none", "layernorm", "rmsnorm", "groupnorm"] = "none",
        residual: bool = False,
    ):
        super().__init__()
        activation_fn = getattr(torch_activation, activation, None)
        if activation_fn is None:
            raise KeyError(f"Unsupported activation function: {activation}")

        high, low = action_space.high, action_space.low
        self.register_buffer("action_scale", torch.from_numpy(high - low).float())
        self.register_buffer("action_min", torch.from_numpy(low).float())

        self.obs_keys = list(obs_spec.keys())
        self.obs_rms_layer = nn.ModuleDict(
            {k: RunningMeanStd(v.shape[0], epsilon=1e-5, per_channel=False, norm_only=False) for k, v in obs_spec.items()}
        )
        obs_dim = sum(int(v.shape[0]) for v in obs_spec.values())
        action_dof = int(np.prod(action_space.shape))

        def _make_norm(width: int) -> nn.Module | None:
            if norm == "none":
                return None
            if norm == "layernorm":
                return nn.LayerNorm(width)
            if norm == "rmsnorm":
                return nn.RMSNorm(width)
            if norm == "groupnorm":
                groups = 16 if width % 16 == 0 else 8
                return nn.GroupNorm(num_groups=groups, num_channels=width)
            raise ValueError(f"Unsupported norm: {norm!r}")

        def _build_backbone() -> nn.Sequential:
            layers: list[nn.Module] = []
            in_dim = obs_dim
            for width in hidden_dims:
                if residual:
                    layers.append(_ResidualBlock(in_dim, width, _make_norm(width), activation_fn))
                else:
                    layers.append(orthogonal_init(nn.Linear(in_dim, width)))
                    norm_layer = _make_norm(width)
                    if norm_layer is not None:
                        layers.append(norm_layer)
                    layers.append(activation_fn())
                in_dim = width
            return nn.Sequential(*layers)

        last_dim = hidden_dims[-1] if hidden_dims else obs_dim
        self.shared_backbone = shared_backbone
        if shared_backbone:
            self.backbone = _build_backbone()
            self.actor_mean = nn.Sequential(
                orthogonal_init(nn.Linear(last_dim, action_dof), std=0.01 * np.sqrt(2)),
                nn.Tanh(),
            )
            self.critic = orthogonal_init(nn.Linear(last_dim, 1), std=1.0)
        else:
            self.backbone = None
            self.actor_mean = nn.Sequential(
                _build_backbone(),
                orthogonal_init(nn.Linear(last_dim, action_dof), std=0.01 * np.sqrt(2)),
                nn.Tanh(),
            )
            self.critic = nn.Sequential(
                _build_backbone(),
                orthogonal_init(nn.Linear(last_dim, 1), std=1.0),
            )
        self.action_logstd = nn.Parameter(torch.ones(1, action_dof) * action_std)

    def encode_obs(self, obs_dict: Dict[str, torch.Tensor]) -> torch.Tensor:
        """Normalise every observation key and concatenate (plus shared backbone if enabled)."""
        flat = torch.cat([self.obs_rms_layer[k](obs_dict[k]) for k in self.obs_keys], dim=-1)
        return self.backbone(flat) if self.backbone is not None else flat

    def get_value(self, obs: Dict[str, torch.Tensor]) -> torch.Tensor:
        return self.critic(self.encode_obs(obs))

    def get_action(self, obs: Dict[str, torch.Tensor], deterministic: bool = True) -> torch.Tensor:
        """Sample (or take the mean of) an action in ``[-1, 1]``."""
        action_mean = self.actor_mean(self.encode_obs(obs))
        if deterministic:
            return action_mean
        probs = Normal(action_mean, torch.exp(self.action_logstd).expand_as(action_mean), validate_args=False)
        return probs.rsample()

    def get_action_and_value(
        self, obs: Dict[str, torch.Tensor], action: torch.Tensor = None
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return ``(action, log_prob, entropy, value)`` for a PPO update."""
        feat = self.encode_obs(obs)
        action_mean = self.actor_mean(feat)
        probs = Normal(action_mean, torch.exp(self.action_logstd).expand_as(action_mean), validate_args=False)
        if action is None:
            action = probs.rsample()
        return action, probs.log_prob(action).sum(1), probs.entropy().sum(1), self.critic(feat)
