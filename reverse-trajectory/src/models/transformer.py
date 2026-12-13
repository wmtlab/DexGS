"""A transformer actor-critic over ManiSkill's dict observations.

Every observation key becomes one token: a running normaliser, a linear
embedding and an RMSNorm.  Two learned special tokens are prepended -- one for
the policy head, one for the value head -- and masked so they cannot attend to
each other.  That keeps policy and critic in a single backbone while letting
them stay independent.

The policy head ends in ``tanh``, so actions come out in ``[-1, 1]`` and are
clipped to the environment's action space by the trainer.  ``action_scale`` and
``action_min`` are registered as buffers so the checkpoint carries the action
bounds, but they are deliberately *not* applied -- the reference run trained
without the rescaling.
"""

from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Normal

from .normalizer import RunningMeanStd


def orthogonal_init(layer: nn.Linear, std: float = 0.5, bias_const: float = 0.0) -> nn.Linear:
    """Orthogonally initialise ``layer`` in place and return it."""
    torch.nn.init.orthogonal_(layer.weight, std)
    if layer.bias is not None:
        torch.nn.init.constant_(layer.bias, bias_const)
    return layer


class DictTransformerPolicy(nn.Module):
    """Actor-critic whose backbone is a transformer over observation tokens.

    Args:
        obs_spec: per-env observation shapes, ``{key: tensor with no batch axis}``.
        action_space: the environment's single action space; used for the output
            dimension and for the ``action_scale``/``action_min`` buffers.
        d_model: token width.
        nhead: attention heads; must divide ``d_model``.
        num_layers: transformer encoder layers.
        action_std: initial log standard deviation of the action distribution.
    """

    def __init__(self, obs_spec: Dict[str, torch.Tensor], action_space, d_model=64, nhead=2, num_layers=1, action_std=0.0):
        super().__init__()
        obs_spec_dict: Dict = obs_spec

        high, low = action_space.high, action_space.low
        self.register_buffer("action_scale", torch.from_numpy(high - low).float())
        self.register_buffer("action_min", torch.from_numpy(low).float())

        self.obs_rms_layer = nn.ModuleDict(
            {k: RunningMeanStd(v.shape[0], epsilon=1e-5, per_channel=False, norm_only=False) for k, v in obs_spec_dict.items()}
        )
        self.embed_layers = nn.ModuleDict(
            {
                k: nn.Sequential(
                    self.obs_rms_layer[k],
                    orthogonal_init(nn.Linear(v.shape[0], d_model)),
                    nn.RMSNorm(d_model),
                )
                for k, v in obs_spec_dict.items()
            }
        )

        self.action_token = nn.Parameter(torch.zeros(d_model))
        self.value_token = nn.Parameter(torch.ones(d_model))
        encoder_layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead, dim_feedforward=d_model * 2, batch_first=True, dropout=0.0, norm_first=False)
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers, norm=nn.RMSNorm(d_model))
        mask = torch.zeros(seq_len := 2 + len(self.embed_layers), seq_len, dtype=torch.bool)
        mask[0, 1] = True  # the action token cannot see the value token
        mask[1, 0] = True  # and vice versa
        self.register_buffer("mask", mask)

        action_dof = int(np.prod(action_space.shape))
        self.action_mean_layer = nn.Sequential(
            orthogonal_init(nn.Linear(d_model, action_dof), std=0.01 * np.sqrt(2)),
            nn.Tanh(),
        )
        self.critic = nn.Sequential(
            orthogonal_init(nn.Linear(d_model, d_model // 2)),
            orthogonal_init(nn.Linear(d_model // 2, 1)),
        )
        self.action_logstd = nn.Parameter(torch.ones(1, action_dof) * action_std)

    def encode_obs(self, obs_dict: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """Embed every observation key into a token and run the transformer.

        Returns:
            ``action`` and ``value`` features, both ``(batch, d_model)``.
        """
        token_embeddings = [layer(obs_dict[name]) for name, layer in self.embed_layers.items()]
        action_token = self.action_token.expand_as(token_embeddings[0])
        value_token = self.value_token.expand_as(token_embeddings[0])
        tokens = torch.stack([action_token, value_token] + token_embeddings, dim=1)
        encoded = self.transformer(tokens, mask=self.mask, is_causal=False)
        return dict(action=encoded[:, 0], value=encoded[:, 1])

    def get_value(self, obs: Dict[str, torch.Tensor]) -> torch.Tensor:
        return self.critic(self.encode_obs(obs)["value"])

    def get_action(self, obs: Dict[str, torch.Tensor], deterministic: bool = True) -> torch.Tensor:
        """Sample (or take the mean of) an action in ``[-1, 1]``."""
        action_mean = self.action_mean_layer(self.encode_obs(obs)["action"])
        if deterministic:
            return action_mean
        probs = Normal(action_mean, torch.exp(self.action_logstd).expand_as(action_mean), validate_args=False)
        return probs.rsample()

    def get_action_and_value(
        self, obs: Dict[str, torch.Tensor], action: torch.Tensor = None
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return ``(action, log_prob, entropy, value)`` for a PPO update."""
        encoded = self.encode_obs(obs)
        action_mean = self.action_mean_layer(encoded["action"])
        probs = Normal(action_mean, torch.exp(self.action_logstd).expand_as(action_mean), validate_args=False)
        if action is None:
            action = probs.rsample()
        return action, probs.log_prob(action).sum(1), probs.entropy().sum(1), self.critic(encoded["value"])
