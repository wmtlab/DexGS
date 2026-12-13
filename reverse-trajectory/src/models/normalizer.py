"""Running mean/variance normalisation for observation tensors.

The statistics live in registered buffers so they travel with the model
checkpoint, and the layer can be frozen by switching the module to eval mode.
"""

import torch
import torch.nn as nn


class RunningMeanStd(nn.Module):
    """Per-feature running mean and variance, applied as ``(x - mean) / std``.

    Args:
        insize: number of features.
        epsilon: added to the variance before the square root.
        per_channel: if true, ``insize`` is a shape and the statistics are reduced
            over every axis but the channel axis (unsupported for 1-D inputs).
        norm_only: skip the mean subtraction and only divide by the std.
    """

    def __init__(self, insize: int, epsilon: float = 1e-5, per_channel: bool = False, norm_only: bool = False):
        super().__init__()
        self.insize = insize
        self.epsilon = epsilon
        self.norm_only = norm_only
        self.per_channel = per_channel
        if per_channel:
            if len(self.insize) == 3:
                self.axis = [0, 2, 3]
            if len(self.insize) == 2:
                self.axis = [0, 2]
            if len(self.insize) == 1:
                self.axis = [0]
            in_size = self.insize[0]
        else:
            self.axis = [0]
            in_size = insize

        self.register_buffer("running_mean", torch.zeros(in_size, dtype=torch.float64))
        self.register_buffer("running_var", torch.ones(in_size, dtype=torch.float64))
        self.register_buffer("count", torch.ones((), dtype=torch.float64))

    def _update_mean_var_count_from_moments(self, mean, var, count, batch_mean, batch_var, batch_count):
        """Parallel (Chan) combination of two mean/variance estimates."""
        delta = batch_mean - mean
        tot_count = count + batch_count

        new_mean = mean + delta * batch_count / tot_count
        m_a = var * count
        m_b = batch_var * batch_count
        M2 = m_a + m_b + delta**2 * count * batch_count / tot_count
        new_var = M2 / tot_count
        return new_mean, new_var, tot_count

    def forward(self, input: torch.Tensor, denorm: bool = False) -> torch.Tensor:
        """Normalise ``input``, updating the statistics first while training.

        The batch variance is the *biased* estimator on purpose: ``torch.var``
        defaults to ``unbiased=True``, which is ``0/0 = NaN`` for a batch of one
        sample.  A single-sample minibatch then poisons ``running_var`` and every
        later forward pass returns NaN.
        """
        if self.training:
            mean = input.mean(self.axis)
            var = input.var(self.axis, unbiased=False)
            new_mean, new_var, tot_count = self._update_mean_var_count_from_moments(
                self.running_mean, self.running_var, self.count, mean, var, input.size()[0]
            )
            # Update registered buffers in-place so captured CUDA graphs share
            # the same memory addresses across train and eval replays.
            self.running_mean.copy_(new_mean)
            self.running_var.copy_(new_var)
            self.count.copy_(tot_count)

        if self.per_channel:
            if len(self.insize) == 3:
                current_mean = self.running_mean.view([1, self.insize[0], 1, 1]).expand_as(input)
                current_var = self.running_var.view([1, self.insize[0], 1, 1]).expand_as(input)
            elif len(self.insize) == 2:
                current_mean = self.running_mean.view([1, self.insize[0], 1]).expand_as(input)
                current_var = self.running_var.view([1, self.insize[0], 1]).expand_as(input)
            else:
                current_mean = self.running_mean.view([1, self.insize[0]]).expand_as(input)
                current_var = self.running_var.view([1, self.insize[0]]).expand_as(input)
        else:
            current_mean = self.running_mean
            current_var = self.running_var

        if denorm:
            y = torch.clamp(input, min=-5.0, max=5.0)
            return torch.sqrt(current_var.float() + self.epsilon) * y + current_mean.float()
        if self.norm_only:
            return input / torch.sqrt(current_var.float() + self.epsilon)
        y = (input - current_mean.float()) / torch.sqrt(current_var.float() + self.epsilon)
        return torch.clamp(y, min=-5.0, max=5.0)
