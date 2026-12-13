"""Reusable CUDA Graph capture/replay wrapper for PyTorch callables.

SAPIEN's PhysX physics ``env.step()`` cannot be captured inside a CUDA graph
(``cudaErrorStreamCaptureUnsupported``).  To still remove Python/kernel-launch
overhead from the PyTorch side, wrap the policy inference and PPO update
functions separately with :class:`CUDAGraphRunner` while keeping ``env.step()``
eager.

Example::

    from src.utils import CUDAGraphRunner

    policy_step = CUDAGraphRunner(agent.get_action_and_value, enabled=True)
    action, logprob, entropy, value = policy_step(obs)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Optional

import torch


def _contains_cuda_tensor(tree: Any) -> bool:
    if isinstance(tree, torch.Tensor):
        return tree.is_cuda
    if isinstance(tree, dict):
        return any(_contains_cuda_tensor(v) for v in tree.values())
    if isinstance(tree, (tuple, list)):
        return any(_contains_cuda_tensor(v) for v in tree)
    return False


def _shape_key(tree: Any) -> Any:
    """Build a hashable signature of tensor shapes, dtypes and devices."""
    if isinstance(tree, torch.Tensor):
        return (tuple(tree.shape), tree.dtype, tree.device)
    if isinstance(tree, dict):
        return tuple((k, _shape_key(v)) for k, v in tree.items())
    if isinstance(tree, list):
        return ("list", tuple(_shape_key(v) for v in tree))
    if isinstance(tree, tuple):
        return ("tuple", tuple(_shape_key(v) for v in tree))
    return tree


def _clone_tree(tree: Any, *, detach: bool = True) -> Any:
    """Recursively clone tensors in nested dicts/lists/tuples."""
    if isinstance(tree, torch.Tensor):
        t = tree.detach().clone() if detach else tree.clone()
        return t.requires_grad_(tree.requires_grad and not detach)
    if isinstance(tree, dict):
        return {k: _clone_tree(v, detach=detach) for k, v in tree.items()}
    if isinstance(tree, list):
        return [_clone_tree(v, detach=detach) for v in tree]
    if isinstance(tree, tuple):
        return tuple(_clone_tree(v, detach=detach) for v in tree)
    return tree


def _copy_tree_(dst: Any, src: Any) -> None:
    """Copy tensors from ``src`` into pre-allocated ``dst`` buffers in-place."""
    if isinstance(dst, torch.Tensor):
        dst.copy_(src)
    elif isinstance(dst, dict):
        for k, v in dst.items():
            _copy_tree_(v, src[k])
    elif isinstance(dst, (list, tuple)):
        for d, s in zip(dst, src):
            _copy_tree_(d, s)


@dataclass
class _CapturedGraph:
    graph: torch.cuda.CUDAGraph
    static_args: tuple
    static_kwargs: dict
    static_out: Any


class CUDAGraphRunner:
    """Capture and replay a PyTorch callable with CUDA Graphs.

    Handles nested ``dict``/``tuple``/``list`` tensor inputs and outputs,
    caches one graph per ``(_graph_tag, input_shapes)`` signature using a shared
    CUDA graph memory pool, and falls back to eager execution when disabled,
    running on CPU, or once ``max_cached_graphs`` is reached.

    Args:
        fn: Callable to wrap. Must not perform CPU-GPU syncs (e.g. ``.item()``)
            or dynamic host control flow inside the captured body.
        enabled: When ``False``, calls ``fn`` eagerly with zero overhead.
        warmup: Warmup iterations on a side stream before capturing a new shape.
            ``3`` is recommended when ``fn`` includes an optimiser step so state
            tensors and cuBLAS/cuDNN workspaces are allocated beforehand.
        max_cached_graphs: Cap on distinct ``(tag, shape)`` graphs cached;
            further unseen shapes fall back to eager execution.
        clone_outputs: If ``True``, clone output tensors after every replay so
            callers can safely retain references across calls.
        pool: Optional shared memory pool handle from
            ``torch.cuda.graph_pool_handle()``. If omitted, a private pool is
            created lazily on first capture.
    """

    def __init__(
        self,
        fn: Callable[..., Any],
        *,
        enabled: bool = True,
        warmup: int = 3,
        max_cached_graphs: int = 64,
        clone_outputs: bool = False,
        pool: Optional[tuple] = None,
    ) -> None:
        self.fn = fn
        self.enabled = enabled and torch.cuda.is_available()
        self.warmup = max(1, int(warmup))
        self.max_cached_graphs = int(max_cached_graphs)
        self.clone_outputs = clone_outputs
        self._pool = pool
        self._cache: dict[Any, _CapturedGraph] = {}

    @property
    def num_captured(self) -> int:
        """Number of distinct ``(tag, shape)`` graphs currently cached."""
        return len(self._cache)

    def reset(self) -> None:
        """Drop all cached graphs so future calls re-capture."""
        self._cache.clear()

    def _capture(self, key: Any, args: tuple, kwargs: dict) -> _CapturedGraph:
        static_args = _clone_tree(args, detach=True)
        static_kwargs = _clone_tree(kwargs, detach=True)

        if self._pool is None:
            self._pool = torch.cuda.graph_pool_handle()

        # PyTorch requires warmup on a non-default stream synchronised with the
        # current stream so lazy allocations (cuBLAS/cuDNN, optimiser state)
        # happen outside the graph capture.
        side_stream = torch.cuda.Stream()
        side_stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side_stream):
            for _ in range(self.warmup):
                self.fn(*static_args, **static_kwargs)
        torch.cuda.current_stream().wait_stream(side_stream)

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, pool=self._pool):
            static_out = self.fn(*static_args, **static_kwargs)
        # Capture records kernels without executing them; replay once so
        # static_out holds valid values for this first call.
        graph.replay()

        entry = _CapturedGraph(
            graph=graph,
            static_args=static_args,
            static_kwargs=static_kwargs,
            static_out=static_out,
        )
        self._cache[key] = entry
        return entry

    def __call__(self, *args: Any, _graph_tag: Any = None, **kwargs: Any) -> Any:
        if not self.enabled or not (_contains_cuda_tensor(args) or _contains_cuda_tensor(kwargs)):
            return self.fn(*args, **kwargs)

        key = (_graph_tag, _shape_key(args), _shape_key(kwargs))
        entry = self._cache.get(key)
        if entry is None:
            if len(self._cache) >= self.max_cached_graphs:
                return self.fn(*args, **kwargs)
            entry = self._capture(key, args, kwargs)
            out = entry.static_out
        else:
            _copy_tree_(entry.static_args, args)
            _copy_tree_(entry.static_kwargs, kwargs)
            entry.graph.replay()
            out = entry.static_out

        return _clone_tree(out, detach=False) if self.clone_outputs else out
