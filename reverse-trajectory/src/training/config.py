"""Run configuration, TOML persistence and GPU device selection.

Composes the environment, wandb and TensorBoard sections, derives the batch shape
and iteration count, and keeps ``current_log_dir`` / wandb / TensorBoard
directories in sync with ``save_root_dir`` and ``exp_name``.

This module is intentionally torch-free at import time so that ``scripts/train.py``
can parse the CLI and export ``CUDA_VISIBLE_DEVICES`` before CUDA is initialised.
"""

import os
import sys
import time
from dataclasses import asdict, dataclass, field
from os.path import join as path_join
from pathlib import Path
from typing import Any, Dict, Literal, Optional, Sequence, Union

import toml


# ---------------------------------------------------------------------------
# GPU selection via CUDA_VISIBLE_DEVICES
# ---------------------------------------------------------------------------


def apply_device_selection(device_id: str, *, strict: bool = True) -> None:
    """Export ``CUDA_VISIBLE_DEVICES`` and verify it can still take effect.

    ``CUDA_VISIBLE_DEVICES`` is read by the CUDA driver the first time a device
    is initialised (the first CUDA allocation). Setting it afterwards is silently
    ignored, so this helper imports ``torch`` lazily and raises if CUDA is
    already initialised.

    Args:
        device_id: Comma-separated GPU ids, e.g. ``"0"`` or ``"0,1"``.
        strict: Raise instead of warn when CUDA is already initialised.

    Raises:
        RuntimeError: If CUDA was already initialised, so the setting would be
            ignored.
    """
    os.environ["NVIDIA_VISIBLE_DEVICES"] = device_id
    os.environ["CUDA_VISIBLE_DEVICES"] = device_id

    if "torch" not in sys.modules:
        return
    import torch

    if not torch.cuda.is_initialized():
        return

    message = (
        f"CUDA is already initialised, so CUDA_VISIBLE_DEVICES={device_id!r} will be "
        "ignored and the process stays on the GPUs it already opened. Parse the CLI "
        "before anything allocates on the GPU; see scripts/train.py for the "
        "required import order."
    )
    if strict:
        raise RuntimeError(message)
    print(f"warning: {message}", file=sys.stderr)


# ---------------------------------------------------------------------------
# Base dataclass & TOML helper
# ---------------------------------------------------------------------------


@dataclass
class BaseConfig:
    """Base class for all config sections with TOML persistence."""

    @property
    def __dict__(self):
        return asdict(self)

    def save_to_toml(self, file_path: Union[str, Path]):
        """Write this config to a TOML file, adding the suffix if missing."""
        file_path = Path(file_path)
        if file_path.suffix != ".toml":
            file_path = file_path.with_suffix(".toml")
        with open(file_path, "w") as f:
            toml.dump(vars(self), f)
        return file_path


# ---------------------------------------------------------------------------
# Config sections
# ---------------------------------------------------------------------------


@dataclass
class EnvConfig(BaseConfig):
    """Everything handed to ``gym.make`` when the environment is built."""

    env_id: str = "ReverseGrasp-v1"
    """Registered environment id."""
    robot_uids: str = "shadowhand"
    """Robot UID; only ``shadowhand`` is supported by this env."""
    control_mode: str = "pd_joint_delta_root_vel"
    """Control mode for finger joints and floating palm velocity."""
    obs_mode: str = field(default="state_dict", metadata={"help": "Observation mode for the environment."})
    """Observation mode. ``state_dict`` keeps observations as a named dict."""
    render_mode: str = field(default="rgb_array", metadata={"help": "Render mode for the environment."})
    """Render mode, e.g. ``rgb_array`` or ``human``."""
    sim_backend: str = field(default="physx_cuda", metadata={"help": "Simulation backend for the environment."})
    """Simulation backend; ``physx_cuda`` for GPU simulation."""
    enhanced_determinism: bool = field(default=False, metadata={"help": "Enable enhanced determinism in the environment."})
    """Whether to force deterministic simulation."""
    data_path: Optional[str] = None
    """Path to the grasp ``.pt`` file; ``None`` uses the bundled demo dataset."""
    obj_dir: Optional[str] = None
    """Path to the object ``meshdata`` directory; ``None`` uses the bundled demo meshes."""


@dataclass
class WandbConfig(BaseConfig):
    """Weights & Biases settings.

    ``mode`` defaults to ``"offline"`` so a run writes its local ``wandb``
    directory without contacting a server. Set it to ``"online"`` (and supply
    ``key`` / ``host`` if you use a self-hosted instance) to upload.
    """

    mode: str = "offline"
    """``"offline"`` writes only to ``dir``; ``"online"`` uploads to the server."""
    anonymous: Optional[str] = field(default=None, metadata={"help": "optional, defaults to None"})
    """Anonymous mode: one of ``must``, ``allow`` or ``never``."""
    key: Optional[str] = None
    """API key. ``None`` reuses the credentials already stored by ``wandb login``."""
    relogin: bool = False
    """Whether to force a fresh login with ``key``."""
    host: Optional[str] = None
    """Server URL. ``None`` uses the public wandb server."""
    project: str = "reverse-trajectory"
    """Project name."""
    entity: Optional[str] = None
    """Team (entity) that owns the project."""
    sync_tensorboard: bool = False
    """Whether wandb mirrors TensorBoard logs."""
    name: Optional[str] = None
    """Run name. Filled in from ``exp_name`` by :class:`Config`."""
    group: str = "PPO"
    """Group used to organise runs."""
    tags: Optional[Sequence[str]] = field(default_factory=lambda: ["ppo"])
    """Tags for filtering runs."""
    dir: Optional[str] = None
    """Directory for the local ``wandb`` files."""
    save_code: bool = False
    """Whether wandb snapshots the code that produced the run."""
    config: Optional[Dict[str, Any]] = None
    """Extra key/value pairs recorded as the run config."""

    def __setattr__(self, name, value):
        if name == "tags":
            self.set_tags(value)
        else:
            super().__setattr__(name, value)

    def set_tags(self, tags: Union[Sequence[str], str]):
        """Accept either a comma-separated string or a sequence of tags."""
        if isinstance(tags, str):
            tags = None if tags == "" else [tag.strip() for tag in tags.split(",")]
        super().__setattr__("tags", tags)


@dataclass
class TensorboardConfig(BaseConfig):
    """TensorBoard settings."""

    log_dir: str = "logs"
    """Directory for the event files."""


# ---------------------------------------------------------------------------
# Top-level run configuration
# ---------------------------------------------------------------------------


@dataclass
class Config(BaseConfig):
    """Full configuration for one PPO run, parsed from the command line by ``tyro``."""

    save_root_dir: Union[str, Path] = "runs"
    """Directory holding one subdirectory per run."""
    writer: Optional[Literal["wandb", "tensorboard", "both", "none"]] = field(
        default="wandb", metadata={"help": "one of: wandb, tensorboard, both, none"}
    )
    """Which logger to enable. Defaults to ``wandb``, which runs offline unless
    ``--wandb.mode online`` is passed. ``none`` disables both sinks."""
    wandb: WandbConfig = field(default_factory=WandbConfig)
    """Weights & Biases settings."""
    tensorboard: TensorboardConfig = field(default_factory=TensorboardConfig)
    """TensorBoard settings."""
    env: EnvConfig = field(default_factory=EnvConfig)
    """Environment settings."""
    exp_name: Optional[str] = field(default=None, metadata={"help": "optional, defaults to env id + script + seed + timestamp"})
    """Run name, also used as the log subdirectory."""
    suffix: Optional[str] = None
    """Extra suffix appended to ``exp_name``."""
    seed: int = 1
    """Random seed."""
    torch_deterministic: bool = False
    """Whether to set ``torch.backends.cudnn.deterministic``."""
    cuda: bool = True
    """Whether to use CUDA when available."""
    device_id: str = field(default="0", metadata={"help": "optional, defaults to '0'"})
    """Comma-separated GPU ids to expose via ``CUDA_VISIBLE_DEVICES``."""
    capture_video: bool = True
    """Whether to record evaluation rollouts to mp4."""
    save_train_video_freq: Optional[int] = None
    """Record a training rollout every N iterations; ``None`` disables it."""
    save_model: bool = True
    """Whether to write checkpoints into ``current_log_dir/ckpt``."""
    save_code: bool = True
    """Whether to snapshot Python source files into ``current_log_dir/code_snapshot``."""
    evaluate: bool = False
    """Only evaluate ``checkpoint``; do not train."""
    checkpoint: Optional[str] = None
    """Checkpoint to resume from, or to evaluate."""
    model: Literal["transformer", "mlp"] = "transformer"
    """Policy backbone: ``transformer`` or ``mlp``."""
    mlp_shared_backbone: bool = False
    """For ``model="mlp"``, share the hidden MLP backbone between actor and critic."""
    mlp_norm: Literal["none", "layernorm", "rmsnorm", "groupnorm"] = "none"
    """For ``model="mlp"``, normalisation layer after each hidden linear layer."""
    mlp_activation: str = "ReLU"
    """For ``model="mlp"``, hidden activation function name in ``torch.nn``."""
    mlp_residual: bool = False
    """For ``model="mlp"``, add residual skip connections across hidden layers."""
    cudagraphs: bool = False
    """Capture policy inference and PPO updates with CUDA graphs (``env.step`` stays eager)."""

    total_timesteps: int = 72_000_000
    """Nominal timesteps; determines ``num_iterations`` (~8,789 iters ≈ 243M actual steps ≈ 8h at ~8.4k SPS)."""
    learning_rate: float = 1e-4
    """Optimiser learning rate."""
    num_train_envs: int = 1024
    """Parallel training environments."""
    num_eval_envs: int = 8
    """Parallel evaluation environments."""
    partial_reset: bool = True
    """Reset individual training envs on termination instead of waiting for the
    whole batch."""
    eval_partial_reset: bool = False
    """Same, for the evaluation envs; off so every eval episode runs to the limit."""
    num_steps: int = 8
    """Rollout length per iteration; resampled from ``[5, 50)`` each iteration."""
    num_eval_steps: int = 200
    """Evaluation rollout length."""
    reconfiguration_freq: Optional[int] = None
    """How often to rebuild the scene during training (only when ``partial_reset=False``)."""
    reconfigure_iter_freq: Optional[int] = None
    """Manually trigger ``envs.reset(options={'reconfigure': True})`` every N iterations
    (compatible with ``partial_reset=True``); ``None`` disables it."""
    eval_reconfiguration_freq: Optional[int] = 1
    """Rebuild the eval scene on every reset so objects are re-randomised."""
    anneal_lr: bool = False
    """Whether to cosine-anneal the learning rate down to ``min_learning_rate``."""
    min_learning_rate: float = 1e-5
    """Floor learning rate when ``anneal_lr=True``."""
    gamma: float = 0.8
    """Discount factor."""
    gae_lambda: float = 0.9
    """GAE lambda."""
    num_minibatches: int = 16
    """Number of minibatches per update."""
    update_epochs: int = 6
    """Number of epochs per update."""
    norm_adv: bool = True
    """Whether to normalise advantages."""
    clip_coef: float = 0.2
    """PPO surrogate clipping coefficient."""
    clip_vloss: bool = False
    """Whether to clip the value loss as well."""
    ent_coef: float = 5e-4
    """Entropy bonus coefficient."""
    vf_coef: float = 0.5
    """Value loss coefficient."""
    max_grad_norm: float = 1.0
    """Gradient clipping norm."""
    target_kl: Optional[float] = 0.1
    """Early-stop an update when approximate KL exceeds this; ``None`` disables it."""
    reward_scale: float = 2.0
    """Multiplier applied to environment rewards."""
    eval_freq: int = 40
    """Evaluate (and checkpoint) every N iterations."""
    finite_horizon_gae: bool = False
    """Use the finite-horizon GAE variant that normalises by ``sum(lambda**i)``."""

    current_log_dir: str = field(init=False)
    """Per-run log directory, derived from ``save_root_dir`` and ``exp_name``."""
    batch_size: int = field(init=False)
    """``num_train_envs * num_steps``."""
    minibatch_size: int = field(init=False)
    """``batch_size // num_minibatches``."""
    num_iterations: int = field(init=False)
    """``total_timesteps // batch_size``."""

    __init_finished: bool = False

    def __post_init__(self):
        """Derive the batch shape and select the GPU.

        ``apply_device_selection`` raises when CUDA is already initialised: a
        silently ignored ``CUDA_VISIBLE_DEVICES`` would run the job on the wrong
        GPU, which is worse than failing loudly here.
        """
        apply_device_selection(self.device_id)

        self.update_batch_size_info()
        self.__init_finished = True

        if not self.exp_name:
            exp_name = f"{self.env.env_id}**{Path(sys.argv[0]).stem}**{self.seed}**{time.strftime('%Y-%m-%d_%H-%M-%S')}"
            if self.suffix:
                exp_name += f"**{self.suffix}"
            self.exp_name = exp_name

        # Re-assign so the hooks below run and fill in the log directories.
        self.writer = self.writer
        self.save_root_dir = self.save_root_dir
        self.exp_name = self.exp_name

    def __setattr__(self, name, value):
        super().__setattr__(name, value)
        if not self.__init_finished:
            return
        match name:
            case "writer":
                self.set_writer(value)
            case "save_root_dir":
                self.set_save_root_dir(value)
            case "exp_name":
                self.set_exp_name(value)
            case "num_train_envs" | "num_steps" | "num_minibatches" | "total_timesteps":
                self.update_batch_size_info()

    def set_save_root_dir(self, value):
        if not value:
            return
        if self.exp_name:
            self.current_log_dir = path_join(self.save_root_dir, self.exp_name)
        if self.wandb:
            self.wandb.dir = self.current_log_dir
        if self.tensorboard:
            self.tensorboard.log_dir = path_join(self.current_log_dir, "tensorboard")

    def set_exp_name(self, value):
        if not value:
            return
        self.current_log_dir = path_join(self.save_root_dir, self.exp_name)
        if self.wandb:
            self.wandb.dir = self.current_log_dir
            self.wandb.name = self.exp_name
        if self.tensorboard:
            self.tensorboard.log_dir = path_join(self.current_log_dir, "tensorboard")

    def set_writer(self, value):
        """Enable exactly the sinks named by ``writer`` and disable the rest."""
        if self.writer is None:
            return
        if self.writer == "none":
            self.wandb = None
            self.tensorboard = None
            return
        if self.writer in ("wandb", "both"):
            if self.wandb is None:
                self.wandb = WandbConfig()
            self.wandb.dir = self.current_log_dir
            self.wandb.name = self.exp_name
        else:
            self.wandb = None
        if self.writer in ("tensorboard", "both"):
            if self.tensorboard is None:
                self.tensorboard = TensorboardConfig()
            self.tensorboard.log_dir = path_join(self.current_log_dir, "tensorboard")
        else:
            self.tensorboard = None

    def update_batch_size_info(self):
        """Recompute the derived batch shape and iteration count.

        ``minibatch_size`` is floored at 2 because a single-sample batch has an
        undefined variance, which would corrupt the observation normaliser.
        """
        self.batch_size = int(self.num_train_envs * self.num_steps)
        self.minibatch_size = max(2, int(self.batch_size // self.num_minibatches))
        self.num_iterations = self.total_timesteps // self.batch_size
