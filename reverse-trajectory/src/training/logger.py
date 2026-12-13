"""Console/file/TensorBoard/wandb logging for a training run.

``Logger`` writes ``log.txt`` and prints coloured lines to the console, and
optionally forwards scalars to TensorBoard and wandb.  wandb defaults to offline
mode, so a run produces its local ``wandb`` directory without any network
access.
"""

import logging
import sys
from functools import wraps
from pathlib import Path
from threading import Thread
from typing import Any, Callable, Dict, Optional, TypeVar, Union

import numpy as np

from .config import Config, TensorboardConfig, WandbConfig

T = TypeVar("T")


def threaded(func: Callable[..., T]) -> Callable[..., Thread]:
    """Run ``func`` in a daemon thread and return the thread object."""

    @wraps(func)
    def wrapper(*args, **kwargs) -> Thread:
        thread = Thread(target=func, args=args, kwargs=kwargs, daemon=True)
        thread.start()
        return thread

    return wrapper


class CustomFormatter(logging.Formatter):
    """Colour-coded formatter for console output."""

    FORMATS = {
        logging.INFO: "\033[1;32m%(levelname)s\033[0m | %(message)s",
        logging.WARNING: "\033[1;33m%(levelname)s\033[0m | %(message)s",
        logging.ERROR: "\033[1;31m%(levelname)s\033[0m | %(message)s",
        logging.DEBUG: "\033[1;34m%(levelname)s\033[0m | %(message)s",
    }

    def format(self, record):
        formatter = logging.Formatter(self.FORMATS.get(record.levelno), datefmt="%Y-%m-%d %H:%M:%S")
        return formatter.format(record)


class Logger:
    """Unified logger for a run: ``log.txt`` plus optional TB/wandb sinks."""

    def __init__(self, config: Config, log_console: bool = False) -> None:
        self.config = config
        self.current_log_dir = Path(config.current_log_dir)
        self.current_log_dir.mkdir(parents=True, exist_ok=True)

        self._logger = logging.getLogger()
        self._logger.setLevel(logging.INFO)
        self._init_file_logger(self.current_log_dir / "log.txt")
        if log_console:
            self._init_console_logger()

        self.tb_writer = self._setup_tensorboard(config.tensorboard) if config.tensorboard else None
        self.wandb_run = self._setup_wandb(config.wandb) if config.wandb else None
        self.log_thread: Optional[Thread] = None

    def _init_file_logger(self, log_file: Union[str, Path]) -> None:
        """Attach the ``log.txt`` handler. Files get plain text, no ANSI colours."""
        file_handler = logging.FileHandler(log_file, encoding="utf-8")
        file_handler.setLevel(logging.INFO)
        file_handler.setFormatter(logging.Formatter("%(levelname)s | %(message)s"))
        self._logger.addHandler(file_handler)

    def _init_console_logger(self) -> None:
        """Attach the stdout handler."""
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setLevel(logging.INFO)
        console_handler.setFormatter(CustomFormatter())
        self._logger.addHandler(console_handler)

    def _setup_wandb(self, config: WandbConfig):
        """Initialise wandb; offline by default, so nothing is uploaded."""
        import wandb

        if config.mode == "online" and config.key:
            wandb.login(anonymous=config.anonymous, key=config.key, relogin=config.relogin, host=config.host)
        return wandb.init(
            entity=config.entity,
            project=config.project,
            dir=config.dir,
            name=config.name,
            group=config.group,
            tags=config.tags,
            sync_tensorboard=config.sync_tensorboard,
            mode=config.mode,
            save_code=config.save_code,
            config=config.config,
        )

    def _setup_tensorboard(self, config: TensorboardConfig):
        """Create the TensorBoard ``SummaryWriter``."""
        from torch.utils.tensorboard import SummaryWriter

        return SummaryWriter(log_dir=config.log_dir)

    def log(self, metrics: Dict[str, Any], step: Optional[int] = None, print_log: bool = False, wait: bool = False):
        """Record ``metrics``; pass ``wait=True`` to block until the write finishes."""
        if wait and self.log_thread:
            self.log_thread.join()
        self.log_thread = self._log(metrics, step, print_log)

    @threaded
    def _log(self, metrics: Dict[str, Any], step: Optional[int] = None, print_log: bool = False) -> None:
        """Write one metrics dict to every configured sink."""
        import torch  # imported lazily so that `import training` stays torch-free

        log_str = f"Step {step}:\n"
        for key, value in metrics.items():
            if isinstance(value, torch.Tensor):
                value = value.mean().item()
            elif isinstance(value, (list, tuple, np.ndarray)):
                value = np.mean(value)
            elif isinstance(value, (int, float)):
                value = float(value)

            if self.tb_writer:
                self.tb_writer.add_scalar(key, value, step)
            if self.wandb_run:
                import wandb

                wandb.log({key: value}, step=step)

            log_str += f"\t{key} = {value}\n"
        if print_log:
            self._logger.info(log_str.strip())

    def close(self) -> None:
        """Flush and close the sinks."""
        if self.log_thread:
            self.log_thread.join()
        if self.tb_writer:
            self.tb_writer.close()
        if self.wandb_run:
            self.wandb_run.finish()
