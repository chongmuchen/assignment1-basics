"""Save and restore model and optimizer state for training checkpoints."""

import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import IO, BinaryIO

import torch


type CheckpointFile = str | os.PathLike[str] | BinaryIO | IO[bytes]


def save_checkpoint(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    iteration: int,
    out: CheckpointFile,
) -> None:
    """Save all state needed to resume a training iteration."""
    checkpoint = {"model": model.state_dict(), "optimizer": optimizer.state_dict(), "iteration": iteration}
    if not isinstance(out, (str, os.PathLike)):
        torch.save(checkpoint, out)
        return

    destination = Path(out)
    staging = NamedTemporaryFile(dir=destination.parent, prefix=f".{destination.name}.", delete=False)
    staging_path = Path(staging.name)
    try:
        with staging:
            torch.save(checkpoint, staging)
        staging_path.replace(destination)
    finally:
        staging_path.unlink(missing_ok=True)


def load_checkpoint(src: CheckpointFile, model: torch.nn.Module, optimizer: torch.optim.Optimizer) -> int:
    """Restore the checkpoint to the model's and optimizer's current devices."""
    checkpoint = torch.load(src, map_location="cpu", weights_only=True)
    model.load_state_dict(checkpoint["model"])
    optimizer.load_state_dict(checkpoint["optimizer"])
    return checkpoint["iteration"]
