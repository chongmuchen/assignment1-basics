"""Train a Transformer on 1-D .npy token arrays; run with python -m cs336_basics.train --help."""

import argparse
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch

from .adamw import AdamW
from .checkpointing import load_checkpoint, save_checkpoint
from .cross_entropy import cross_entropy
from .data_loading import get_batch
from .experiment_log import ExperimentLog
from .gradient_clipping import clip_gradients
from .lr_schedule import get_lr_cosine_schedule
from .transformer import FeedForward, Normalization, TransformerLM


@dataclass
class ModelConfig:
    vocab_size: int = 10000
    context_length: int = 256
    d_model: int = 512
    num_layers: int = 4
    num_heads: int = 16
    d_ff: int = 1344
    rope_theta: float = 10000.0
    normalization: Normalization = "pre"
    use_rope: bool = True
    feed_forward: FeedForward = "swiglu"
    tie_embeddings: bool = False


@dataclass
class TrainConfig:
    steps: int = 5000
    batch_size: int = 32
    lr: float = 0.001
    min_lr: float = 0.0001
    warmup: int = 100
    beta1: float = 0.9
    beta2: float = 0.95
    eps: float = 1e-8
    weight_decay: float = 0.1
    clip_norm: float = 1.0
    eval_every: int = 100
    eval_batches: int = 8
    eval_batch_size: int = 0  # Zero uses the training batch size.
    save_every: int = 1000
    seed: int = 42
    device: str = "cpu"


def open_tokens(path: Path, context_length: int) -> np.ndarray:
    tokens = np.load(path, mmap_mode="r", allow_pickle=False)
    if tokens.ndim != 1 or tokens.dtype.kind not in "iu" or len(tokens) <= context_length:
        raise ValueError(f"{path}: expected a 1-D integer array longer than the context length")
    return tokens


def batch_loss(model, data, batch_size, context_length, device):
    inputs, targets = get_batch(data, batch_size, context_length, device)
    logits = model(inputs)
    return cross_entropy(logits, targets)


@torch.no_grad()
def evaluate(model, data, config):
    # Use the same validation windows for every evaluation of a configuration.
    state = np.random.get_state()
    np.random.seed(config.seed)
    model.eval()
    try:
        losses = [
            batch_loss(model, data, config.eval_batch_size or config.batch_size, model.context_length, config.device)
            for _ in range(config.eval_batches)
        ]
        return torch.stack(losses).mean().item()
    finally:
        np.random.set_state(state)
        model.train()


def train(train_path, valid_path, run_dir, model_config, config, *, resume=False):
    if (
        min(
            config.steps,
            config.batch_size,
            config.eval_every,
            config.eval_batches,
            config.save_every,
        )
        < 1
    ):
        raise ValueError("steps, batch size, evaluation and checkpoint intervals must be positive")
    if config.eval_batch_size < 0:
        raise ValueError("evaluation batch size must be nonnegative")
    if not 0 <= config.warmup < config.steps or not 0 <= config.min_lr <= config.lr:
        raise ValueError("expected 0 <= warmup < steps and 0 <= min_lr <= lr")
    train_data = open_tokens(train_path, model_config.context_length)
    valid_data = open_tokens(valid_path, model_config.context_length)
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    config_path = run_dir / "config.json"
    checkpoint = run_dir / "checkpoint.pt"
    settings = {
        "model": asdict(model_config),
        "training": asdict(config),
        "train_data": str(Path(train_path).resolve()),
        "valid_data": str(Path(valid_path).resolve()),
    }
    settings["training"]["eval_batch_size"] = config.eval_batch_size or config.batch_size
    if resume:
        previous_settings = json.loads(config_path.read_text())
        previous_settings["model"] = asdict(ModelConfig(**previous_settings["model"]))
        previous = previous_settings["training"]
        previous["eval_batch_size"] = previous.get("eval_batch_size") or previous["batch_size"]
        if previous_settings != settings:
            raise ValueError("Resuming requires the original architecture, data and training settings")
    else:
        with config_path.open("x") as stream:
            json.dump(settings, stream, indent=2)

    torch.manual_seed(config.seed)
    model = TransformerLM(**asdict(model_config), device=config.device)
    optimizer = AdamW(
        model.parameters(),
        lr=config.lr,
        betas=(config.beta1, config.beta2),
        eps=config.eps,
        weight_decay=config.weight_decay,
    )
    completed = load_checkpoint(checkpoint, model, optimizer) if resume else 0
    log = ExperimentLog(run_dir, resume_step=completed if resume else None)
    for step in range(completed, config.steps):
        # Sampling by step also reproduces batch order when resuming a checkpoint.
        np.random.seed((config.seed + step) % 2**32)
        lr = get_lr_cosine_schedule(step, config.lr, config.min_lr, config.warmup, config.steps)
        for group in optimizer.param_groups:
            group["lr"] = lr
        optimizer.zero_grad(set_to_none=True)
        loss = batch_loss(model, train_data, config.batch_size, model.context_length, config.device)
        loss.backward()
        clip_gradients(model.parameters(), config.clip_norm)
        optimizer.step()
        completed = step + 1
        save_now = completed % config.save_every == 0 or completed == config.steps
        if completed == 1 or completed % config.eval_every == 0 or save_now:
            validation_loss = evaluate(model, valid_data, config)
            training_loss = loss.item()
            if not all(map(math.isfinite, (training_loss, validation_loss))):
                raise FloatingPointError(f"Nonfinite loss at step {completed}")
            row = log.append(
                step=completed,
                lr=lr,
                train_loss=training_loss,
                valid_loss=validation_loss,
                tokens=completed * config.batch_size * model.context_length,
            )
            print(json.dumps(row), flush=True)
        if save_now:
            save_checkpoint(model, optimizer, completed, checkpoint)
    return checkpoint


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("train_path", type=Path)
    parser.add_argument("valid_path", type=Path)
    parser.add_argument("run_dir", type=Path)
    for config_class in (ModelConfig, TrainConfig):
        for name, default in asdict(config_class()).items():
            option = "--" + name.replace("_", "-")
            if isinstance(default, bool):
                parser.add_argument(option, action=argparse.BooleanOptionalAction, default=default)
            else:
                parser.add_argument(option, type=type(default), default=default)
    parser.add_argument("--resume", action="store_true", help="continue from this run directory's checkpoint")
    args = parser.parse_args()
    model = ModelConfig(**{key: getattr(args, key) for key in asdict(ModelConfig())})
    config = TrainConfig(**{key: getattr(args, key) for key in asdict(TrainConfig())})
    train(args.train_path, args.valid_path, args.run_dir, model, config, resume=args.resume)


if __name__ == "__main__":
    main()
