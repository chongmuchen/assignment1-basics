"""Sweep learning rates and batch sizes, then sample a TinyStories completion (§7.2)."""

import argparse
import json
from dataclasses import replace
from pathlib import Path

from .experiment_log import write_curves
from .generate import generate_text
from .train import ModelConfig, TrainConfig, train


def experiment_config(profile, device):
    if profile == "short":
        model = ModelConfig(context_length=64, d_model=64, num_layers=2, num_heads=4, d_ff=192)
        config = TrainConfig(
            steps=60, batch_size=8, warmup=5, eval_every=10, eval_batches=4, eval_batch_size=8, device=device
        )
    else:
        model = ModelConfig()
        steps = 5000 if profile == "mac" else 40000
        config = TrainConfig(steps=steps, eval_every=100, eval_batch_size=8, device=device)
    return model, config


def run_trial(data_dir, output_dir, corpus, name, model_config, train_config):
    data_dir, output_dir = Path(data_dir), Path(output_dir)
    run_dir = output_dir / name
    train(
        data_dir / "tokens" / f"{corpus}_train.npy",
        data_dir / "tokens" / f"{corpus}_valid.npy",
        run_dir,
        model_config,
        train_config,
    )
    return json.loads((run_dir / "metrics.jsonl").read_text().splitlines()[-1])


def sweep(data_dir, output_dir, report_dir, profile, device):
    model, base = experiment_config(profile, device)
    report_dir.mkdir(parents=True, exist_ok=True)
    trials = {}
    lr_runs = []
    for lr in (0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 10.0):
        name = f"lr-{lr:g}"
        config = replace(base, lr=lr, min_lr=lr / 10)
        try:
            trials[name] = run_trial(data_dir, output_dir, "tinystories", name, model, config)
        except FloatingPointError as error:
            trials[name] = {"error": str(error)}
        if (output_dir / name / "metrics.jsonl").is_file():
            lr_runs.append(output_dir / name)
    best_name = min(
        (name for name in trials if "valid_loss" in trials[name]), key=lambda name: trials[name]["valid_loss"]
    )
    best_lr = float(best_name.removeprefix("lr-"))
    write_curves(lr_runs, report_dir / "learning-rate.svg")
    write_curves([run for run in lr_runs if float(run.name[3:]) <= 0.1], report_dir / "lower-learning-rates.svg")

    # Hold training tokens, validation windows and relative warmup constant.
    windows = 512 if profile == "short" else base.steps * base.batch_size
    batch_runs = []
    for batch in (1, 8, 32, 64, 128):
        name = f"batch-{batch}"
        steps = windows // batch
        config = replace(
            base,
            batch_size=batch,
            steps=steps,
            warmup=int(steps * base.warmup / base.steps),
            eval_every=max(1, steps // 6),
            lr=best_lr,
            min_lr=best_lr / 10,
        )
        trials[name] = run_trial(data_dir, output_dir, "tinystories", name, model, config)
        batch_runs.append(output_dir / name)
    write_curves(batch_runs, report_dir / "batch-size.svg")
    prompt = "Once upon a time"
    completion = generate_text(
        output_dir / best_name,
        data_dir / "bpe" / "tinystories",
        prompt,
        max_new_tokens=256,
        temperature=0.8,
        top_p=0.9,
        device=device,
    )
    (report_dir / "sample.txt").write_text(prompt + completion + "\n", encoding="utf-8")
    summary = {"profile": profile, "best_run": best_name, "best_lr": best_lr, "trials": trials}
    (report_dir / "results.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data_dir", type=Path)
    parser.add_argument("output_dir", type=Path, help="new directory for training checkpoints")
    parser.add_argument("report_dir", type=Path)
    parser.add_argument("--profile", choices=("short", "mac", "course"), default="short")
    parser.add_argument("--device", default="cpu")
    sweep(**vars(parser.parse_args()))


if __name__ == "__main__":
    main()
