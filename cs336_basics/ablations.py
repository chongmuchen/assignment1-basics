"""Run §7.3 architecture ablations on TinyStories and export learning curves."""

import argparse
import json
from dataclasses import replace
from pathlib import Path

from .experiment_log import write_curves
from .tinystories import experiment_config, run_trial


def sweep(data_dir: Path, output_dir: Path, report_dir: Path, profile: str, device: str, lr: float) -> None:
    model, train = experiment_config(profile, device)
    train = replace(train, lr=lr, min_lr=lr / 10)
    baseline = "pre-norm-rope-swiglu"
    post_norm = "post-norm"
    no_pe = "nope"
    silu = "ungated-silu"
    no_norm_rates = (lr, 0.3 * lr, 0.1 * lr)
    no_norm = [f"no-rmsnorm-{rate:g}" for rate in no_norm_rates]
    model_without_norm = replace(model, normalization="none")
    variants = {
        baseline: (model, train),
        post_norm: (replace(model, normalization="post"), train),
        no_pe: (replace(model, use_rope=False), train),
        silu: (replace(model, feed_forward="silu", d_ff=4 * model.d_model), train),
    }
    variants.update(
        (name, (model_without_norm, replace(train, lr=rate, min_lr=rate / 10)))
        for name, rate in zip(no_norm, no_norm_rates, strict=True)
    )

    results = {}
    for name, (model_config, train_config) in variants.items():
        try:
            results[name] = run_trial(data_dir, output_dir, "tinystories", name, model_config, train_config)
        except FloatingPointError as error:
            results[name] = {"error": str(error)}

    report_dir.mkdir(parents=True, exist_ok=True)
    comparisons = {
        "rmsnorm": [baseline, *no_norm],
        "post-norm": [baseline, post_norm],
        "nope": [baseline, no_pe],
        "swiglu-silu": [baseline, silu],
    }
    for name, runs in comparisons.items():
        paths = [output_dir / run for run in runs if (output_dir / run / "metrics.jsonl").is_file()]
        if paths:
            write_curves(paths, report_dir / f"{name}.svg")
    summary = {"profile": profile, "base_lr": lr, "trials": results}
    (report_dir / "results.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data_dir", type=Path)
    parser.add_argument("output_dir", type=Path, help="directory for metrics and checkpoints")
    parser.add_argument("report_dir", type=Path, help="directory for curve SVGs and summary")
    parser.add_argument("--lr", type=float, required=True, help="baseline learning rate selected in §7.2")
    parser.add_argument("--profile", choices=("short", "mac", "course"), default="short")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    if not 0 < args.lr < float("inf"):
        parser.error("--lr must be finite and positive")
    sweep(**vars(args))


if __name__ == "__main__":
    main()
