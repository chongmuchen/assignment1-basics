"""Run a matched §7.5 comparison of untied and weight-tied models on OpenWebText."""

import argparse
import json
from dataclasses import asdict, replace
from pathlib import Path

from .experiment_log import write_curves
from .tinystories import experiment_config, run_trial
from .transformer import TransformerLM


def compare(data_dir: Path, output_dir: Path, report_dir: Path, profile: str, device: str, lr: float) -> None:
    model, train = experiment_config(profile, device)
    model = replace(model, vocab_size=32000)
    train = replace(train, lr=lr, min_lr=lr / 10)
    variants = {"untied": model, "tied-calibrated": replace(model, tie_embeddings=True)}

    results = {}
    for name, config in variants.items():
        reference = TransformerLM(**asdict(config))
        parameters = sum(parameter.numel() for parameter in reference.parameters())
        del reference
        measured = run_trial(data_dir, output_dir, "openwebtext", name, config, train)
        results[name] = {"parameters": parameters, **measured}

    report_dir.mkdir(parents=True, exist_ok=True)
    write_curves([output_dir / name for name in variants], report_dir / "weight-tying.svg")
    summary = {"corpus": "openwebtext", "profile": profile, "training": asdict(train), "trials": results}
    (report_dir / "results.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data_dir", type=Path)
    parser.add_argument("output_dir", type=Path, help="directory for metrics and checkpoints")
    parser.add_argument("report_dir", type=Path, help="directory for curve SVG and summary")
    parser.add_argument("--lr", type=float, required=True, help="learning rate for both variants")
    parser.add_argument("--profile", choices=("short", "mac", "course"), default="short")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    if not 0 < args.lr < float("inf"):
        parser.error("--lr must be finite and positive")
    compare(**vars(args))


if __name__ == "__main__":
    main()
