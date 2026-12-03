"""Repeat the selected TinyStories run with the course OpenWebText tokenizer and corpus."""

import argparse
import json
from dataclasses import replace
from pathlib import Path

from .experiment_log import write_curves
from .generate import generate_text
from .tinystories import run_trial
from .train import ModelConfig, TrainConfig


def compare_corpora(data_dir, output_dir, report_dir, tiny_run):
    tiny_config = json.loads((tiny_run / "config.json").read_text())
    model = replace(ModelConfig(**tiny_config["model"]), vocab_size=32000)
    training = TrainConfig(**tiny_config["training"])
    owt_metrics = run_trial(data_dir, output_dir, "openwebtext", "owt-baseline", model, training)
    owt_run = output_dir / "owt-baseline"
    tiny_metrics = json.loads((tiny_run / "metrics.jsonl").read_text().splitlines()[-1])
    report_dir.mkdir(parents=True, exist_ok=True)
    write_curves([tiny_run, owt_run], report_dir / "corpora.svg")
    prompt = "The new"
    completion = generate_text(
        owt_run,
        data_dir / "bpe" / "openwebtext",
        prompt,
        max_new_tokens=256,
        temperature=0.8,
        top_p=0.9,
        device=training.device,
    )
    (report_dir / "sample.txt").write_text(prompt + completion + "\n", encoding="utf-8")
    results = {"tinystories": tiny_metrics, "openwebtext": owt_metrics}
    (report_dir / "results.json").write_text(json.dumps(results, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data_dir", type=Path)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("report_dir", type=Path)
    parser.add_argument("tiny_run", type=Path, help="selected TinyStories checkpoint directory from §7.2")
    compare_corpora(**vars(parser.parse_args()))


if __name__ == "__main__":
    main()
