"""Run a training experiment and save its byte-level BPE artifacts and measurements."""

import argparse
import json
import platform
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event, Thread
from time import perf_counter

import psutil

from .bpe_training import train_bpe

END_OF_TEXT = "<|endoftext|>"
RSS_SAMPLE_INTERVAL_SECONDS = 0.05


def _process_tree_rss(root: psutil.Process) -> int:
    rss = 0
    for process in [root, *root.children(recursive=True)]:
        try:
            rss += process.memory_info().rss
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            # A worker can exit between listing children and reading its RSS.
            continue
    return rss


def _train_and_measure(
    input_path: Path, vocab_size: int, num_workers: int | None
) -> tuple[dict[int, bytes], list[tuple[bytes, bytes]], dict[str, object]]:
    process = psutil.Process()
    stop_sampling = Event()
    peak_rss = _process_tree_rss(process)
    stage_seconds: dict[str, float] = {}

    def sample_rss() -> None:
        nonlocal peak_rss
        while not stop_sampling.wait(RSS_SAMPLE_INTERVAL_SECONDS):
            peak_rss = max(peak_rss, _process_tree_rss(process))

    sampler = Thread(target=sample_rss)
    sampler.start()
    started = perf_counter()
    try:
        vocab, merges = train_bpe(input_path, vocab_size, [END_OF_TEXT], num_workers=num_workers, timings=stage_seconds)
    finally:
        wall_seconds = perf_counter() - started
        stop_sampling.set()
        sampler.join()
        peak_rss = max(peak_rss, _process_tree_rss(process))

    longest = max(vocab.values(), key=lambda token: (len(token), token))
    try:
        longest_utf8 = longest.decode("utf-8")
    except UnicodeDecodeError:
        longest_utf8 = None

    metrics = {
        "dataset": str(input_path),
        "dataset_bytes": input_path.stat().st_size,
        "requested_vocab_size": vocab_size,
        "actual_vocab_size": len(vocab),
        "special_tokens": [END_OF_TEXT],
        "merge_count": len(merges),
        "requested_workers": num_workers,
        "wall_seconds": wall_seconds,
        "stage_seconds": stage_seconds,
        "peak_rss_bytes": peak_rss,
        "rss_sampling_interval_seconds": RSS_SAMPLE_INTERVAL_SECONDS,
        "rss_method": (
            "Maximum sampled sum of resident set sizes for the training process and its descendants. "
            "Shared pages may be counted more than once, and peaks between samples may be missed."
        ),
        "longest_token": {
            "bytes": len(longest),
            "hex": longest.hex(),
            "utf8": longest_utf8,
            "ties": sum(len(token) == len(longest) for token in vocab.values()),
            "tie_break": "lexicographically greatest bytes",
        },
        "python_version": platform.python_version(),
        "platform": platform.platform(),
    }
    return vocab, merges, metrics


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input_path", type=Path, help="UTF-8 training corpus")
    parser.add_argument("vocab_size", type=int, help="maximum vocabulary size including the special token")
    parser.add_argument("output_dir", type=Path, help="new or empty directory for the experiment artifacts")
    parser.add_argument("--workers", type=int, help="number of pre-tokenization workers")
    args = parser.parse_args()

    if args.workers is not None and args.workers < 1:
        parser.error("--workers must be at least 1")
    if not args.input_path.is_file():
        parser.error(f"training corpus does not exist: {args.input_path}")
    if args.output_dir.exists() and (not args.output_dir.is_dir() or any(args.output_dir.iterdir())):
        parser.error(f"output directory must be new or empty: {args.output_dir}")

    args.output_dir.parent.mkdir(parents=True, exist_ok=True)
    vocab, merges, metrics = _train_and_measure(args.input_path.resolve(), args.vocab_size, args.workers)
    artifacts = {
        "vocab.json": {token_id: token.hex() for token_id, token in vocab.items()},
        "merges.json": [(left.hex(), right.hex()) for left, right in merges],
        "metrics.json": metrics,
    }
    with TemporaryDirectory(dir=args.output_dir.parent) as temporary_dir:
        staging_dir = Path(temporary_dir) / "results"
        staging_dir.mkdir()
        for filename, contents in artifacts.items():
            with (staging_dir / filename).open("w", encoding="utf-8") as file:
                json.dump(contents, file, ensure_ascii=False, indent=2)
                file.write("\n")
        staging_dir.rename(args.output_dir)

    print(json.dumps(metrics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
