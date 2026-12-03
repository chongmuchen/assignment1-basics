"""Compare two trained BPE models on reproducible samples of ten documents."""

import argparse
import json
import mmap
from pathlib import Path
from random import Random

from .tokenizer import Tokenizer
from .train_bpe_experiment import END_OF_TEXT

NUM_DOCUMENTS = 10
SAMPLE_SEED = 336


def _sample_documents(path: Path) -> list[tuple[int, bytes]]:
    """Sample uniformly across nonempty documents using a fixed-size reservoir."""
    delimiter = END_OF_TEXT.encode("utf-8")
    rng = Random(SAMPLE_SEED)
    reservoir: list[tuple[int, bytes]] = []
    seen = 0
    start = 0
    with path.open("rb") as file, mmap.mmap(file.fileno(), 0, access=mmap.ACCESS_READ) as data:
        while start < len(data):
            next_delimiter = data.find(delimiter, start)
            end = len(data) if next_delimiter == -1 else next_delimiter
            document = data[start:end]
            if document.strip():
                seen += 1
                if len(reservoir) < NUM_DOCUMENTS:
                    reservoir.append((start, document))
                else:
                    index = rng.randrange(seen)
                    if index < NUM_DOCUMENTS:
                        reservoir[index] = (start, document)
            start = end + len(delimiter)
    if len(reservoir) < NUM_DOCUMENTS:
        raise ValueError(f"Expected at least {NUM_DOCUMENTS} nonempty documents in {path}")
    return sorted(reservoir)


def _compression(tokenizer: Tokenizer, documents: list[tuple[int, bytes]]) -> dict[str, int | float]:
    byte_count = sum(len(document) for _, document in documents)
    token_count = sum(len(tokenizer.encode(document.decode("utf-8"))) for _, document in documents)
    return {"bytes": byte_count, "tokens": token_count, "bytes_per_token": byte_count / token_count}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data_dir", type=Path, help="directory with TinyStories and OpenWebText validation texts")
    args = parser.parse_args()
    sources = {
        "tinystories": args.data_dir / "TinyStoriesV2-GPT4-valid.txt",
        "openwebtext": args.data_dir / "owt_valid.txt",
    }
    samples = {name: _sample_documents(path) for name, path in sources.items()}

    tokenizers = {}
    for name in sources:
        model = args.data_dir / "bpe" / name
        tokenizers[name] = Tokenizer.from_files(model / "vocab.json", model / "merges.json", [END_OF_TEXT])

    results = {
        "seed": SAMPLE_SEED,
        "samples": {
            name: {
                "source": str(sources[name].resolve()),
                "documents": [{"offset": offset, "bytes": len(document)} for offset, document in documents],
            }
            for name, documents in samples.items()
        },
        "tinystories_on_tinystories": _compression(tokenizers["tinystories"], samples["tinystories"]),
        "openwebtext_on_openwebtext": _compression(tokenizers["openwebtext"], samples["openwebtext"]),
        "tinystories_on_openwebtext": _compression(tokenizers["tinystories"], samples["openwebtext"]),
    }
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
