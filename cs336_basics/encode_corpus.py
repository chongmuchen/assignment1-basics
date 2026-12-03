"""Encode a UTF-8 corpus to a memory-mappable uint16 NumPy array."""

import argparse
import json
import os
import sys
from array import array
from collections.abc import Iterable
from multiprocessing import get_context
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter

import numpy as np
from numpy.lib.format import write_array_header_2_0

from .bpe_training import Chunk, _corpus_chunks
from .tokenizer import Tokenizer
from .train_bpe_experiment import END_OF_TEXT


_worker_tokenizer: Tokenizer


def _init_worker(model_dir: Path) -> None:
    global _worker_tokenizer
    _worker_tokenizer = Tokenizer.from_files(model_dir / "vocab.json", model_dir / "merges.json", [END_OF_TEXT])
    if not 0 <= min(_worker_tokenizer.vocab) <= max(_worker_tokenizer.vocab) <= np.iinfo(np.uint16).max:
        raise ValueError("The tokenizer's complete ID space must fit in uint16")


def _encode_chunk(chunk: Chunk) -> tuple[int, bytes]:
    path, start, end = chunk
    with path.open("rb") as file:
        file.seek(start)
        text = file.read(end - start).decode("utf-8")
    ids = array("H", _worker_tokenizer.encode(text))
    if sys.byteorder == "big":
        ids.byteswap()
    return len(ids), ids.tobytes()


def _encoded_chunks(chunks: list[Chunk], model_dir: Path, workers: int) -> Iterable[tuple[int, bytes]]:
    if workers == 1 or len(chunks) == 1:
        _init_worker(model_dir)
        yield from map(_encode_chunk, chunks)
        return

    with get_context("spawn").Pool(min(workers, len(chunks)), initializer=_init_worker, initargs=(model_dir,)) as pool:
        yield from pool.imap(_encode_chunk, chunks)


def encode_corpus(input_path: Path, model_dir: Path, output_path: Path, workers: int) -> dict[str, object]:
    """Tokenize independent document-delimited chunks and write them in input order."""
    if workers < 1:
        raise ValueError("workers must be positive")
    if output_path.exists():
        raise FileExistsError(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    input_bytes = input_path.stat().st_size
    # Validate before starting the pool so a bad tokenizer fails once, in the parent.
    _init_worker(model_dir)

    started = perf_counter()
    chunks = _corpus_chunks(input_path, input_bytes, (END_OF_TEXT,), workers)
    token_count = 0
    header = {"descr": "<u2", "fortran_order": False, "shape": (0,)}
    with NamedTemporaryFile(dir=output_path.parent, prefix=f".{output_path.name}.") as temporary:
        # NumPy pads the header to accommodate setting the final shape in place.
        write_array_header_2_0(temporary, header)
        data_offset = temporary.tell()
        for count, data in _encoded_chunks(chunks, model_dir, workers):
            temporary.write(data)
            token_count += count
        if temporary.tell() != data_offset + 2 * token_count:
            raise ValueError("Encoded data length does not match the token count and uint16 format")
        temporary.seek(0)
        header["shape"] = (token_count,)
        write_array_header_2_0(temporary, header)
        if temporary.tell() != data_offset:
            raise ValueError("The NumPy header did not preserve the token data offset")
        temporary.flush()
        os.fsync(temporary.fileno())
        # Link only after the complete array is on disk, without replacing another result.
        os.link(temporary.name, output_path)

    elapsed = perf_counter() - started
    return {
        "input": str(input_path.resolve()),
        "output": str(output_path.resolve()),
        "vocab_size": len(_worker_tokenizer.vocab),
        "input_bytes": input_bytes,
        "token_count": token_count,
        "dtype": "uint16",
        "chunks": len(chunks),
        "workers": min(workers, len(chunks)),
        "wall_seconds": elapsed,
        "bytes_per_second": input_bytes / elapsed,
        "bytes_per_token": input_bytes / token_count if token_count else None,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input_path", type=Path, help="UTF-8 corpus with documents separated by <|endoftext|>")
    parser.add_argument("model_dir", type=Path, help="directory with vocab.json and merges.json")
    parser.add_argument("output_path", type=Path, help="path for the new .npy token array")
    parser.add_argument("--workers", type=int, default=min(os.cpu_count() or 1, 8))
    args = parser.parse_args()
    metrics = encode_corpus(args.input_path, args.model_dir, args.output_path, args.workers)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
