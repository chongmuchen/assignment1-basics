"""Training for a byte-level BPE vocabulary."""

import heapq
import mmap
import os
import time
from collections import Counter, defaultdict
from dataclasses import dataclass
from functools import partial
from multiprocessing import get_context
from pathlib import Path

import regex


PRETOKEN_PATTERN = regex.compile(r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+""")
BYTE_TOKENS = tuple(bytes([value]) for value in range(256))
CHUNK_BYTES = 64 * 1024**2
MIN_PARALLEL_BYTES = 16 * 1024**2

type Pair = tuple[bytes, bytes]
type Chunk = tuple[Path, int, int]


def _corpus_chunks(path: Path, size: int, special_tokens: tuple[str, ...], workers: int) -> list[Chunk]:
    # A single delimiter without self-overlap can be found independently from any offset.
    if len(special_tokens) != 1 or size == 0:
        return [(path, 0, size)]
    delimiter = special_tokens[0].encode("utf-8")
    if any(delimiter.startswith(delimiter[index:]) for index in range(1, len(delimiter))):
        return [(path, 0, size)]

    num_chunks = max(workers, (size + CHUNK_BYTES - 1) // CHUNK_BYTES)
    if num_chunks == 1:
        return [(path, 0, size)]

    boundaries = [0]
    with path.open("rb") as source, mmap.mmap(source.fileno(), 0, access=mmap.ACCESS_READ) as data:
        for index in range(1, num_chunks):
            guess = size * index // num_chunks
            if guess <= boundaries[-1]:
                continue
            boundary = data.find(delimiter, guess)
            if boundary == -1:
                break
            boundaries.append(boundary)
    boundaries.append(size)
    return [(path, start, end) for start, end in zip(boundaries, boundaries[1:])]


def _count_pretokens(chunk: Chunk, special_pattern: regex.Pattern | None) -> Counter[str]:
    path, start, end = chunk
    with path.open("rb") as source:
        source.seek(start)
        text = source.read(end - start).decode("utf-8")

    if special_pattern is None:
        return Counter(match[0] for match in PRETOKEN_PATTERN.finditer(text))

    counts: Counter[str] = Counter()
    start = 0
    for boundary in special_pattern.finditer(text):
        counts.update(match[0] for match in PRETOKEN_PATTERN.finditer(text, start, boundary.start()))
        start = boundary.end()
    counts.update(match[0] for match in PRETOKEN_PATTERN.finditer(text, start))
    return counts


def _pretokenize(path: Path, special_tokens: tuple[str, ...], num_workers: int | None) -> Counter[str]:
    size = path.stat().st_size
    if num_workers is None:
        num_workers = min(os.cpu_count() or 1, 8) if size >= MIN_PARALLEL_BYTES else 1

    # Resolve overlapping specials at the same position by matching the longest first.
    ordered_specials = sorted(special_tokens, key=len, reverse=True)
    pattern = regex.compile("|".join(map(regex.escape, ordered_specials))) if ordered_specials else None
    count_chunk = partial(_count_pretokens, special_pattern=pattern)
    chunks = _corpus_chunks(path, size, special_tokens, num_workers)
    if len(chunks) == 1:
        return count_chunk(chunks[0])

    counts: Counter[str] = Counter()
    if num_workers == 1:
        for chunk in chunks:
            counts.update(count_chunk(chunk))
    else:
        with get_context("spawn").Pool(min(num_workers, len(chunks))) as pool:
            for chunk_counts in pool.imap_unordered(count_chunk, chunks):
                counts.update(chunk_counts)
    return counts


@dataclass(slots=True)
class _PairPriority:
    count: int
    pair: Pair

    def __lt__(self, other: "_PairPriority") -> bool:
        if self.count != other.count:
            return self.count > other.count
        return self.pair > other.pair


def _merge_word(word: tuple[bytes, ...], pair: Pair, token: bytes) -> tuple[bytes, ...]:
    merged = []
    left, right = pair
    index = 0
    while index < len(word) - 1:
        if word[index] == left and word[index + 1] == right:
            merged.append(token)
            index += 2
        else:
            merged.append(word[index])
            index += 1
    if index < len(word):
        merged.append(word[index])
    return tuple(merged)


def train_bpe(
    input_path: str | os.PathLike[str],
    vocab_size: int,
    special_tokens: list[str],
    *,
    num_workers: int | None = None,
    timings: dict[str, float] | None = None,
) -> tuple[dict[int, bytes], list[Pair]]:
    """Train BPE with a vocabulary size cap, including bytes and reserved tokens."""
    if "" in special_tokens:
        raise ValueError("A special token must be nonempty")
    if num_workers is not None and num_workers < 1:
        raise ValueError("num_workers must be positive")

    specials = tuple(dict.fromkeys(special_tokens))
    vocab_tokens = set(BYTE_TOKENS)
    vocab = dict(enumerate(BYTE_TOKENS))
    for special in specials:
        token = special.encode("utf-8")
        if token not in vocab_tokens:
            vocab[len(vocab)] = token
            vocab_tokens.add(token)
    if vocab_size < len(vocab):
        raise ValueError(f"vocab_size must fit at least {len(vocab)} byte and special tokens")

    start = time.perf_counter()
    counts = _pretokenize(Path(input_path), specials, num_workers)
    pretokenized = time.perf_counter()

    words: list[tuple[bytes, ...]] = []
    frequencies: list[int] = []
    # Counts include repeated occurrences and are weighted by pre-token frequency.
    # The reverse index records each affected row once.
    pair_counts: Counter[Pair] = Counter()
    pair_rows: dict[Pair, set[int]] = defaultdict(set)
    for word, frequency in counts.items():
        word_bytes = word.encode("utf-8")
        if len(word_bytes) < 2:
            continue
        row = len(words)
        tokens = tuple(BYTE_TOKENS[byte] for byte in word_bytes)
        words.append(tokens)
        frequencies.append(frequency)
        for pair in zip(tokens, tokens[1:]):
            pair_counts[pair] += frequency
            pair_rows[pair].add(row)
    del counts

    priorities = [_PairPriority(count, pair) for pair, count in pair_counts.items()]
    heapq.heapify(priorities)
    counted = time.perf_counter()

    merges: list[Pair] = []
    while len(vocab) < vocab_size and priorities:
        best = heapq.heappop(priorities)
        if pair_counts[best.pair] != best.count:
            continue

        token = best.pair[0] + best.pair[1]
        merges.append(best.pair)
        if token not in vocab_tokens:
            vocab[len(vocab)] = token
            vocab_tokens.add(token)

        changed_pairs: set[Pair] = set()
        affected_rows = pair_rows.pop(best.pair)
        del pair_counts[best.pair]
        for row in affected_rows:
            old_word = words[row]
            new_word = _merge_word(old_word, best.pair, token)
            words[row] = new_word
            frequency = frequencies[row]
            new_pairs = Counter(zip(new_word, new_word[1:]))
            for pair, old_count in Counter(zip(old_word, old_word[1:])).items():
                if pair == best.pair:
                    continue
                new_count = new_pairs.pop(pair, 0)
                if new_count == 0:
                    pair_rows[pair].remove(row)
                if new_count != old_count:
                    pair_counts[pair] += (new_count - old_count) * frequency
                    changed_pairs.add(pair)
            for pair, count in new_pairs.items():
                pair_rows[pair].add(row)
                pair_counts[pair] += count * frequency
                changed_pairs.add(pair)

        for pair in changed_pairs:
            count = pair_counts[pair]
            if count:
                heapq.heappush(priorities, _PairPriority(count, pair))
            else:
                del pair_counts[pair]
                del pair_rows[pair]

        # Old rankings are discarded on pop. Rebuild periodically to bound their memory use.
        if len(priorities) > 2 * len(pair_counts) + 1024:
            priorities = [_PairPriority(count, pair) for pair, count in pair_counts.items()]
            heapq.heapify(priorities)

    if timings is not None:
        timings.update(
            pretokenization_seconds=pretokenized - start,
            initial_pair_count_seconds=counted - pretokenized,
            merge_seconds=time.perf_counter() - counted,
        )
    return vocab, merges
