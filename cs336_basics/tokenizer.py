"""Encode and decode text with an ordered byte-level BPE vocabulary."""

import json
import os
from collections.abc import Iterable, Iterator
from functools import lru_cache
from pathlib import Path
from typing import Self

import regex

from .bpe_training import BYTE_TOKENS, PRETOKEN_PATTERN, Pair


class Tokenizer:
    def __init__(
        self,
        vocab: dict[int, bytes],
        merges: list[Pair],
        special_tokens: list[str] | None = None,
    ):
        self.vocab = dict(vocab)
        self._token_ids = {token: token_id for token_id, token in self.vocab.items()}
        self._merge_ranks: dict[Pair, int] = {}
        for rank, pair in enumerate(merges):
            self._merge_ranks.setdefault(pair, rank)

        if special_tokens and "" in special_tokens:
            raise ValueError("A special token must be nonempty")
        next_id = max(self.vocab, default=-1) + 1
        self._special_ids: dict[str, int] = {}
        for special in special_tokens or ():
            token = special.encode("utf-8")
            if token not in self._token_ids:
                self.vocab[next_id] = token
                self._token_ids[token] = next_id
                next_id += 1
            self._special_ids[special] = self._token_ids[token]

        specials = sorted(self._special_ids, key=len, reverse=True)
        self._special_pattern = regex.compile("|".join(map(regex.escape, specials))) if specials else None
        self._single_special = specials[0] if len(specials) == 1 else None
        self._special_overlap = max(0, len(specials[0]) - 1) if specials else 0
        self._encode_piece_cached = lru_cache(maxsize=16_384)(self._encode_piece)

    @classmethod
    def from_files(
        cls,
        vocab_filepath: str | os.PathLike[str],
        merges_filepath: str | os.PathLike[str],
        special_tokens: list[str] | None = None,
    ) -> Self:
        """Load the hex-encoded JSON artifacts written by the BPE experiment."""
        with Path(vocab_filepath).open(encoding="utf-8") as vocabulary_file:
            vocab = {int(token_id): bytes.fromhex(token) for token_id, token in json.load(vocabulary_file).items()}
        with Path(merges_filepath).open(encoding="utf-8") as merges_file:
            merges = [(bytes.fromhex(left), bytes.fromhex(right)) for left, right in json.load(merges_file)]
        return cls(vocab, merges, special_tokens)

    def _encode_piece(self, piece: str) -> tuple[int, ...]:
        symbols = [BYTE_TOKENS[byte] for byte in piece.encode("utf-8")]
        ranks = self._merge_ranks
        while len(symbols) > 1:
            best_rank = len(ranks)
            best_pair = None
            for pair in zip(symbols, symbols[1:]):
                rank = ranks.get(pair)
                if rank is not None and (best_pair is None or rank < best_rank):
                    best_rank, best_pair = rank, pair
            if best_pair is None:
                break

            left, right = best_pair
            merged = left + right
            next_symbols = []
            index = 0
            while index < len(symbols):
                if symbols[index] == left and index + 1 < len(symbols) and symbols[index + 1] == right:
                    next_symbols.append(merged)
                    index += 2
                else:
                    next_symbols.append(symbols[index])
                    index += 1
            symbols = next_symbols
        return tuple(self._token_ids[token] for token in symbols)

    def _piece_ids(self, piece: str) -> tuple[int, ...]:
        if len(piece) <= 128:
            return self._encode_piece_cached(piece)
        return self._encode_piece(piece)

    def _append_ordinary(self, text: str, ids: list[int], start: int = 0, end: int | None = None) -> None:
        if end is None:
            end = len(text)
        for piece in PRETOKEN_PATTERN.findall(text, start, end):
            ids.extend(self._piece_ids(piece))

    def encode(self, text: str) -> list[int]:
        ids: list[int] = []
        if self._single_special is not None:
            special_id = self._special_ids[self._single_special]
            parts = text.split(self._single_special)
            self._append_ordinary(parts[0], ids)
            for part in parts[1:]:
                ids.append(special_id)
                self._append_ordinary(part, ids)
            return ids

        start = 0
        if self._special_pattern is not None:
            for match in self._special_pattern.finditer(text):
                self._append_ordinary(text, ids, start, match.start())
                ids.append(self._special_ids[match[0]])
                start = match.end()
        self._append_ordinary(text, ids, start)
        return ids

    def encode_iterable(self, iterable: Iterable[str]) -> Iterator[int]:
        """Encode consecutive text chunks while retaining their unresolved suffix."""
        pending = ""
        for fragment in iterable:
            if not fragment:
                continue
            pending += fragment
            # A special starting before this cutoff cannot be extended by a later chunk.
            cutoff = len(pending) - self._special_overlap
            start = 0
            end = len(pending)
            if self._special_pattern is not None:
                for special in self._special_pattern.finditer(pending):
                    if special.start() >= cutoff:
                        end = special.start()
                        break
                    for piece in PRETOKEN_PATTERN.finditer(pending, start, special.start()):
                        yield from self._piece_ids(piece[0])
                    yield self._special_ids[special[0]]
                    start = special.end()

            # Keep two ordinary matches of lookahead near the unresolved suffix.
            # An apostrophe and one letter can form a contraction with the next chunk.
            previous = None
            before_previous = None
            for piece in PRETOKEN_PATTERN.finditer(pending, start, end):
                if piece.end() > cutoff:
                    break
                if before_previous is not None:
                    yield from self._piece_ids(before_previous[0])
                    start = before_previous.end()
                before_previous, previous = previous, piece
            pending = pending[start:]

        # A corpus file normally leaves only a short suffix after its final chunk.
        start = 0
        if self._special_pattern is not None:
            for special in self._special_pattern.finditer(pending):
                for piece in PRETOKEN_PATTERN.finditer(pending, start, special.start()):
                    yield from self._piece_ids(piece[0])
                yield self._special_ids[special[0]]
                start = special.end()
        for piece in PRETOKEN_PATTERN.finditer(pending, start):
            yield from self._piece_ids(piece[0])

    def decode(self, ids: Iterable[int]) -> str:
        """Decode byte tokens, substituting U+FFFD for malformed UTF-8."""
        return b"".join(self.vocab[token_id] for token_id in ids).decode("utf-8", errors="replace")
