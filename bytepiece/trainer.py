"""Unsupervised bottom-up Grow-and-Prune minimum-entropy trainer for BytePiece.
Starts from the 256 raw bytes and grows the vocabulary via multi-round streaming
Viterbi decoding and 1st-order NLL-reduction pair merging (Grow), followed by
unified document-level LOO deletion pruning (Prune, 1st-order or high-order via any-gram)
to produce Tokenizer objects.

Blogs:
- https://kexue.fm/archives/9752
- https://kexue.fm/archives/5476
"""

from __future__ import annotations

import math
import os
import re
import sys

from . import _core
from .pipeline import FIRST_PIECE_ID, AddedToken, _added_entries, _assign_ids, _number_pieces
from .tokenizer import Tokenizer

# [1] Normalize the requested training tiers


def _tier_values(value, name):
    if isinstance(value, (list, tuple)):
        if not value:
            raise ValueError(f'{name} list must not be empty')
        return list(value), True
    return ([] if value is None else [value]), False


def _training_tiers(max_vocab_size, min_compression):
    """Broadcast singleton constraints while preserving the requested return shape."""
    if max_vocab_size is None and min_compression is None:
        max_vocab_size = 10000
    sizes, multi_size = _tier_values(max_vocab_size, 'max_vocab_size')
    ratios, multi_ratio = _tier_values(min_compression, 'min_compression')
    for k in sizes:
        if isinstance(k, bool) or not isinstance(k, int) or k < 1:
            raise ValueError(f'max_vocab_size must be a positive int, got {k!r}')
    for c in ratios:
        if isinstance(c, bool) or not isinstance(c, (int, float)) or not math.isfinite(c) or c < 1:
            raise ValueError(f'min_compression must be a finite number >= 1.0, got {c!r}')
    n = max(len(sizes), len(ratios))
    if len(sizes) not in (0, 1, n) or len(ratios) not in (0, 1, n):
        raise ValueError('max_vocab_size and min_compression lists must have the same length')
    if len(sizes) <= 1:
        sizes = (sizes or [None]) * n
    if len(ratios) == 1:
        ratios *= n
    return sizes, list(map(float, ratios)) or None, multi_size or multi_ratio


def _int_or_inf(value, name, low, inf_value):
    if value == 'inf':
        return inf_value
    if isinstance(value, bool) or not isinstance(value, int) or value < low:
        raise ValueError(f"{name} must be an integer >= {low} or 'inf'")
    return min(value, inf_value) if inf_value else value


# [2] Train all tiers in one pass through the growth schedule


class Trainer:
    """Unsupervised minimum-entropy trainer producing BytePiece Tokenizer objects.

    Supports constraining vocabulary size (``max_vocab_size``), minimum training compression
    ratio in UTF-8 bytes/token (``min_compression``, automatically determining vocabulary size),
    or both simultaneously. Grow always ranks merges by unigram loss. With ``order=1``
    (default), Prune uses unigram document-level LOO loss without extra dependencies.
    Higher orders (``2`` through ``2**31 - 1`` or ``'inf'``) use ``any-gram`` to score
    deletions with the document-prefix cache enabled by default. Set ``cache=False``
    for base scores.
    A failed any-gram fit or scoring call raises ``RuntimeError``.
    """

    def __init__(self,
                 max_vocab_size: int | list[int] | None = None,
                 max_piece_length: int | str = 36,
                 isolate_digits: int | str = 0,
                 ensure_unicode: bool = True,
                 special_tokens: str | AddedToken | list | dict | None = None,
                 order: int | str = 1,
                 min_compression: float | list[float] | None = None,
                 cache: bool = True):
        self.max_piece_length = max_piece_length
        self.isolate_digits = isolate_digits
        self.order = order
        self.cache = cache
        self._limits()
        self.max_vocab_size, self.min_compression, self._multi = _training_tiers(
            max_vocab_size, min_compression)
        self.ensure_unicode = ensure_unicode
        entries = _added_entries(special_tokens or (), atomic=True, special=True)
        self._reserved, _ = _assign_ids(entries, overwrite=False)

    def _limits(self):
        """Validate the current public settings and translate them to native bounds."""
        if not isinstance(self.cache, bool):
            raise ValueError('cache must be a bool')
        order = _int_or_inf(self.order, 'order', 1, 0)
        if order > 2**31 - 1:
            raise ValueError("order must be at most 2**31 - 1 or 'inf'")
        return (
            _int_or_inf(self.max_piece_length, 'max_piece_length', 1, sys.maxsize),
            _int_or_inf(self.isolate_digits, 'isolate_digits', 0, sys.maxsize),
            order,
        )

    def train(self, texts, workers: int = 1, verbose: bool = True) -> Tokenizer | list[Tokenizer]:
        """Train on a re-iterable corpus and return the trained Tokenizer(s)."""
        if iter(texts) is texts:
            raise TypeError('texts must be a re-iterable collection (not a one-shot generator), '
                            'because training reads the corpus multiple times')
        workers = workers if workers and workers > 0 else (os.cpu_count() or 1)
        sizes = [
            0 if s is None else max(FIRST_PIECE_ID, s - len(self._reserved))
            for s in self.max_vocab_size
        ]
        max_len, digit_limit, order = self._limits()
        anygram_config = self._build_anygram_config(order) if order != 1 else None
        trained = _core.train(texts,
                              sizes,
                              max_piece_length=max_len,
                              isolate_digits=digit_limit,
                              ensure_unicode=self.ensure_unicode,
                              workers=workers,
                              verbose=verbose,
                              anygram_config=anygram_config,
                              min_compressions=self.min_compression)
        self.tokenizers = [self._make_tokenizer(pieces) for pieces in trained]
        return self.tokenizers if self._multi else self.tokenizers[0]

    # [3] Optional higher-order scoring

    def _build_anygram_config(self, order):
        import ctypes
        required = 'any-gram>=0.2.0'
        msg = f'High-order training requires {required}: pip install -U "{required}"'
        try:
            import any_gram
            from any_gram._binding import get_lib
        except ImportError as e:
            raise ImportError(msg) from e
        version = getattr(any_gram, '__version__', None)
        release = re.fullmatch(r'([0-9]+(?:\.[0-9]+)*)(?:\.post[0-9]+)?'
                               r'(?:\+[a-z0-9]+(?:[._-][a-z0-9]+)*)?',
                               version if isinstance(version, str) else '', re.ASCII | re.I)
        minimum = tuple(map(int, required.partition('>=')[2].split('.')))
        if not release or tuple(map(int, release[1].split('.'))) + (0, 0) < minimum:
            raise RuntimeError(msg)
        try:
            lib = get_lib()
            probe, splits = lib.ag_bp_probe_v1, lib.ag_bp_splits_v1
        except AttributeError as e:
            raise RuntimeError(msg) from e
        probe = ctypes.cast(probe, ctypes.c_void_p).value
        splits = ctypes.cast(splits, ctypes.c_void_p).value
        return probe, splits, order, self.cache

    # [4] Assign the remaining IDs to ordinary pieces

    def _make_tokenizer(self, pieces) -> Tokenizer:
        numbered = _number_pieces(pieces, self._reserved)
        tok = Tokenizer({piece: (tid, count) for piece, tid, count in numbered})
        tok._set_added_tokens(self._reserved)
        return tok
