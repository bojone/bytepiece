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


# [2] Train all tiers in one pass through the growth schedule


class Trainer:
    """Unsupervised minimum-entropy trainer producing BytePiece Tokenizer objects.

    Supports constraining vocabulary size (``max_vocab_size``), minimum training compression
    ratio in UTF-8 bytes/token (``min_compression``, automatically determining vocabulary size),
    or both simultaneously. ``order=1`` (default) minimizes 1st-order document-level LOO NLL
    with zero extra dependencies; ``order=n`` (integer >= 2 or ``'inf'``) minimizes higher-order
    document-level LOO n-gram NLL via ``any-gram``.
    """

    def __init__(self,
                 max_vocab_size: int | list[int] | None = None,
                 max_piece_length: int | float | None = 36,
                 isolate_digits: bool = False,
                 ensure_unicode: bool = True,
                 special_tokens: str | AddedToken | list | dict | None = None,
                 order: int | str = 1,
                 min_compression: float | list[float] | None = None):
        if max_piece_length is not None and not (max_piece_length >= 1):
            raise ValueError('max_piece_length must be >= 1, None, or math.inf')
        is_int_order = isinstance(order, int) and not isinstance(order, bool) and order >= 1
        if not (order == 'inf' or is_int_order):
            raise ValueError("order must be an integer >= 1 or 'inf'")
        self.max_vocab_size, self.min_compression, self._multi = _training_tiers(
            max_vocab_size, min_compression)
        self.order = order
        self._order_code = 0 if order == 'inf' else order
        self.max_piece_length = max_piece_length
        self.isolate_digits = isolate_digits
        self.ensure_unicode = ensure_unicode
        entries = _added_entries(special_tokens or (), atomic=True, special=True)
        self._reserved, _ = _assign_ids(entries, overwrite=False)

    def train(self, texts, workers: int = 1, verbose: bool = True) -> Tokenizer | list[Tokenizer]:
        """Train on a re-iterable corpus and return the trained Tokenizer(s)."""
        if iter(texts) is texts:
            raise TypeError('texts must be a re-iterable collection (not a one-shot generator), '
                            'because training reads the corpus multiple times')
        workers = workers if workers and workers > 0 else (os.cpu_count() or 1)
        mpl = self.max_piece_length
        limit = sys.maxsize if mpl is None or math.isinf(mpl) else int(mpl)
        sizes = [
            0 if s is None else max(FIRST_PIECE_ID, s - len(self._reserved))
            for s in self.max_vocab_size
        ]
        anygram_config = self._build_anygram_config() if self._order_code != 1 else None
        trained = _core.train(texts,
                              sizes,
                              max_piece_length=limit,
                              isolate_digits=self.isolate_digits,
                              ensure_unicode=self.ensure_unicode,
                              workers=workers,
                              verbose=verbose,
                              anygram_config=anygram_config,
                              min_compressions=self.min_compression)
        self.tokenizers = [self._make_tokenizer(pieces) for pieces in trained]
        return self.tokenizers if self._multi else self.tokenizers[0]

    # [3] Optional higher-order scoring

    def _build_anygram_config(self):
        import ctypes
        msg = 'High-order training (order != 1) requires any-gram>=0.1.3: pip install -U "any-gram>=0.1.3"'
        try:
            import any_gram
            from any_gram._binding import get_lib
        except ImportError as e:
            raise ImportError(msg) from e
        lib = get_lib()
        ver = tuple(int(x) for x in getattr(any_gram, '__version__', '').split('.') if x.isdigit())
        names = ('ag_fit_trainer', 'ag_score_delete_words', 'ag_free', 'ag_score_loo')
        if ver < (0, 1, 3) or not all(hasattr(lib, name) for name in names):
            raise RuntimeError(msg)
        fit, delete, free, probe = (ctypes.cast(getattr(lib, name), ctypes.c_void_p).value
                                    for name in names)
        return fit, delete, free, self._order_code, probe

    # [4] Assign the remaining IDs to ordinary pieces

    def _make_tokenizer(self, pieces) -> Tokenizer:
        numbered = _number_pieces(pieces, self._reserved)
        tok = Tokenizer({piece: (tid, count) for piece, tid, count in numbered})
        tok._set_added_tokens(self._reserved)
        return tok
