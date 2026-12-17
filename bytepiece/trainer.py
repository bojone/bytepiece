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
from .tokenizer import Tokenizer, FIRST_PIECE_ID
from .pipeline import AddedToken, _added_entries, _assign_ids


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
        mpl = max_piece_length
        if mpl is not None and not (mpl >= 1 or mpl == math.inf):
            raise ValueError('max_piece_length must be >= 1, None, or math.inf')
        is_int_order = isinstance(order, int) and not isinstance(order, bool) and order >= 1
        if not (order == 'inf' or is_int_order):
            raise ValueError("order must be an integer >= 1 or 'inf'")
        if max_vocab_size is None and min_compression is None:
            max_vocab_size = 10000
        multi_k = isinstance(max_vocab_size, (list, tuple))
        multi_c = isinstance(min_compression, (list, tuple))
        if multi_k and not max_vocab_size:
            raise ValueError('max_vocab_size list must not be empty')
        if multi_c and not min_compression:
            raise ValueError('min_compression list must not be empty')
        ks = list(max_vocab_size) if multi_k else (
            [] if max_vocab_size is None else [max_vocab_size])
        cs = list(min_compression) if multi_c else (
            [] if min_compression is None else [min_compression])
        for k in ks:
            if isinstance(k, bool) or not isinstance(k, int) or k < 1:
                raise ValueError(f'max_vocab_size must be a positive int, got {k!r}')
        for c in cs:
            if isinstance(
                    c, bool) or not isinstance(c, (int, float)) or not math.isfinite(c) or c < 1.0:
                raise ValueError(f'min_compression must be a finite number >= 1.0, got {c!r}')
        if ks and cs and len(ks) != len(cs):
            if len(ks) == 1:
                ks = ks * len(cs)
            elif len(cs) == 1:
                cs = cs * len(ks)
            else:
                raise ValueError(
                    'max_vocab_size and min_compression lists must have the same length')
        n_tiers = max(len(ks), len(cs))
        self.order = order
        self._order_code = 0 if order == 'inf' else order
        self.max_piece_length = max_piece_length
        self.isolate_digits = isolate_digits
        self.ensure_unicode = ensure_unicode
        entries = _added_entries(special_tokens or (), atomic=True, special=True)
        self._reserved = [tuple(e) for e in _assign_ids(entries, overwrite=False)[0]]
        self._multi = multi_k or multi_c
        self.max_vocab_size = ks if ks else [None] * n_tiers
        self.min_compression = [float(c) for c in cs] if cs else None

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
        self.tokenizers = []
        for pieces in trained:
            entries = [(k, None, v) for k, v in sorted(pieces, key=lambda t: (len(t[0]), t[0]))]
            assigned = _assign_ids(entries, self._reserved)[0]
            tok = Tokenizer({e[0]: (e[1], e[2]) for e in assigned if isinstance(e[0], bytes)})
            tok._set_added_tokens(self._reserved)
            self.tokenizers.append(tok)
        return self.tokenizers if self._multi else self.tokenizers[0]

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
        syms = ('ag_fit_trainer', 'ag_score_delete_words', 'ag_score_loo')
        if ver < (0, 1, 3) or not all(hasattr(lib, s) for s in syms):
            raise RuntimeError(msg)
        ptr = lambda fn: ctypes.cast(fn, ctypes.c_void_p).value
        return (ptr(lib.ag_fit_trainer), ptr(lib.ag_score_delete_words), ptr(lib.ag_free),
                self._order_code, ptr(lib.ag_score_loo))
