"""Unsupervised bottom-up minimum-entropy trainer for BytePiece.
Starts from the 256 raw bytes and grows the vocabulary via multi-round streaming
Viterbi decoding and exact 1-gram NLL-reduction pair merging, followed by
Grow-and-Prune (1-gram entropy loss, or n-gram LOO NLL when order != 1)
to produce BytePiece Tokenizer objects.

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

    ``order=1`` (default) optimizes deterministic unigram NLL via bottom-up merging and
    entropy-loss Grow-and-Prune. ``order=n`` (integer >= 2 or ``'inf'``) keeps the fast
    unigram candidate-growth phase and prunes the vocabulary by first-order perturbation
    of document-level leave-one-out n-gram NLL (requires ``any-gram``).
    """

    def __init__(self,
                 max_vocab_size: int | list[int] = 10000,
                 max_piece_length: int | float | None = 36,
                 isolate_digits: bool = False,
                 ensure_unicode: bool = True,
                 special_tokens: str | AddedToken | list | dict | None = None,
                 order: int | str = 1):
        mpl = max_piece_length
        if mpl is not None and not (mpl >= 1 or mpl == math.inf):
            raise ValueError('max_piece_length must be >= 1, None, or math.inf')
        is_int_order = isinstance(order, int) and not isinstance(order, bool) and order >= 1
        if not (order == 'inf' or is_int_order):
            raise ValueError("order must be an integer >= 1 or 'inf'")
        self.order = order
        self._order_code = 0 if order == 'inf' else order
        self.max_piece_length = max_piece_length
        self.isolate_digits = isolate_digits
        self.ensure_unicode = ensure_unicode
        entries = _added_entries(special_tokens or (), atomic=True, special=True)
        self._reserved = [tuple(e) for e in _assign_ids(entries, overwrite=False)[0]]
        self._multi = isinstance(max_vocab_size, (list, tuple))
        if self._multi and not max_vocab_size:
            raise ValueError('max_vocab_size list must not be empty')
        self.max_vocab_size = list(max_vocab_size) if self._multi else [max_vocab_size]

    def train(self,
              texts,
              workers: int = 1,
              batch_size: int = 1000,
              verbose: bool = True) -> Tokenizer | list[Tokenizer]:
        """Train on a re-iterable corpus and return the trained Tokenizer(s)."""
        if iter(texts) is texts:
            raise TypeError('texts must be a re-iterable collection (not a one-shot generator), '
                            'because training reads the corpus multiple times')
        workers = workers if workers and workers > 0 else (os.cpu_count() or 1)
        mpl = self.max_piece_length
        limit = sys.maxsize if mpl is None or math.isinf(mpl) else int(mpl)
        sizes = [max(FIRST_PIECE_ID, s - len(self._reserved)) for s in self.max_vocab_size]
        anygram_config = self._build_anygram_config() if self._order_code != 1 else None
        trained = _core.train(texts,
                              sizes,
                              max_piece_length=limit,
                              isolate_digits=self.isolate_digits,
                              ensure_unicode=self.ensure_unicode,
                              workers=workers,
                              batch_size=batch_size,
                              verbose=verbose,
                              anygram_config=anygram_config)
        self.tokenizers = []
        for pieces in trained:
            entries = [(k, None, v) for k, v in sorted(pieces, key=lambda t: (len(t[0]), t[0]))]
            assigned = _assign_ids(entries, self._reserved)[0]
            tok = Tokenizer({e[0]: (e[1], e[2]) for e in assigned if isinstance(e[0], bytes)})
            tok._set_added_tokens(self._reserved)
            self.tokenizers.append(tok)
        return self.tokenizers if self._multi else self.tokenizers[0]

    def _build_anygram_config(self, prune_rounds: int = 1):
        import ctypes
        try:
            from any_gram._binding import get_lib
        except ImportError as e:
            raise ImportError('High-order training (order != 1) requires any-gram>=0.1.2: '
                              'pip install -U "any-gram>=0.1.2"') from e

        lib = get_lib()
        if not hasattr(lib, 'ag_fit_trainer') or not hasattr(lib, 'ag_score_delete_words'):
            raise RuntimeError('High-order training requires any-gram>=0.1.2: '
                               'pip install -U "any-gram>=0.1.2"')
        ptr = lambda fn: ctypes.cast(fn, ctypes.c_void_p).value
        return (ptr(lib.ag_fit_trainer), ptr(lib.ag_score_delete_words), ptr(lib.ag_free),
                self._order_code, prune_rounds)
