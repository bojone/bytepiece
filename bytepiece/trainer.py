"""Unsupervised bottom-up minimum-entropy trainer for BytePiece.
Starts from the 256 raw bytes and grows the vocabulary via multi-round streaming
Viterbi decoding and exact 1-gram NLL-reduction pair merging, followed by
Grow-and-Trim entropy-loss pruning to produce BytePiece Tokenizer objects.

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
    """Unsupervised minimum-entropy trainer producing BytePiece Tokenizer objects."""

    def __init__(self,
                 max_vocab_size: int | list[int] = 10000,
                 max_piece_length: int | float | None = 36,
                 isolate_digits: bool = False,
                 ensure_unicode: bool = True,
                 special_tokens: str | AddedToken | list | dict | None = None):
        mpl = max_piece_length
        if mpl is not None and not (mpl >= 1 or mpl == math.inf):
            raise ValueError('max_piece_length must be >= 1, None, or math.inf')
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
        trained = _core.train(texts,
                              sizes,
                              max_piece_length=limit,
                              isolate_digits=self.isolate_digits,
                              ensure_unicode=self.ensure_unicode,
                              workers=workers,
                              batch_size=batch_size,
                              verbose=verbose)
        self.tokenizers = []
        for pieces in trained:
            entries = [(k, None, v) for k, v in sorted(pieces, key=lambda t: (len(t[0]), t[0]))]
            assigned = _assign_ids(entries, self._reserved)[0]
            tok = Tokenizer({e[0]: (e[1], e[2]) for e in assigned if isinstance(e[0], bytes)})
            tok._set_added_tokens(self._reserved)
            self.tokenizers.append(tok)
        return self.tokenizers if self._multi else self.tokenizers[0]
