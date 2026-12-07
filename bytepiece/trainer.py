"""Unsupervised Byte-based N-gram Language Model (BNLM) trainer.
Streams the corpus through shared-memory C++ workers to count N-grams and candidate pieces,
scales the N-gram count threshold automatically from corpus bytes and vocabulary size,
calibrates byte boundary (BOW/EOW) probabilities from an intermediate Unigram vocabulary
for a cleaner final re-segmentation pass, and returns trained Tokenizer objects.

Blogs:
- https://kexue.fm/archives/9752
- https://kexue.fm/archives/3956
- https://kexue.fm/archives/12036
- https://kexue.fm/archives/12042
"""

from __future__ import annotations

import os
import sys
import math
import numbers

from tqdm import tqdm

from . import _core
from .tokenizer import Tokenizer, FIRST_PIECE_ID
from .pipeline import AddedToken, _added_entries, _assign_ids


class _Corpus:
    """Re-iterable progress-bar view labeling successive C++ corpus passes."""

    DESCS = ('Count Ngrams', 'Count Pieces', 'Recount Pieces')

    def __init__(self, texts, verbose: bool, bidirectional: bool = False):
        self.texts, self.verbose, self.bidirectional = texts, verbose, bidirectional
        self.passes = 0

    def __iter__(self):
        desc = self.DESCS[min(self.passes, len(self.DESCS) - 1)]
        if self.bidirectional and self.passes > 0:
            side = 'L2R' if self.passes % 2 == 1 else 'R2L'
            desc = f'{desc} ({side})'
        self.passes += 1
        return iter(tqdm(self.texts, desc=desc)) if self.verbose else iter(self.texts)


class Trainer:
    """BNLM-based unsupervised trainer producing BytePiece Tokenizer objects."""

    _DIRECTIONS = {'l2r': 0, 'r2l': 1, 'bi-am': 2, 'bi-gm': 3}

    def __init__(self,
                 order: int = 6,
                 max_vocab_size: int | list[int] = 10000,
                 max_piece_length: int | float | None = 36,
                 min_count: int | str = 'auto',
                 isolate_digits: bool = False,
                 ensure_unicode: bool = True,
                 boundary_calibration: bool = True,
                 direction: str = 'l2r',
                 special_tokens: str | AddedToken | list | dict | None = None):
        if not 1 <= order <= 7:
            raise ValueError('order must be between 1 and 7')
        mpl = max_piece_length
        if mpl is not None and not (mpl >= 1 or mpl == math.inf):
            raise ValueError('max_piece_length must be >= 1, None, or math.inf')
        if min_count != 'auto' and not (isinstance(min_count, numbers.Integral) and min_count >= 1):
            raise ValueError("min_count must be 'auto' or an int >= 1")
        if direction not in self._DIRECTIONS:
            raise ValueError("direction must be 'l2r', 'r2l', 'bi-am', or 'bi-gm'")
        self.order, self.max_piece_length, self.min_count = order, max_piece_length, min_count
        self.isolate_digits, self.ensure_unicode = isolate_digits, ensure_unicode
        self.boundary_calibration, self.direction = boundary_calibration, direction
        entries = _added_entries(special_tokens or (), atomic=True, special=True)
        self._reserved = [tuple(e) for e in _assign_ids(entries, overwrite=False)[0]]
        self._multi = isinstance(max_vocab_size, (list, tuple))
        if self._multi and not max_vocab_size:
            raise ValueError('max_vocab_size list must not be empty')
        sizes = max_vocab_size if self._multi else [max_vocab_size]
        self.max_vocab_size = sorted(sizes, reverse=True)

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
        trained = _core.train(_Corpus(texts, verbose, self.direction in ('bi-am', 'bi-gm')),
                              sizes,
                              order=self.order,
                              min_count=0 if self.min_count == 'auto' else self.min_count,
                              max_piece_length=limit,
                              isolate_digits=self.isolate_digits,
                              ensure_unicode=self.ensure_unicode,
                              boundary_calibration=self.boundary_calibration,
                              direction=self._DIRECTIONS[self.direction],
                              workers=workers,
                              batch_size=batch_size)
        self.tokenizers = []
        for pieces in trained:
            entries = [(k, None, v) for k, v in sorted(pieces, key=lambda t: (len(t[0]), t[0]))]
            assigned = _assign_ids(entries, self._reserved)[0]
            tok = Tokenizer({e[0]: (e[1], e[2]) for e in assigned if isinstance(e[0], bytes)})
            tok._set_added_tokens(self._reserved)
            self.tokenizers.append(tok)
        return self.tokenizers if self._multi else self.tokenizers[0]
