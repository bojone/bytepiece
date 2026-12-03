"""Unsupervised Byte-based N-gram Language Model (BNLM) trainer.
Streams the corpus through shared-memory C++ workers to count N-grams and candidate pieces,
optionally calibrates byte boundary (BOW/EOW) probabilities from an intermediate Unigram
vocabulary for a cleaner final re-segmentation pass, then prunes multi-size vocabularies.

Blogs:
- https://kexue.fm/archives/9752
- https://kexue.fm/archives/3956
"""

from __future__ import annotations

import os
import sys
import math
from base64 import b64encode

from tqdm import tqdm

from . import _core
from .tokenizer import Tokenizer, FIRST_PIECE_ID, _write_json
from .pipeline import AddedToken, _added_entries, _assign_ids


class _Corpus:
    """Re-iterable progress-bar view labeling successive C++ corpus passes."""

    DESCS = ('Count Ngrams', 'Count Pieces', 'Recount Pieces')

    def __init__(self, texts, verbose: bool):
        self.texts, self.verbose = texts, verbose
        self.passes = 0

    def __iter__(self):
        desc = self.DESCS[min(self.passes, len(self.DESCS) - 1)]
        self.passes += 1
        return iter(tqdm(self.texts, desc=desc)) if self.verbose else iter(self.texts)


class Trainer:
    """BNLM-based unsupervised trainer for BytePiece Unigram models."""

    def __init__(self,
                 order: int = 6,
                 max_vocab_size: int | list[int] = 10000,
                 max_piece_length: int | float | None = 36,
                 min_count: int = 2,
                 isolate_digits: bool = False,
                 ensure_unicode: bool = True,
                 boundary_calibration: bool = True,
                 special_tokens: str | AddedToken | list | dict | None = None):
        if not 1 <= order <= 7:
            raise ValueError('order must be between 1 and 7')
        mpl = max_piece_length
        if mpl is not None and not (mpl >= 1 or mpl == math.inf):
            raise ValueError('max_piece_length must be >= 1, None, or math.inf')
        self.order, self.max_piece_length, self.min_count = order, max_piece_length, min_count
        self.isolate_digits, self.ensure_unicode = isolate_digits, ensure_unicode
        self.boundary_calibration = boundary_calibration
        entries = _added_entries(special_tokens or (), atomic=True, special=True)
        self._reserved = [tuple(e) for e in _assign_ids(entries, overwrite=False)[0]]
        sizes = max_vocab_size if isinstance(max_vocab_size, (list, tuple)) else [max_vocab_size]
        self.max_vocab_size = sorted(sizes, reverse=True)

    def train(self,
              texts,
              workers: int = 1,
              batch_size: int = 1000,
              verbose: bool = True) -> Trainer:
        """Train on a re-iterable corpus using shared-memory C++ worker threads."""
        if iter(texts) is texts:
            raise TypeError('texts must be a re-iterable collection (not a one-shot generator), '
                            'because training reads the corpus multiple times')
        workers = workers if workers and workers > 0 else (os.cpu_count() or 1)
        mpl = self.max_piece_length
        limit = sys.maxsize if mpl is None or math.isinf(mpl) else int(mpl)
        sizes = [max(FIRST_PIECE_ID, s - len(self._reserved)) for s in self.max_vocab_size]
        trained = _core.train(_Corpus(texts, verbose),
                              sizes,
                              order=self.order,
                              min_count=self.min_count,
                              max_piece_length=limit,
                              isolate_digits=self.isolate_digits,
                              ensure_unicode=self.ensure_unicode,
                              boundary_calibration=self.boundary_calibration,
                              workers=workers,
                              batch_size=batch_size)
        self.pieces = [dict(p) for p in trained]
        return self

    @staticmethod
    def dump(pieces: dict, reserved=()) -> dict:
        items = sorted(pieces.items(), key=lambda t: (len(t[0]), t[0]))
        entries = [(k, None, k.decode(errors='ignore'), v) for k, v in items]
        assigned = _assign_ids(entries, reserved)[0]
        return {
            b64encode(k).decode(): [tid, text, v]
            for k, tid, text, v, *_ in assigned if isinstance(k, bytes)
        }

    def to_tokenizer(self, index: int = 0) -> Tokenizer:
        """Build a Tokenizer with trained pieces and reserved special tokens."""
        tok = Tokenizer(self.dump(self.pieces[index], self._reserved))
        tok._set_added_tokens(self._reserved)
        return tok

    def save(self, path: str | os.PathLike, format: str | None = None) -> None:
        """Save trained model(s) as JSON (default) or binary ('binary' / '.bpk')."""
        paths = [path] if len(self.pieces) == 1 else [f'{path}.{s}' for s in self.max_vocab_size]
        for idx, (pieces, out_path) in enumerate(zip(self.pieces, paths)):
            if format == 'binary' or (format is None and str(out_path).endswith('.bpk')):
                self.to_tokenizer(idx).save_binary(out_path)
            else:
                _write_json(out_path, self.dump(pieces, self._reserved), indent=4)


def convert_to_bytepiece(pieces: dict, path: str | os.PathLike) -> None:
    counts = {k.encode() if isinstance(k, str) else k: v for k, v in pieces.items()}
    pruned = _core.prune(counts, [len(counts) + FIRST_PIECE_ID + 256],
                         max_piece_length=sys.maxsize,
                         min_count=1)[0]
    _write_json(path, Trainer.dump(dict(pruned)), indent=4)
