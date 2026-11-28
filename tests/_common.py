"""Shared fixtures and path resolution for the BytePiece test suite.
Locates optional cached models and open corpora in a sibling workspace directory, and
falls back to training a tiny offline vocabulary when no cache is available.

Blogs:
- https://kexue.fm/archives/9752
"""

from __future__ import annotations

import os
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
WORK = Path(os.environ.get('BYTEPIECE_WORK', REPO.parent / 'tmp'))
MODEL_80K = WORK / 'models' / 'bytepiece.eu.plus.80k.model'
OPEN_50K_BPK = WORK / 'models' / 'open_50k_anchor.bpk'
OPEN_EVAL_DIR = WORK / 'data' / 'open_bench_data' / 't32_e8'
WUDAO_00000 = Path('/data/WuDaoCorpus_me_shuf/00000.json')
LEGACY_TRAIN_10K = WORK / 'data' / 'legacy' / 'orig_train_10000_50000.model'

SAMPLE_DOCS = [
    '今天天气不错，我们一起去公园散步。',
    'Hello, world! BytePiece is a byte-level Unigram tokenizer.',
    'def add(a, b):\n    return a + b\n',
    '随机分词与完美采样：Viterbi Sampling。12345 😀\n\n',
] * 25


def write_sample_json_model(path: Path) -> Path:
    """Use the cached 80k JSON model if present; otherwise train a tiny JSON model offline."""
    if MODEL_80K.exists():
        return MODEL_80K
    from bytepiece import Trainer
    tr = Trainer(max_vocab_size=1000, min_count=2).train(SAMPLE_DOCS, workers=2, verbose=False)
    tr.save(str(path))
    return path
