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
    '明天可能会下雨，出门记得带伞。',
    '春天的公园百花齐放，很多人都喜欢去散步。',
    'Hello, world! BytePiece is a byte-level Unigram tokenizer.',
    'The weather is nice today, so we went for a walk.',
    'Training a tokenizer on open datasets is easy to reproduce.',
    'def add(a, b):\n    return a + b\n',
    'def greet(name):\n    print(f"Hello, {name}!")\n',
    'import json\nfrom pathlib import Path\n',
    '随机分词与完美采样：Viterbi Sampling。12345 😀\n\n',
    'BNLM 训练算法不需要任何预切分，直接处理 UTF-8 字节流。',
    '多线程共享内存让训练速度大幅提升，内存占用显著降低。',
    '分词器是大语言模型的重要组件，直接影响训练和推理效率。',
    'Perfect sampling draws segmentations from the Boltzmann distribution.',
    'Zero-copy NumPy batch encoding reaches hundreds of MB/s.',
    'e\u0301 cafe\u0301 ﬁ ①２３ NFC normalization test\n',
    '结构化输出支持 Offset Mapping、截断、填充与张量返回。',
    '流式增量解码会缓存不完整的 UTF-8 字节，适配逐 token 生成。',
    'def fib(n):\n    return n if n < 2 else fib(n - 1) + fib(n - 2)\n',
    'Special tokens like <|im_start|> and <|im_end|> can be reserved.',
]


def write_sample_json_model(path: Path) -> Path:
    """Use the cached 80k JSON model if present; otherwise train a tiny JSON model offline."""
    if MODEL_80K.exists():
        return MODEL_80K
    from bytepiece import Trainer
    tr = Trainer(max_vocab_size=1000, min_count=2).train(SAMPLE_DOCS, workers=2, verbose=False)
    tr.save(str(path))
    return path
