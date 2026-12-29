<div align="center">

<p>
  <img src="https://raw.githubusercontent.com/bojone/bytepiece/main/docs/assets/banner.svg" alt="BytePiece — A Pure Byte-Based Minimum-Entropy Tokenizer" width="860"/>
</p>

<p align="center">
  <a href="https://pypi.org/project/bytepiece/"><img src="https://img.shields.io/badge/PyPI-v1.0.2-0D9488?style=flat-square&labelColor=334155" alt="PyPI v1.0.2"/></a>
  <a href="https://www.python.org/"><img src="https://img.shields.io/badge/Python-3.8%2B-D97706?style=flat-square&labelColor=334155" alt="Python 3.8+"/></a>
  <a href="https://github.com/bojone/bytepiece/blob/main/LICENSE"><img src="https://img.shields.io/badge/License-Apache_2.0-64748B?style=flat-square&labelColor=334155" alt="Apache-2.0"/></a>
</p>

<p align="center">
  <a href="https://github.com/bojone/bytepiece/blob/main/docs/guide_en.md">Guide</a> ·
  <a href="https://github.com/bojone/bytepiece/blob/main/docs/algorithm_en.md">Algorithm</a> ·
  <a href="https://github.com/bojone/bytepiece/blob/main/docs/implementation_en.md">Code</a> ·
  <a href="https://github.com/bojone/bytepiece/blob/main/docs/benchmarks_en.md">Benchmarks</a> &emsp; &emsp;
  <a href="https://github.com/bojone/bytepiece/blob/main/models/README_en.md">Models</a> ·
  <a href="https://github.com/bojone/bytepiece/blob/main/docs/CHANGELOG_en.md">Changelog</a> ·
  <a href="https://github.com/bojone/bytepiece/blob/main/tests/README_en.md">Tests</a> |
  <a href="https://github.com/bojone/bytepiece/blob/main/README.md">中文</a>
</p>

</div>

**BytePiece** is a Unigram tokenizer that works directly on UTF-8 bytes. It learns pieces without first splitting on spaces, punctuation, or line breaks. A Chinese word or a newline followed by indentation can each form a single token.

## Quickstart

```bash
pip install -U bytepiece
```

```python
from bytepiece import Trainer

corpus = [
    '今天天气还行',
    '今天的天气真好！',
    '这是一家不错的餐厅',
    '这个主意不错，大家都觉得可行。',
]
trainer = Trainer(max_vocab_size=1000)
tok = trainer.train(corpus, verbose=False)
ids = tok.encode('今天天气不错')
print([p.decode() for p in tok.ids_to_pieces(ids)])
assert tok.decode(ids) == '今天天气不错'
```

```text
['今天', '天气', '不错']
```

[Pretrained vocabularies](https://github.com/bojone/bytepiece/blob/main/models/README_en.md) are available. See the [user guide](https://github.com/bojone/bytepiece/blob/main/docs/guide_en.md) for training, tokenization and storage examples.

## Key features

- **Training budgets.** `max_vocab_size` caps vocabulary size. `min_compression` sets a minimum average number of bytes per token on the training corpus. Use either or both.
- **Higher-order pruning.** The default is `order=1`. Higher orders use [any-gram](https://github.com/bojone/any-gram) to score deletions, with the document-prefix cache enabled by default. Set `cache=False` for the base model alone.
- **Deterministic tokenization and perfect sampling.** Choose the most probable segmentation by default, or set `alpha >= 0` to sample from all valid segmentations. A fixed seed gives reproducible results across thread counts.
- **Batching and integration.** Use threaded NumPy batches, streaming decoding, special tokens, FIM and chat templates, or export to Hugging Face and SentencePiece.

## Algorithm

**Grow-and-Prune** starts with all 256 individual bytes and learns the vocabulary in two steps:

1. **Grow.** Tokenize with the current vocabulary using Viterbi, then merge a batch of adjacent pieces ranked by unigram gain.
2. **Prune.** Estimate the cost of splitting each piece by leaving out one document at a time. Select deletions by prediction cost and budget. Higher-order pruning runs for up to two rounds, each with fresh tokenization and counts.

Higher-order training requires `any-gram>=0.2.0`. On Linux or macOS, install a C++17 compiler and run `pip install -U "bytepiece[high-order]"`. For example, `Trainer(max_vocab_size=64000, order='inf')` prunes with the cached unbounded-order model. The cache uses only the observed document prefix and resets at document boundaries.

The final vocabulary can be smaller than the cap. After training, tokenization and sampling use only the exported Unigram vocabulary.

[Mathematical derivation](https://github.com/bojone/bytepiece/blob/main/docs/algorithm_en.md) · [Implementation](https://github.com/bojone/bytepiece/blob/main/docs/implementation_en.md)

## Performance

### Pruning and held-out prediction cost

Training used 900 MB of Chinese, English and code, a 64,000-token cap and 16 threads. The first row uses unigram pruning. The other three use unbounded-order pruning: BytePiece 1.0.1 with the earlier base, then 1.0.2 with the new base and with caching. Each vocabulary was evaluated at unbounded order with any-gram 0.2.0 on the same 24 MB held-out set. **Rows select pruning; the last two columns select scoring.**

| Pruning | Vocab | Time (s) | Peak (GiB) | Held-out B/Tok | Base BPB ↓ | + Cache BPB ↓ |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Unigram | 63,999 | 31.25 | 1.84 | 5.1724 | 1.571255 | 1.253233 |
| 0.1.3 Base | 29,188 | 108.88 | 9.28 | 3.1775 | 1.473590 | 1.169013 |
| 0.2.0 Base | 15,833 | 154.94 | 9.25 | 2.5752 | **1.467741** | 1.169774 |
| 0.2.0 + Cache | 30,349 | 181.67 | 7.76 | 3.1002 | 1.474727 | **1.167396** |

Higher B/Tok means shorter sequences; lower BPB means lower prediction cost. Compared with 0.2.0 base pruning, cached pruning produced **16.94% fewer held-out tokens** and reduced cached BPB from 1.169774 to 1.167396. For base BPB, `cache=False` gave the lowest score in this comparison.

![Bits saved per 1,000 bytes relative to pruning with the earlier base at three training sizes](https://raw.githubusercontent.com/bojone/bytepiece/main/docs/assets/pruning_comparison.svg)

### Training and encoding speed

In the BytePiece 1.0.0 unigram benchmark, training on 96 MB with a 50k cap and 32 threads took **3.96 seconds** and peaked at **640 MB**. The chart reports single-thread encoding throughput.

![BytePiece 1.0.0 Training Efficiency and Encoding Throughput](https://raw.githubusercontent.com/bojone/bytepiece/main/docs/assets/performance_overview.svg)

[Benchmarks and reproduction](https://github.com/bojone/bytepiece/blob/main/docs/benchmarks_en.md) · [Changelog and migration](https://github.com/bojone/bytepiece/blob/main/docs/CHANGELOG_en.md)

## Further reading (in Chinese)

- [BytePiece: A More Pure and Higher-Compression Tokenizer](https://kexue.fm/archives/9752)
- [Minimum Entropy Principle (II): Vocabulary Construction](https://kexue.fm/archives/5476)
- [Random Segmentation: From Viterbi Decoding to Viterbi Sampling](https://kexue.fm/archives/9768)
- [Random Segmentation Revisited: From Viterbi Sampling to Perfect Sampling](https://kexue.fm/archives/9811)

## Citation

```bibtex
@misc{bytepiece2023,
  title={{BytePiece}: A Pure Byte-Based Minimum-Entropy Tokenizer},
  author={Jianlin Su},
  year={2023},
  howpublished={\url{https://github.com/bojone/bytepiece}},
}
```

## Communication

QQ Group: 67729435, for WeChat group please add robot spaces_ac_cn
