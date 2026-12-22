<div align="center">

<p>
  <img src="https://raw.githubusercontent.com/bojone/bytepiece/main/docs/assets/banner.svg" alt="BytePiece — A Pure Byte-Based Minimum-Entropy Tokenizer" width="860"/>
</p>

<p align="center">
  <a href="https://pypi.org/project/bytepiece/"><img src="https://img.shields.io/badge/PyPI-v1.0.1-0D9488?style=flat-square&labelColor=334155" alt="PyPI v1.0.1"/></a>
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

Prefer to skip training? [Download a vocabulary](https://github.com/bojone/bytepiece/blob/main/models/README_en.md) or see the [user guide](https://github.com/bojone/bytepiece/blob/main/docs/guide_en.md) for training, tokenization, and storage examples.

## Key features

- **Training budgets.** `max_vocab_size` caps vocabulary size. `min_compression` sets a minimum average number of bytes per token on the training corpus. Use either or both.
- **Context-aware pruning.** The default is `order=1`. Use `order=6` or `'inf'` to account for preceding tokens when choosing pieces. Higher orders need [`any-gram>=0.1.3`](https://github.com/bojone/any-gram) only during training. Inference uses the same Unigram decoder.
- **Deterministic tokenization and perfect sampling.** Choose the most probable segmentation by default, or set `alpha >= 0` to sample from all valid segmentations. A fixed seed gives reproducible results across thread counts.
- **Batching and integration.** Use threaded NumPy batches, streaming decoding, special tokens, FIM and chat templates, or export to Hugging Face and SentencePiece.

## Algorithm

**Grow-and-Prune** starts with all 256 individual bytes and learns the vocabulary in two steps:

1. **Grow.** Apply Viterbi tokenization with the current vocabulary, then merge a batch of adjacent pieces selected by the change in entropy.
2. **Prune.** Estimate the cost of splitting each piece with document-level leave-one-out scoring. Prune by deletion loss and budget. A long string repeated in just one document may not generalize.

The final vocabulary can be smaller than the cap. At inference time the tokenizer finds the most probable path through the text or samples a path according to its probability.

[Mathematical derivation](https://github.com/bojone/bytepiece/blob/main/docs/algorithm_en.md) · [Implementation](https://github.com/bojone/bytepiece/blob/main/docs/implementation_en.md)

## Performance

### What changes with the pruning order?

We trained on 900 MB of Chinese, English, and code with a 64,000-token cap and 32 threads. **B/Tok** measures bytes per token; higher means shorter sequences. **BPB-n** measures the bits per original byte needed to predict held-out text with an order-n language model; lower means easier prediction.

| `order` | Actual vocab | Training | Peak RAM | B/Tok ↑ | BPB-6 ↓ | BPB-∞ ↓ |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `1` | 63,999 | **23.04 s** | **1.96 GB** | **4.985** | 1.7203 | 1.7074 |
| `6` | 38,776 | 76.39 s | 8.52 GB | 3.712 | **1.6423** | 1.6217 |
| `'inf'` | 29,188 | 79.66 s | 9.47 GB | 3.170 | 1.6505 | **1.6082** |

`order='inf'` lowered BPB-∞ by **5.81%** but produced longer token sequences. To control sequence length instead, try `Trainer(min_compression=4.0, order='inf')`. On the same training data it learned 35,467 tokens, reaching 4.048 B/Tok on training data and 3.878 on held-out text.

![Compression vs. High-Order BPB-∞ Trade-off (900 MB Cross-Library)](https://raw.githubusercontent.com/bojone/bytepiece/main/docs/assets/pareto_bpb_compression.svg)

### Training and encoding speed

On the 96 MB open corpus with a 50k vocabulary target, default BytePiece training took **3.96 seconds** on 32 threads and peaked at **640 MB**. Encoding rates below are single-thread measurements.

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
