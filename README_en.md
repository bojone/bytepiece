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
  <a href="https://github.com/bojone/bytepiece/blob/main/docs/implementation_en.md">Implementation</a> ·
  <a href="https://github.com/bojone/bytepiece/blob/main/docs/benchmarks_en.md">Benchmarks</a> ·
  <a href="https://github.com/bojone/bytepiece/blob/main/models/README_en.md">Models</a> ·
  <a href="https://github.com/bojone/bytepiece/blob/main/docs/CHANGELOG_en.md">Changelog</a> ·
  <a href="https://github.com/bojone/bytepiece/blob/main/tests/README_en.md">Tests</a> &nbsp;|&nbsp;
  <a href="https://github.com/bojone/bytepiece/blob/main/README.md">中文</a>
</p>

</div>

**BytePiece** is a byte-based Unigram tokenizer. It learns a vocabulary of pieces and their scores from a corpus. By default, it chooses the segmentation with the highest sum of piece scores. Spaces, punctuation and line breaks can all occur inside a piece, so a newline and the indentation that follows it can form a single token.

How will a tokenizer trained on just four sentences split `今天天气不错` (the weather is nice today)? The training corpus contains `今天` (today), `天气` (weather) and `不错` (nice), but never the full sentence.

## Quickstart

BytePiece requires Python 3.8+ and NumPy. Building from source also requires a C++17 compiler.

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

**One piece.** `天气` occurs in both of the first two sentences. The tokenizer learns it as a single piece, so one ID represents its six UTF-8 bytes. All three pieces in this example can be decoded separately. In general, a character can span several pieces. To recover the text, decode the entire ID sequence as in the last line.

**The whole sentence.** Six Chinese characters occupy 18 bytes. The three tokens therefore cover six bytes each on average, or 6 B/Tok. This ratio measures sequence length. To measure how predictable the sequence is, we also need a language model.

## Core features

| Question | Interface and conventions |
| :--- | :--- |
| What can I tokenize? | BytePiece normalizes `str` input to NFC and encodes it as UTF-8. It preserves `bytes` input as supplied. The trained vocabulary retains all 256 single bytes. |
| How do I control vocabulary size and sequence length? | `max_vocab_size` caps the vocabulary. `min_compression` sets a target minimum B/Tok on the training corpus. Use either or both. If they conflict, the vocabulary cap takes priority. |
| Which model scores deletions? | The default is `order=1`. Higher orders use [any-gram](https://github.com/bojone/any-gram) with its document-prefix cache enabled by default. Set `cache=False` to use the base model alone. |
| Can the same input have several segmentations? | By default, `encode()` uses Viterbi to maximize the total score. Set `alpha >= 0` to sample instead. At `alpha=0`, all valid segmentations are equally likely. For a fixed seed and batch, the sample is independent of the thread count. |
| How do I process a batch? | `encode_batch()` returns a list of IDs per document. `encode_batch_flat()` returns a flat NumPy array of IDs and an array of document offsets. Both support multiple threads. |
| How do I use the tokenizer with a model? | The [user guide](https://github.com/bojone/bytepiece/blob/main/docs/guide_en.md) covers special tokens, fill-in-the-middle (FIM) training, chat templates, streaming decoding and export to Hugging Face and SentencePiece. The [model catalog](https://github.com/bojone/bytepiece/blob/main/models/README_en.md) provides pretrained vocabularies. |

## Algorithm

**How does BytePiece learn a vocabulary?** Grow-and-Prune starts with all 256 single bytes. It first expands the candidate vocabulary, then decides which pieces to keep.

| Stage | Alternatives | Selection criterion |
| :--- | :--- | :--- |
| Grow | Keep adjacent pieces `u` and `v` separate or merge them into `uv`. | Estimate the savings under a unigram model and add profitable merges in batches. |
| Prune | Keep `uv` or disable it and segment its bytes using the remaining pieces. | Use leave-one-document-out statistics to estimate the change in prediction cost. Select deletions subject to the vocabulary and sequence length budgets. |

**Where does the higher-order model enter?** `order` selects the model that scores splits during pruning. Grow ranks merges by unigram gain even when Prune uses an unbounded-order model. Higher-order pruning runs for up to two rounds. Each round starts by tokenizing the corpus and counting pieces with the current vocabulary. The final vocabulary may be smaller than the cap. After training, tokenization and sampling require only the exported Unigram vocabulary.

On Linux or macOS, install a C++17 compiler and run `pip install -U "bytepiece[high-order]"` to install `any-gram>=0.2.0` for higher-order training. For example, `Trainer(max_vocab_size=64000, order='inf')` prunes with the cached unbounded-order model. The cache uses only the observed prefix and resets at each document boundary.

[Derivation](https://github.com/bojone/bytepiece/blob/main/docs/algorithm_en.md) · [Implementation](https://github.com/bojone/bytepiece/blob/main/docs/implementation_en.md) · [Higher-order split scoring](https://github.com/bojone/any-gram/blob/main/docs/perturbation_en.md)

## Performance

### Pruning and held-out prediction cost

**Vary the pruning method and keep the training corpus fixed.** All four runs used 900 MB of Chinese, English and code, a vocabulary cap of 64,000 and 16 threads. The first row uses unigram pruning. The other three use unbounded-order pruning. Their labels name the any-gram version: 0.1.3 with BytePiece 1.0.1, or 0.2.0 with BytePiece 1.0.2.

For each vocabulary we re-encoded the training corpus and the same 24 MB held-out set, then fitted any-gram 0.2.0 and measured unbounded-order bits per byte (BPB). **Read down a column to compare pruning methods. Read across a row to see the effect of the cache at evaluation time.**

| Pruning | Vocab | Time (s) | Peak (GiB) | Held-out B/Tok | Base BPB ↓ | + Cache BPB ↓ |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Unigram | 63,999 | 32.11 | 1.83 | 5.1724 | 1.571255 | 1.253233 |
| 0.1.3 Base | 29,188 | 119.62 | 9.27 | 3.1775 | 1.473590 | 1.169013 |
| 0.2.0 Base | 15,835 | 152.76 | 8.32 | 2.5944 | **1.467771** | 1.170006 |
| 0.2.0 + Cache | 30,204 | 165.42 | 7.29 | 3.1407 | 1.474282 | **1.166264** |

Higher B/Tok means shorter sequences; lower BPB means lower prediction cost. Compared with 0.2.0 base pruning, cached pruning produced **17.39% fewer held-out tokens** and reduced cached BPB from 1.170006 to 1.166264. For base BPB, `cache=False` gave the lowest score in this comparison.

![Bits saved per 1,000 bytes relative to pruning with the earlier base at three training sizes](https://raw.githubusercontent.com/bojone/bytepiece/main/docs/assets/pruning_comparison.svg)

### Training and encoding speed

On 96 MB of mixed text, BytePiece 1.0.2 trained and saved a 49,995-entry vocabulary in **4.32 seconds** with a peak RSS of **646.8 MiB** using the default unigram pruning, a 50k cap and 32 threads. Single-thread encoding reached 48.1 MB/s for Chinese, 23.6 MB/s for English and 30.2 MB/s for code.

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

## License

[Apache License 2.0](https://github.com/bojone/bytepiece/blob/main/LICENSE)

## Community

QQ group: 67729435. To join the WeChat group, add the bot `spaces_ac_cn`.
