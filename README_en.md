[[中文](https://github.com/bojone/bytepiece/blob/main/README.md)|English]

# BytePiece
BytePiece is a pure Byte-based Unigram tokenizer: it operates directly on UTF-8 bytes without whitespace, punctuation, or newline pre-tokenization, learns high-compression vocabularies via an unsupervised **Byte-based N-gram Language Model (BNLM)**, and natively supports linear-time **perfect randomized tokenization (Perfect Sampling)**.

**What's new (`0.9.3`, vs. previous `0.9.2`)**: Introduces **bidirectional BNLM pre-segmentation with deferred fusion** (`direction='l2r' | 'r2l' | 'bi-am' | 'bi-gm'`), using mirrored scans and symmetric fusion to eliminate the directional bias of unidirectional pre-segmentation—`bi-am` lowers mixed `BPB` by **0.32%–0.58%** across 96 / 300 / 900 MB (beating L2R on ZH, EN, and Code `BPB` at every scale), `bi-gm` improves both Chinese `B/Tok` and `BPB`, and deferred fusion keeps bidirectional peak memory near unidirectional levels (default `l2r` remains bit-identical to `0.9.2`). Both **JSON and `.bpk` (v3) now store exact raw integer counts** for strictly bit-identical bidirectional conversion, with a new `piece_count()` API. Finally, **`tqdm` is removed** in favor of built-in C++ stage progress logging (covering coarse/fine pruning and boundary calibration), leaving `numpy` as the sole runtime dependency (see the [Changelog](https://github.com/bojone/bytepiece/blob/main/docs/CHANGELOG_en.md)).

## Documentation

- [User Guide](https://github.com/bojone/bytepiece/blob/main/docs/guide_en.md) ([中文](https://github.com/bojone/bytepiece/blob/main/docs/guide.md)): training options, tokenization & batching, special tokens, LLM pipelines, model saving & ecosystem export, and API reference.
- [Algorithm & Mathematical Principles](https://github.com/bojone/bytepiece/blob/main/docs/algorithm_en.md) ([中文](https://github.com/bojone/bytepiece/blob/main/docs/algorithm.md)): BNLM training derivation, full-segment Viterbi decoding, piece pruning, and perfect sampling proof.
- [Implementation Walkthrough](https://github.com/bojone/bytepiece/blob/main/docs/implementation_en.md) ([中文](https://github.com/bojone/bytepiece/blob/main/docs/implementation.md)): data structures and optimizations in `trainer.py`, `tokenizer.py`, and `_core.cpp`.
- [Benchmarks & Reproducible Evaluation](https://github.com/bojone/bytepiece/blob/main/docs/benchmarks_en.md) ([中文](https://github.com/bojone/bytepiece/blob/main/docs/benchmarks.md)): open-corpus comparisons of the latest release against mainstream libraries on training, deterministic/randomized tokenization, and compression, plus the one-command script ([`docs/run_benchmark.py`](https://github.com/bojone/bytepiece/blob/main/docs/run_benchmark.py)).
- [Changelog](https://github.com/bojone/bytepiece/blob/main/docs/CHANGELOG_en.md) ([中文](https://github.com/bojone/bytepiece/blob/main/docs/CHANGELOG.md)): release notes since `0.8.0`.
- [Test Suite](https://github.com/bojone/bytepiece/blob/main/tests/README_en.md) ([中文](https://github.com/bojone/bytepiece/blob/main/tests/README.md)): full parameter matrix, API roundtrips, fuzzing, regression anchors, and Sanitizer instructions.
- Blog posts: [BytePiece](https://kexue.fm/archives/9752), [Viterbi Sampling](https://kexue.fm/archives/9768), [Perfect Sampling](https://kexue.fm/archives/9811), [Boundary Calibration](https://kexue.fm/archives/12036), [Threshold Scaling Law](https://kexue.fm/archives/12042).

## Key Features

- **High compression & language-agnostic**: Pure UTF-8 byte-stream modeling with no regex, whitespace, or newline pre-tokenization; BNLM with explicit BOW/EOW boundary calibration, a parameter-free adaptive count threshold, and cutoff-free unified halving pruning (coarse count-halving + deduplication + exact deletion-NLL refinement) discovers high-quality words and cross-line structures (e.g., code indentation `\n    `) without predefined word boundaries or multi-round EM, with optional bidirectional modes (`L2R / R2L / BI-AM / BI-GM`) to eliminate directional bias.
- **Fast training & low memory**: Built-in C++17 engine (Double-Array Trie + open-addressed flat hash maps + shared-memory multithreaded pipeline) with `numpy` as the only runtime dependency; training is strictly deterministic regardless of thread count.
- **Full-segment exact decoding & perfect sampling**: Ring-buffer scores + 1-byte length backpointers, with single-thread and 32-thread zero-copy NumPy batching; perfect sampling strictly follows the full-length Boltzmann distribution and is token-for-token reproducible across thread counts under the same seed.
- **Production-ready LLM pipeline**: Compact `.bpk` binary models (millisecond `mmap` loading) and one-entry-per-line human-readable `.json` vocabularies (both storing raw counts with bit-identical bidirectional conversion), native `pickle`, orthogonal `atomic × special` token controls, pair/FIM/chat templates (including `{% generation %}` SFT assistant masks), offset mapping/truncation/padding, streaming UTF-8 decoding, and HuggingFace / Transformers / SentencePiece export.

## Algorithm Principles

BytePiece's compression advantage comes from its **BNLM training algorithm** (originally introduced in [Unsupervised Word Segmentation Based on Language Models](https://kexue.fm/archives/3956)): it maps every segmentation to a combination of byte-level N-gram conditional probabilities, incorporates [explicit BOW/EOW boundary calibration](https://kexue.fm/archives/12036) and an [adaptive count threshold](https://kexue.fm/archives/12042) to discover words over boundary-free byte streams via dynamic programming, and applies unified halving pruning that combines coarse count-halving, wasted-piece elimination, and exact deletion-NLL refinement. Randomized tokenization builds on [From Viterbi Decoding to Viterbi Sampling](https://kexue.fm/archives/9768) and [From Viterbi Sampling to Perfect Sampling](https://kexue.fm/archives/9811), achieving exact posterior sampling in linear time. See [Algorithm & Mathematical Principles](https://github.com/bojone/bytepiece/blob/main/docs/algorithm_en.md) for full derivations.

## Installation

BytePiece supports Python 3.8+ and only requires `numpy` at runtime; building from source needs only a C++17 compiler (gcc/clang/MSVC):
```bash
pip install -U bytepiece
pip install .              # or build and install from source
```
Optional dependencies: `jinja2` for Jinja chat templates (or pass a Python callable), `tokenizers` for HuggingFace JSON export, and `transformers` for the `PreTrainedTokenizerFast` adapter.

## Quickstart

BytePiece exposes two main classes, `Trainer` (training) and `Tokenizer` (tokenization). Train and tokenize in just a few lines:

```python
from bytepiece import Trainer

corpus = ['今天天气还行', '今天的天气真好！', '这是一家不错的餐厅', '这个主意不错，大家都觉得可行。']
tokenizer = Trainer(max_vocab_size=1000).train(corpus, workers=4, verbose=False)
ids = tokenizer.encode('今天天气不错')
assert tokenizer.decode(ids) == '今天天气不错'
print([p.decode() for p in tokenizer.ids_to_pieces(ids)])  # ['今天', '天气', '不错']
```

### Training

Training reads the corpus two or three times (three with boundary calibration enabled by default); pass a `list` or a re-iterable class (one-shot generators are not supported, and the corpus is streamed rather than loaded all at once):
```python
import json
from bytepiece import Trainer

class corpus:
    def __iter__(self):
        with open('data_sample.json') as f:
            for l in f:
                yield json.loads(l)['text']

tokenizer = Trainer(order=6, max_vocab_size=100000).train(corpus(), workers=64)
tokenizer.save('bytepiece.bpk')          # compact binary (recommended); use 'bytepiece.json' for inspectable JSON
```

- `order`: N-gram order (`1~7`, default `6`); `max_vocab_size`: target vocabulary cap (may be slightly smaller after pruning; pass a list like `[100000, 50000]` to get a `list[Tokenizer]` in one run); `min_count`: minimum N-gram count threshold for BNLM, default `'auto'` scales with corpus bytes and vocabulary size (or pass a positive integer to fix it).
- `workers`: shared-memory C++ threads; results are fully deterministic regardless of thread count.
- Optional constraints: `boundary_calibration=True` (default) calibrates BOW/EOW boundary probabilities from an intermediate vocabulary and re-segments to reduce phrase gluing; `isolate_digits=True` splits digits into single characters; `ensure_unicode=True` (default) keeps multi-byte tokens valid standalone Unicode.
- Reserved control tokens: pass `special_tokens=['<|im_start|>', '<|im_end|>']` to count them within `max_vocab_size` at fixed consecutive IDs `3, 4, ...`, pre-registered on the returned tokenizer.
- External frequency dicts: `Tokenizer({'你好': 100, '世界': 80}, prune=True)` prunes wasted pieces and adds full 256-byte fallback directly, without retraining.

### Tokenization & Batching

```python
from bytepiece import Tokenizer

tokenizer = Tokenizer('bytepiece.bpk')   # enables zero-copy mmap loading automatically
texts = ["Today's weather is great", 'Hello world!']
batch_ids = tokenizer.encode_batch(texts, num_threads=8)
# Zero-copy NumPy API (recommended for large-scale preprocessing): texts[i] -> ids[offsets[i]:offsets[i+1]]
ids, offsets = tokenizer.encode_batch_flat(texts, num_threads=8)
```

For advanced usage (special-token allow/block lists & anti-injection, `TemplateProcessor` pairs, FIM, chat templates & SFT `{% generation %}` assistant masks, truncation/overflow/padding/offsets, streaming decode, `save_pretrained`, and HF/SP export), see the complete examples in the [User Guide](https://github.com/bojone/bytepiece/blob/main/docs/guide_en.md).

## Performance Summary

Measured on open datasets (Xeon 8575C, 1:1:1 mix of Chinese Wikipedia, English Wikipedia & GitHub Python, 32 MB each = 96 MB total, 50k vocab, 32 threads; reproduce with `python docs/run_benchmark.py`):

|  | Training Time↓ | Peak Memory↓ | ZH B/Tok↑ | Code B/Tok↑ | Mixed B/Tok↑ | Mixed Bit/B↓ | ZH 1-thread↑ |
| :----: | :----: | :----: | :----: | :----: | :----: | :----: | :----: |
| **BytePiece 0.9.3 (default L2R)** | **5.65s** | **885 MB** | 4.496 | 5.011 | 4.661 | **2.7530** | **61.2 MB/s** |
| SP-Unigram `0.2.3` (default) | 70.32s | 1,885 MB | 4.184 | 2.357 | 3.269 | 3.0984 | 26.5 MB/s |
| SP-Unigram `0.2.3` (compression-tuned) | 91.79s | 2,417 MB | 4.505 | 4.473 | 4.435 | 2.8675 | 26.9 MB/s |
| SP-BPE `0.2.3` (default) | 13.27s | 1,686 MB | 4.266 | 2.473 | 3.431 | 3.1758 | 15.0 MB/s |
| SP-BPE `0.2.3` (compression-tuned) | 13.05s | 2,333 MB | **4.639** | 4.507 | 4.507 | 2.9543 | 15.3 MB/s |
| SP-BPE-Raw `0.2.3` (default, no whitespace split) | 28.42s | 3,579 MB | 4.187 | 3.786 | 4.167 | 3.0510 | 14.7 MB/s |
| SP-BPE-Raw `0.2.3` (compression-tuned, no whitespace split) | 27.48s | 4,775 MB | 4.614 | **5.280** | **4.892** | 2.8583 | 15.2 MB/s |
| HF `tokenizers` BPE `0.23.3` | 28.00s | 2,931 MB | 4.025 | 3.614 | 3.893 | 3.0644 | 3.2 MB/s |
| HF `tokenizers` Unigram `0.23.3` | 44.72s | 2,842 MB | 3.986 | 3.031 | 3.319 | 3.2428 | 2.1 MB/s |

> **Dual metrics**: Compression (`B/Tok`, higher is better) is total UTF-8 bytes divided by total tokens across the ZH, EN, and Code heldout sets; `BPB` (`Bit/B`, lower is better) is the log-probability cross-entropy per byte (native generative probabilities for Unigram; first-order empirical entropy fitted on training-split frequencies for BPE; per-domain EN figures in the full table). `0.9.3` defaults to `direction='l2r'` (BOW/EOW calibration, adaptive count threshold, and cutoff-free unified pruning—bit-identical to `0.9.2`; with `'bi-am'`, Mixed `BPB` drops further to **2.7369**, see `benchmarks` §3.4 for all four modes); `run_benchmark.py` benchmarks both **default** and **compression-tuned** SP `0.2.3` side-by-side (relaxing script/number/whitespace-only split limits and using whitespace suffixes; see `benchmarks` §3.6 for the tuning process). Tuned greedy `SP-BPE-Raw` achieves higher uniform compression (`B/Tok`), while **BytePiece leads overall on cross-entropy (Mixed `BPB`), training speed, peak memory, and tokenization throughput**. The inference engine is unchanged since `0.8.2`: single-thread ZH/EN/Code throughput is **61.2 / 27.7 / 35.5 MB/s** (**80.4 MB/s** on long ZH docs); 32-thread zero-copy `encode_batch_flat` reaches **661 / 344 / 675 MB/s**; single-thread perfect sampling reaches **31.3 / 10.4 / 10.0 MB/s** (**4.3–6.3×** SP `0.2.3` full-lattice sampling). Scaling to 300 MB / 900 MB training data takes **12.72 / 39.99 s**, reaching **4.659 / 5.276** mixed compression and **2.7279 / 2.5615** Mixed BPB. For full multi-scale tables, randomized-tokenization benchmarks, and methodology, see [Benchmarks & Reproducible Evaluation](https://github.com/bojone/bytepiece/blob/main/docs/benchmarks_en.md).

## Download

To download the open-source BytePiece model, please go to [models](https://github.com/bojone/bytepiece/tree/main/models).

## Citation

```
@misc{bytepiece2023,
  title={BytePiece: A more pure and effective tokenizer},
  author={Jianlin Su},
  year={2023},
  howpublished={\url{https://github.com/bojone/bytepiece}},
}
```

## Communication
QQ Group: 67729435, for WeChat group please add robot spaces_ac_cn
