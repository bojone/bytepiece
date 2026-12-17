<div align="center">

<img src="https://raw.githubusercontent.com/bojone/bytepiece/main/docs/assets/banner.svg" alt="BytePiece — Pure Byte-Based Any-Order Minimum-Entropy Tokenizer" width="860"/>

<p align="center">
  <a href="https://pypi.org/project/bytepiece/"><img src="https://img.shields.io/badge/PyPI-v1.0.0-0D9488?style=flat-square&labelColor=334155" alt="PyPI v1.0.0"/></a>
  <a href="https://www.python.org/"><img src="https://img.shields.io/badge/Python-3.8%2B-D97706?style=flat-square&labelColor=334155" alt="Python 3.8+"/></a>
  <a href="https://github.com/bojone/bytepiece/blob/main/LICENSE"><img src="https://img.shields.io/badge/License-Apache_2.0-64748B?style=flat-square&labelColor=334155" alt="Apache-2.0"/></a>
</p>

<p align="center">
  <a href="https://github.com/bojone/bytepiece/blob/main/README.md">简体中文</a> · <strong>English</strong>
  &nbsp;&nbsp;|&nbsp;&nbsp;
  <a href="https://github.com/bojone/bytepiece/blob/main/docs/guide_en.md">User Guide</a> ·
  <a href="https://github.com/bojone/bytepiece/blob/main/docs/algorithm_en.md">Algorithm</a> ·
  <a href="https://github.com/bojone/bytepiece/blob/main/docs/implementation_en.md">Implementation</a> ·
  <a href="https://github.com/bojone/bytepiece/blob/main/docs/benchmarks_en.md">Benchmarks</a> ·
  <a href="https://github.com/bojone/bytepiece/blob/main/docs/CHANGELOG_en.md">Changelog</a> ·
  <a href="https://github.com/bojone/bytepiece/blob/main/tests/README_en.md">Test Suite</a>
</p>

</div>

BytePiece is a pure byte-based Unigram tokenizer: it operates directly on UTF-8 bytes without whitespace, punctuation, or newline pre-tokenization, learns high-compression, low-cross-entropy vocabularies via bottom-up **Grow-and-Prune** minimum-entropy training, and natively supports linear-time **perfect randomized tokenization (Perfect Sampling)**.

> **v1.0.0 Milestone — Any-Order Document-Level LOO Training & Fixed Minimum Compression**
> - **1st-order default (zero extra deps)**: Adds an exact document-level LOO closed form ($`\Phi_{\text{LOO}}`$) that automatically clears single-document overfit pieces, improving held-out compression and `BPB-1` across 96 MB / 300 MB / 900 MB.
> - **High-order language-model pruning (optional `any-gram>=0.1.3`)**: Setting `order=6` / `'inf'` cuts held-out mixed $`\text{BPB-}\infty`$ by **5.04% / 5.81%** on 300 MB / 900 MB (**`1.6082`** overall, **`1.1950` / -7.43%** on 900 MB Code), while `order=6` sets a new low on 900 MB $`\text{BPB-6}`$ (**`1.6423`**).
> - **Fixed minimum compression (`min_compression`)**: Detects each order's LOO inflection point to auto-size the optimal vocabulary—on 900 MB, `min_compression=4.0, order='inf'` converges to **`35,467` pieces** at `3.878 B/Tok` held-out compression and **`1.6257` BPB-$`\infty`$**, beating every third-party 64k library and 200k `tiktoken` on high-order BPB with ~half the vocabulary. Also ships **4.2×** zero-copy NumPy decoding and **2.7×** faster C++ char offsets (see [Changelog](https://github.com/bojone/bytepiece/blob/main/docs/CHANGELOG_en.md)).

## Key Features

- **High compression, low cross-entropy, zero pre-tokenization**: Starts directly from the 256 raw UTF-8 bytes with no regex, whitespace, or newline pre-tokenization; the **Grow-and-Prune** algorithm (multi-round global Viterbi growth by merge loss, followed by pruning by deletion loss) is inherently symmetric and hyperparameter-free, achieving both high compression and low cross-entropy (`BPB`) while naturally discovering cross-line structures (e.g., code indentation `\n    `).
- **Native any-order language-model pruning & fixed minimum compression (`order` / `min_compression`)**: All orders (zero-dependency 1st-order, or higher orders via optional [`any-gram>=0.1.3`](https://github.com/bojone/any-gram)) use document-level leave-one-out pruning to prevent overfitting, supporting vocabulary caps (`max_vocab_size`), minimum training compression (`min_compression`, auto-determining optimal vocabulary size), or both simultaneously—while outputting a standard BytePiece Unigram model with zero inference overhead.
- **Fast training & ultra-low memory**: Built-in C++17 engine using stateless sequential streaming scans and automatic RAM/disk dual-tier caching, with `numpy` as the sole runtime dependency; training is bit-identical across thread counts and storage modes.
- **Full-segment exact decoding & perfect sampling**: Decodes every plain-text segment between special tokens globally without window-boundary approximations, with single-thread and multithreaded zero-copy NumPy batching; perfect sampling strictly follows the full-length Boltzmann distribution and is token-for-token reproducible across thread counts under the same seed.
- **Production-ready LLM pipeline**: Compact `.bpk` binary models (millisecond `mmap` loading) and one-entry-per-line human-readable `.json` vocabularies (both storing raw counts with bit-identical bidirectional conversion), native `pickle`, orthogonal `atomic × special` token controls, pair/FIM/chat templates (including `{% generation %}` SFT assistant masks), offset mapping/truncation/padding, streaming UTF-8 decoding, and HuggingFace / Transformers / SentencePiece export.

## Algorithm Principles

- **Grow phase**: Realizes the local minimum-entropy merging criterion from [Minimum Entropy Principle (II): Vocabulary Construction](https://kexue.fm/archives/5476)—starting from the 256 raw bytes, each round runs global deterministic Viterbi over the corpus, scores adjacent token pairs by merge loss (naturally gating on both frequency and mutual information), and adds the top batch while ensuring multi-byte Unicode characters close cleanly when `ensure_unicode=True`. Compared to classic BPE's tens of thousands of sequential single-pair rewrites, this executes ~12–15 full-core read-only scans without any inverted position index, running roughly 10× faster at ~1/10th the memory on un-pretokenized byte streams.
- **Prune phase**: Once the vocabulary crosses the target milestone, document-level leave-one-out (LOO) deletion pruning cleans out transitional fragments and overfit pieces under the unified constraints $`|V| \leq K,\; B/\text{tok}(V) \geq C`$—default `order=1` minimizes $`\text{BPB-1}`$ with zero extra dependencies, while `order >= 2` or `'inf'` uses [`any-gram`](https://github.com/bojone/any-gram) to minimize higher-order conditional cross-entropy $`\text{BPB-}n`$ / $`\text{BPB-}\infty`$, followed by automatic dead-piece removal.
- **Tokenization & perfect sampling**: Deterministic decoding finds the global maximum-probability Unigram Viterbi path; stochastic tokenization performs linear-time exact posterior perfect sampling. See [Algorithm & Mathematical Principles](https://github.com/bojone/bytepiece/blob/main/docs/algorithm_en.md) for derivations and [Implementation Walkthrough](https://github.com/bojone/bytepiece/blob/main/docs/implementation_en.md) for C++/Python internals.

**Further reading (blog posts, Chinese)**:
- [BytePiece: A More Pure and Higher-Compression Tokenizer](https://kexue.fm/archives/9752)
- [Minimum Entropy Principle (II): Vocabulary Construction](https://kexue.fm/archives/5476)
- [Random Segmentation: From Viterbi Decoding to Viterbi Sampling](https://kexue.fm/archives/9768)
- [Random Segmentation Revisited: From Viterbi Sampling to Perfect Sampling](https://kexue.fm/archives/9811)

## Installation

BytePiece supports Python 3.8+ and only requires `numpy` at runtime; building from source needs only a C++17 compiler (gcc/clang/MSVC):
```bash
pip install -U bytepiece
pip install .              # or build and install from source
```
Optional dependencies: `any-gram>=0.1.3` for high-order training (`order >= 2` / `'inf'`), `jinja2` for Jinja chat templates (or pass a Python callable), `tokenizers` for HuggingFace JSON export, `transformers` for the `PreTrainedTokenizerFast` adapter, and `sentencepiece` + `protobuf` for SentencePiece export.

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

Pass a `list` or a re-iterable corpus class (one-shot generators are not supported; corpora up to 4 GB are cached in compact memory slabs, and larger corpora spill automatically to a sequential temporary stream with bounded memory):
```python
import json
from bytepiece import Trainer

class corpus:
    def __iter__(self):
        with open('data_sample.json') as f:
            for l in f:
                yield json.loads(l)['text']

tokenizer = Trainer(max_vocab_size=100000).train(corpus(), workers=64)
# High-order language-model pruning (requires `pip install -U "any-gram>=0.1.3"`), directly minimizing BPB-n / BPB-inf:
# tokenizer = Trainer(max_vocab_size=100000, order='inf').train(corpus(), workers=64)
# Fixed minimum compression (auto-determines optimal vocabulary size; combinable with max_vocab_size):
# tokenizer = Trainer(min_compression=4.0, order='inf').train(corpus(), workers=64)
tokenizer.save('bytepiece.bpk')          # compact binary (recommended); use 'bytepiece.json' for inspectable JSON
```

- `max_vocab_size`: target vocabulary upper bound $`K`$ ($`|V| \le K`$; pass a list like `[100000, 50000]` to get a `list[Tokenizer]` in one run); `min_compression`: target minimum training compression ratio $`C`$ in UTF-8 bytes/token (automatically determines optimal vocabulary size when passed alone, or combines with `max_vocab_size`); `max_piece_length`: maximum piece byte length (default `36`, or `None` / `math.inf` for unlimited).
- `workers`: shared-memory C++ threads; results are fully deterministic regardless of thread count.
- High-order training: `order=1` (default, zero extra dependencies) minimizes 1st-order `BPB-1`; with `any-gram>=0.1.3` installed, pass `order=6` or `'inf'` to minimize higher-order $`\text{BPB-}n`$ / $`\text{BPB-}\infty`$ aligned with downstream LLMs.
- Optional constraints: `isolate_digits=True` splits digits into single characters; `ensure_unicode=True` (default) keeps multi-byte tokens valid standalone Unicode.
- Reserved control tokens: pass `special_tokens=['<|im_start|>', '<|im_end|>']` to count them within `max_vocab_size` at fixed consecutive IDs `3, 4, ...`, pre-registered on the returned tokenizer.
- External frequency dicts: `Tokenizer({'你好': 100, '世界': 80}, drop_dead=True)` drops dead pieces and adds full 256-byte fallback directly, without retraining.

| Use Case | Recommended Call | Behavior |
| :--- | :--- | :--- |
| Fastest training, highest compression, zero extra deps | `Trainer(max_vocab_size=K)` | Default `order=1`; document-level LOO clears 1-doc overfit pieces |
| Best downstream LLM alignment (lowest high-order BPB) | `Trainer(max_vocab_size=K, order='inf')` | Clears harmful glued pieces, converging within $`\lvert V \rvert \le K`$ |
| Fixed training compression (LLM token compute budget) | `Trainer(min_compression=4.0, order='inf')` | Auto-sizes vocab via LOO inflection; add `max_vocab_size` for dual caps |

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

### 1. Same-Corpus Comparison (96 MB Open ZH/EN/Code Mix, 50k Vocab, 32 Threads)

![BytePiece 1.0.0 Training Efficiency and Encoding Throughput](https://raw.githubusercontent.com/bojone/bytepiece/main/docs/assets/performance_overview.svg)

Measured on open datasets (Xeon 8575C, 32 MB each of Chinese Wikipedia, English Wikipedia & GitHub Python; all `BPB` metrics are in `Bit/B`; reproduce with `python docs/run_benchmark.py`):

| Library / Algorithm | Train Time↓ | Peak Memory↓ | ZH B/Tok↑ | Code B/Tok↑ | Mixed B/Tok↑ | Mixed BPB-1↓ | ZH 1-thread↑ |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **BytePiece `1.0.0` (`order=1`)** | **3.96 s** | **640 MB** | 4.582 | 5.265 | 4.887 | **2.7197** | **56.2 MB/s** |
| SP-Unigram `0.2.3` (default) | 70.32 s | 1,885 MB | 4.184 | 2.357 | 3.269 | 3.0984 | 26.5 MB/s |
| SP-Unigram `0.2.3` (compression-tuned) | 91.79 s | 2,417 MB | 4.505 | 4.473 | 4.435 | 2.8675 | 26.9 MB/s |
| SP-BPE `0.2.3` (default) | 13.27 s | 1,686 MB | 4.266 | 2.473 | 3.431 | 3.1758 | 15.0 MB/s |
| SP-BPE `0.2.3` (compression-tuned) | 13.05 s | 2,333 MB | **4.639** | 4.507 | 4.507 | 2.9543 | 15.3 MB/s |
| SP-BPE-Raw `0.2.3` (default, no whitespace split) | 28.42 s | 3,579 MB | 4.187 | 3.786 | 4.167 | 3.0510 | 14.7 MB/s |
| SP-BPE-Raw `0.2.3` (compression-tuned, no whitespace split) | 27.48 s | 4,775 MB | 4.614 | **5.280** | **4.892** | 2.8583 | 15.2 MB/s |
| HF `tokenizers` BPE `0.23.3` | 28.00 s | 2,931 MB | 4.025 | 3.614 | 3.893 | 3.0644 | 3.2 MB/s |
| HF `tokenizers` Unigram `0.23.3` | 44.72 s | 2,842 MB | 3.986 | 3.031 | 3.319 | 3.2428 | 2.1 MB/s |

> [!TIP]
> **1st-order scaling & inference**: At 300 MB (50k) / 900 MB (100k), BytePiece `1.0.0 (order=1)` finishes in **8.54 / 28.91 s** using **1.02 / 2.19 GB** peak memory, reaching **4.932 / 5.561** mixed compression (surpassing tuned `SP-BPE-Raw`'s `4.904 / 5.544`) and **2.7049 / 2.5386** Mixed `BPB-1`; single-run 4-tier export (`200k / 150k / 100k / 50k`) on 10 GB takes just **240.5 s / 5.25 GB** (100% bit-identical to standalone training, reaching `6.189 B/Tok` and `2.4264 BPB-1` at 200k). Zero-copy 32-thread `encode_batch_flat` hits **606 / 326 / 649 MB/s** across ZH/EN/Code; single-thread perfect sampling runs **4.6–6.3×** faster than SP `0.2.3` full-lattice sampling with strict cross-thread reproducibility.

### 2. High-Order Language-Model Pruning (`order=1` vs. `order=6` vs. `order='inf'`)

Conventional tokenizers optimize only compression ratio (`B/Tok`) or 1st-order `BPB-1` (assuming token independence), often over-gluing low-frequency phrases and hurting downstream LLM context sharing. To probe downstream autoregressive modeling, we tokenize the training corpus, fit an any-order statistical language model via [`any-gram`](https://github.com/bojone/any-gram), and measure held-out conditional cross-entropy per raw UTF-8 byte as **$`\text{BPB-}n`$** (**$`\text{BPB-}\infty`$** when $`n = \infty`$ uses all in-document context; see [Algorithm & Mathematical Principles](https://github.com/bojone/bytepiece/blob/main/docs/algorithm_en.md) Section 3.4). BytePiece provides `Trainer(order=n | 'inf')`, reusing the fast 1st-order Grow phase and pruning via `any-gram` document-level LOO deletion perturbation to minimize higher-order conditional cross-entropy directly (unsampled held-out evaluation):

| Scale (Constraint, Threads) | `order` | Actual Vocab | Train Time↓ | Peak Memory↓ | BPB-6↓ | BPB-$`\infty`$↓ |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| **300 MB** ($`\le 32\text{k}`$, 32T) | `1` (default) | 31,998 | **7.47 s** | **0.86 GB** | 1.8978 | 1.8882 |
| | `6` | 25,561 | 24.66 s | 3.19 GB | 1.8269 | 1.8108 |
| | **`'inf'`** | 20,425 | 24.91 s | 3.48 GB | **1.8212** | **1.7930 (-5.04%)** |
| **900 MB** ($`\le 64\text{k}`$, 32T) | `1` (default) | 63,999 | **23.04 s** | **1.96 GB** | 1.7203 | 1.7074 |
| | `6` | 38,776 | 76.39 s | 8.52 GB | **1.6423** | 1.6217 |
| | **`'inf'`** | 29,188 | 79.66 s | 9.47 GB | 1.6505 | **1.6082 (-5.81%)** |
| **900 MB** (`min_compression=4.0`, 32T) | **`'inf'`** | 35,467 | 100.77 s | 8.40 GB | **1.6472** | **1.6257** |

![Compression vs. High-Order BPB-∞ Pareto Frontier (900 MB Cross-Library)](https://raw.githubusercontent.com/bojone/bytepiece/main/docs/assets/pareto_bpb_compression.svg)

> [!TIP]
> Unified 2-round high-order pruning clears all harmful over-glued pieces automatically, cutting mixed $`\text{BPB-}\infty`$ by **5.04% / 5.81%** over `order=1` on 300 MB / 900 MB across ZH, EN, and Code simultaneously; adding `min_compression=4.0` auto-converges to `35.5k` pieces, maintaining high compression (`3.878 B/Tok`) while remaining near the top high-order BPB. The output remains a standard BytePiece Unigram model with identical encode speed, `.bpk` format, and perfect sampling. For full multi-scale tables (including 10 GB, cross-library comparisons, single-domain sweeps, speed attribution, and historical evolution), see [Benchmarks & Reproducible Evaluation](https://github.com/bojone/bytepiece/blob/main/docs/benchmarks_en.md).

## Download

To download the open-source BytePiece model, please go to [models](https://github.com/bojone/bytepiece/tree/main/models).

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
