[[中文](https://github.com/bojone/bytepiece/blob/main/README.md)|English]

# BytePiece
BytePiece is a pure Byte-based Unigram tokenizer: it operates directly on UTF-8 bytes without whitespace, punctuation, or newline pre-tokenization, learns high-compression, low-cross-entropy vocabularies via **deterministic bottom-up minimum-entropy merging with Grow-and-Prune**, and natively supports linear-time **perfect randomized tokenization (Perfect Sampling)**.

**What's new (`1.0.0` in development, vs. previous `0.9.4`)**: **Introduces native any-order high-order language-model pruning (`Trainer(order=n | 'inf')`, optional `any-gram>=0.1.2`)**—default `order=1` remains bit-identical to `0.9.4` with zero extra dependencies; for `order >= 2` or `'inf'`, BytePiece reuses the fast $`1.5\times`$ 1st-order minimum-entropy growth phase and invokes `any-gram`'s document-level LOO deletion-perturbation engine (`anygram_prune`) via zero-overhead C function pointers to directly minimize higher-order conditional cross-entropy $`\text{BPB-}n`$ / $`\text{BPB-}\infty`$, followed by `drop_dead` fixed-point cleanup. With `any-gram 0.1.2`, total high-order training stays **under 2×** `order=1` on 300 MB (32k) / 900 MB (64k) (**`11.13s / 38.43s`**, peak RSS **`2.55 / 7.13 GB`**), cutting held-out mixed $`\text{BPB-}\infty`$ by **4.27% / 4.46%** (**-5.71%** on 900 MB Code), and runs on 10 GB (50k, 64 threads) in **`372.2s / 65.62 GB`**. Also ships comprehensive edge-case hardening, `PyObject_Vectorcall` non-ASCII encode speedup (+4.6% ZH 1T), and removal of the redundant `batch_size` argument from `Trainer.train()` (see the [Changelog](https://github.com/bojone/bytepiece/blob/main/docs/CHANGELOG_en.md)).

## Documentation

- [User Guide](https://github.com/bojone/bytepiece/blob/main/docs/guide_en.md) ([中文](https://github.com/bojone/bytepiece/blob/main/docs/guide.md)): training options (incl. high-order `order`), tokenization & batching, special tokens, LLM pipelines, model saving & ecosystem export, and API reference.
- [Algorithm & Mathematical Principles](https://github.com/bojone/bytepiece/blob/main/docs/algorithm_en.md) ([中文](https://github.com/bojone/bytepiece/blob/main/docs/algorithm.md)): minimum-entropy pair merging derivation, 1st-order & high-order Grow-and-Prune, fundamental differences from BPE, full-segment Viterbi decoding, and perfect sampling proof.
- [Implementation Walkthrough](https://github.com/bojone/bytepiece/blob/main/docs/implementation_en.md) ([中文](https://github.com/bojone/bytepiece/blob/main/docs/implementation.md)): data structures and optimizations in `trainer.py`, `tokenizer.py`, and `_core.cpp`.
- [Benchmarks & Reproducible Evaluation](https://github.com/bojone/bytepiece/blob/main/docs/benchmarks_en.md) ([中文](https://github.com/bojone/bytepiece/blob/main/docs/benchmarks.md)): open-corpus comparisons of the latest release against mainstream libraries on training, deterministic/randomized tokenization, and compression, plus the one-command script ([`docs/run_benchmark.py`](https://github.com/bojone/bytepiece/blob/main/docs/run_benchmark.py)).
- [Changelog](https://github.com/bojone/bytepiece/blob/main/docs/CHANGELOG_en.md) ([中文](https://github.com/bojone/bytepiece/blob/main/docs/CHANGELOG.md)): release notes since `0.8.0`.
- [Test Suite](https://github.com/bojone/bytepiece/blob/main/tests/README_en.md) ([中文](https://github.com/bojone/bytepiece/blob/main/tests/README.md)): full parameter matrix, API roundtrips, fuzzing, regression anchors, and Sanitizer instructions.
- Blog posts: [BytePiece](https://kexue.fm/archives/9752), [Minimum Entropy Principle (II): Vocabulary Construction](https://kexue.fm/archives/5476), [Viterbi Sampling](https://kexue.fm/archives/9768), [Perfect Sampling](https://kexue.fm/archives/9811).

## Key Features

- **High compression, low cross-entropy, zero pre-tokenization**: Starts directly from the 256 raw UTF-8 bytes with no regex, whitespace, or newline pre-tokenization; multi-round global Viterbi decoding with exact 1-gram merge entropy reduction $`\Delta\mathrm{NLL}`$ and Grow-and-Prune deletion-NLL pruning is inherently symmetric and hyperparameter-free, matching or surpassing greedy BPE compression while achieving the lowest cross-entropy (`BPB`) and naturally discovering cross-line structures (e.g., code indentation `\n    `).
- **Native any-order high-order language-model pruning (`order=n | 'inf'`)**: With optional [`any-gram>=0.1.2`](https://github.com/bojone/any-gram), reuses the fast 1st-order growth phase and prunes via document-level leave-one-out (LOO) deletion perturbation to directly minimize higher-order conditional cross-entropy $`\text{BPB-}n`$ / $`\text{BPB-}\infty`$, aligning vocabularies with downstream autoregressive LLMs while outputting a standard BytePiece Unigram model with zero inference overhead.
- **Fast training & ultra-low memory**: Built-in C++17 engine (full-document exact single-pass Viterbi + 8-byte sharded `PackedPairMap` + 16 MiB RAM slabs / anonymous `pread` spill for huge corpora) with `numpy` as the sole runtime dependency; training is bit-identical across thread counts and storage modes.
- **Full-segment exact decoding & perfect sampling**: Ring-buffer scores + O(1) node-index backtracking (falling back to 1-byte length backpointers on very long texts), with single-thread and 32-thread zero-copy NumPy batching; perfect sampling strictly follows the full-length Boltzmann distribution and is token-for-token reproducible across thread counts under the same seed.
- **Production-ready LLM pipeline**: Compact `.bpk` binary models (millisecond `mmap` loading) and one-entry-per-line human-readable `.json` vocabularies (both storing raw counts with bit-identical bidirectional conversion), native `pickle`, orthogonal `atomic × special` token controls, pair/FIM/chat templates (including `{% generation %}` SFT assistant masks), offset mapping/truncation/padding, streaming UTF-8 decoding, and HuggingFace / Transformers / SentencePiece export.

## Algorithm Principles

BytePiece (since `0.9.4`) returns to and fully engineers the local minimum-entropy merging principle from [Minimum Entropy Principle (II): Vocabulary Construction](https://kexue.fm/archives/5476): starting from the 256 single bytes, each round segments the corpus with global deterministic Viterbi under the current vocabulary, computes the exact 1-gram negative log-likelihood reduction $`\Delta\mathrm{NLL}(u, v)`$ for every adjacent token pair, and adds the top batch along an unclamped $`1.5\times`$ geometric schedule (with 6-state UTF-8 valid-prefix gating when `ensure_unicode=True`). Unlike classic BPE's ~50,000 strictly sequential single-pair rewrites over in-memory inverted lists, this design executes ~12–15 full-core sequential read-only scans without any inverted position index—running roughly an order of magnitude faster at ~1/10th the memory on un-pretokenized byte streams.

At the first growth milestone with $`|V| \ge 1.5K`$, BytePiece runs Grow-and-Prune to export the target vocabulary: default `order=1` uses exact 1st-order deletion NLL (`unigram_prune`) to minimize unigram $`\text{BPB-1}`$, while `order >= 2` or `'inf'` seamlessly switches to [`any-gram`](https://github.com/bojone/any-gram)'s document-level LOO deletion perturbation (`anygram_prune`) to minimize higher-order conditional cross-entropy $`\text{BPB-}n`$ / $`\text{BPB-}\infty`$, followed by `drop_dead` fixed-point cleanup. Randomized tokenization builds on [Viterbi Sampling](https://kexue.fm/archives/9768) and [Perfect Sampling](https://kexue.fm/archives/9811). See [Algorithm & Mathematical Principles](https://github.com/bojone/bytepiece/blob/main/docs/algorithm_en.md) for full derivations.

## Installation

BytePiece supports Python 3.8+ and only requires `numpy` at runtime; building from source needs only a C++17 compiler (gcc/clang/MSVC):
```bash
pip install -U bytepiece
pip install .              # or build and install from source
```
Optional dependencies: `any-gram>=0.1.2` for high-order training (`order >= 2` / `'inf'`), `jinja2` for Jinja chat templates (or pass a Python callable), `tokenizers` for HuggingFace JSON export, and `transformers` for the `PreTrainedTokenizerFast` adapter.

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

Pass a `list` or a re-iterable corpus class (one-shot generators are not supported; corpora up to 4 GB are cached in compact 16 MiB slabs, and larger corpora spill automatically to an anonymous `pread` stream with bounded memory):
```python
import json
from bytepiece import Trainer

class corpus:
    def __iter__(self):
        with open('data_sample.json') as f:
            for l in f:
                yield json.loads(l)['text']

tokenizer = Trainer(max_vocab_size=100000).train(corpus(), workers=64)
# High-order language-model pruning (requires `pip install -U "any-gram>=0.1.2"`), directly minimizing BPB-n / BPB-inf:
# tokenizer = Trainer(max_vocab_size=100000, order='inf').train(corpus(), workers=64)
tokenizer.save('bytepiece.bpk')          # compact binary (recommended); use 'bytepiece.json' for inspectable JSON
```

- `max_vocab_size`: target vocabulary cap (may be slightly smaller after pruning; pass a list like `[100000, 50000]` to get a `list[Tokenizer]` in one run); `max_piece_length`: maximum piece byte length (default `36`, or `None` / `math.inf` for unlimited).
- `workers`: shared-memory C++ threads; results are fully deterministic regardless of thread count.
- High-order training: `order=1` (default, zero extra dependencies) optimizes 1-gram `BPB-1`; with `any-gram>=0.1.2` installed, pass `order=6` or `'inf'` to prune by document-level LOO perturbation for lower $`\text{BPB-}n`$ / $`\text{BPB-}\infty`$.
- Optional constraints: `isolate_digits=True` splits digits into single characters; `ensure_unicode=True` (default) keeps multi-byte tokens valid standalone Unicode.
- Reserved control tokens: pass `special_tokens=['<|im_start|>', '<|im_end|>']` to count them within `max_vocab_size` at fixed consecutive IDs `3, 4, ...`, pre-registered on the returned tokenizer.
- External frequency dicts: `Tokenizer({'你好': 100, '世界': 80}, drop_dead=True)` drops dead pieces and adds full 256-byte fallback directly, without retraining.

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

Measured on open datasets (Xeon 8575C, 32 MB each of Chinese Wikipedia, English Wikipedia & GitHub Python; reproduce with `python docs/run_benchmark.py`):

|  | Training Time↓ | Peak Memory↓ | ZH B/Tok↑ | Code B/Tok↑ | Mixed B/Tok↑ | Mixed Bit/B↓ | ZH 1-thread↑ |
| :----: | :----: | :----: | :----: | :----: | :----: | :----: | :----: |
| **BytePiece 1.0.0 (`order=1`)** | **3.12s** | **624 MB** | 4.555 | 5.264 | 4.864 | **2.7277** | **61.2 MB/s** |
| SP-Unigram `0.2.3` (default) | 70.32s | 1,885 MB | 4.184 | 2.357 | 3.269 | 3.0984 | 26.5 MB/s |
| SP-Unigram `0.2.3` (compression-tuned) | 91.79s | 2,417 MB | 4.505 | 4.473 | 4.435 | 2.8675 | 26.9 MB/s |
| SP-BPE `0.2.3` (default) | 13.27s | 1,686 MB | 4.266 | 2.473 | 3.431 | 3.1758 | 15.0 MB/s |
| SP-BPE `0.2.3` (compression-tuned) | 13.05s | 2,333 MB | **4.639** | 4.507 | 4.507 | 2.9543 | 15.3 MB/s |
| SP-BPE-Raw `0.2.3` (default, no whitespace split) | 28.42s | 3,579 MB | 4.187 | 3.786 | 4.167 | 3.0510 | 14.7 MB/s |
| SP-BPE-Raw `0.2.3` (compression-tuned, no whitespace split) | 27.48s | 4,775 MB | 4.614 | **5.280** | **4.892** | 2.8583 | 15.2 MB/s |
| HF `tokenizers` BPE `0.23.3` | 28.00s | 2,931 MB | 4.025 | 3.614 | 3.893 | 3.0644 | 3.2 MB/s |
| HF `tokenizers` Unigram `0.23.3` | 44.72s | 2,842 MB | 3.986 | 3.031 | 3.319 | 3.2428 | 2.1 MB/s |

> **1st-order scaling & inference**: At 300 MB (50k) / 900 MB (100k), BytePiece `order=1` finishes in **6.86 / 24.27s** (**18.65s** at 64 threads on 900 MB) using **1.07 / 2.46 GB** peak RSS, reaching **4.925 / 5.550** mixed compression (surpassing tuned `SP-BPE-Raw`'s `4.904 / 5.544`) and **2.7074 / 2.5407** Mixed `BPB-1`; single-run 4-tier export (`200k / 150k / 100k / 50k`) on 10 GB takes just **213.9s / 6.19 GB** (100% bit-identical to standalone training, reaching `6.191 / 2.4268` at 200k). Zero-copy 32-thread `encode_batch_flat` hits **661 / 344 / 675 MB/s** across ZH/EN/Code; single-thread perfect sampling runs **4.3–6.3×** faster than SP `0.2.3` full-lattice sampling with strict cross-thread reproducibility.

### 2. High-Order Language-Model Pruning (`order=1` vs. `order=6` vs. `order='inf'`)

Conventional tokenizers optimize only uniform compression or unigram `BPB-1` (assuming token independence), often over-gluing low-frequency phrases and hurting downstream LLM context sharing. To probe downstream autoregressive modeling, we tokenize the training corpus, fit an any-order statistical language model via [`any-gram`](https://github.com/bojone/any-gram) (`0.1.2`), and measure held-out conditional cross-entropy per raw UTF-8 byte as **$`\text{BPB-}n`$** (**$`\text{BPB-}\infty`$** when $`n=\infty`$ uses all in-document context; see [Algorithm & Mathematical Principles](https://github.com/bojone/bytepiece/blob/main/docs/algorithm_en.md) Section 3.4). BytePiece `1.0.0` adds `Trainer(order=n | 'inf')`, reusing the fast 1st-order growth phase and pruning via `any-gram` document-level LOO deletion perturbation to minimize higher-order conditional cross-entropy directly (unsampled held-out evaluation):

| Scale (Target Vocab, Threads) | `order` | Train Time↓ | Peak RSS↓ | Mixed BPB-6↓ | Mixed BPB-$`\infty`$↓ | Code BPB-$`\infty`$↓ |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| **300 MB** (32k, 32T) | `1` (default) | **5.98 s** | **0.91 GB** | 1.8975 | 1.8880 | 1.5619 |
| | `6` | 11.48 s (1.92×) | 2.55 GB | 1.8311 | 1.8168 | 1.4955 |
| | **`'inf'`** | 11.13 s (**1.86×**) | 2.55 GB | **1.8263** | **1.8073 (-4.27%)** | **1.4810 (-5.18%)** |
| **900 MB** (64k, 32T) | `1` (default) | **19.45 s** | **2.07 GB** | 1.7203 | 1.7073 | 1.2910 |
| | `6` | 38.57 s (1.98×) | 7.09 GB | **1.6544** | 1.6373 | 1.2310 |
| | **`'inf'`** | 38.43 s (**1.98×**) | 7.13 GB | 1.6557 | **1.6311 (-4.46%)** | **1.2173 (-5.71%)** |
| **10 GB** (50k, 64T) | `1` (default) | **148.7 s** | **4.28 GB** | 1.1729 | 1.1459 | 0.5586 |
| | **`'inf'`** | 372.2 s (**2.50×**) | 65.62 GB | **1.1607** | **1.1213 (-2.15%)** | **0.5417 (-3.03%)** |

> High-order training stays **under 2×** 1st-order time on 300 MB / 900 MB while lowering higher-order BPB across ZH, EN, and Code simultaneously; the output remains a standard BytePiece Unigram model with identical encode speed, `.bpk` format, and perfect sampling. For full multi-scale tables, single-domain sweeps, speed attribution, and historical evolution, see [Benchmarks & Reproducible Evaluation](https://github.com/bojone/bytepiece/blob/main/docs/benchmarks_en.md).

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
