[[中文](https://github.com/bojone/bytepiece/blob/main/README.md)|English]

# BytePiece
BytePiece is a pure Byte-based Unigram tokenizer: it operates directly on UTF-8 bytes without whitespace, punctuation, or newline pre-tokenization, learns high-compression, low-cross-entropy vocabularies via **deterministic bottom-up minimum-entropy merging with Grow-and-Prune**, and natively supports linear-time **perfect randomized tokenization (Perfect Sampling)**.

**What's new (`0.9.4`, vs. previous `0.9.3`)**: **Retires the legacy BNLM engine** in favor of a **deterministic bottom-up minimum-entropy merging engine (Minimum-Entropy Viterbi-BPE + Grow-and-Prune)**—starting from the 256 raw bytes, it grows along a $`1.5\times`$ geometric schedule over a dozen full-core single-pass exact Viterbi rounds with 6-state UTF-8 valid-prefix gating, trimming and exporting each target vocabulary at the first milestone with $`|V| \ge 1.5K`$ (**bit-identical to standalone single-tier training**). Across every scale (96 MB / 300 MB / 900 MB / 10 GB), **`0.9.4` beats `0.9.3` on all four axes—training speed, peak memory, compression, and mixed `BPB`** (96 MB / 50k trains in **`3.12s / 624 MB`**, 900 MB / 100k in **`24.27s`** (**`18.65s`** at 64 threads); compression surpasses tuned `SP-BPE-Raw` on both 300 MB and 900 MB; single-run 4-tier export on 10 GB takes just **`213.9s / 6.19 GB`**, 81.6% less memory than `0.9.2`). `Trainer` drops the four BNLM-specific parameters (`order`, `min_count`, `direction`, `boundary_calibration`), eliminating directional bias and threshold tuning altogether (see the [Changelog](https://github.com/bojone/bytepiece/blob/main/docs/CHANGELOG_en.md)).

## Documentation

- [User Guide](https://github.com/bojone/bytepiece/blob/main/docs/guide_en.md) ([中文](https://github.com/bojone/bytepiece/blob/main/docs/guide.md)): training options, tokenization & batching, special tokens, LLM pipelines, model saving & ecosystem export, and API reference.
- [Algorithm & Mathematical Principles](https://github.com/bojone/bytepiece/blob/main/docs/algorithm_en.md) ([中文](https://github.com/bojone/bytepiece/blob/main/docs/algorithm.md)): minimum-entropy pair merging derivation, Grow-and-Prune, fundamental differences from BPE, full-segment Viterbi decoding, and perfect sampling proof.
- [Implementation Walkthrough](https://github.com/bojone/bytepiece/blob/main/docs/implementation_en.md) ([中文](https://github.com/bojone/bytepiece/blob/main/docs/implementation.md)): data structures and optimizations in `trainer.py`, `tokenizer.py`, and `_core.cpp`.
- [Benchmarks & Reproducible Evaluation](https://github.com/bojone/bytepiece/blob/main/docs/benchmarks_en.md) ([中文](https://github.com/bojone/bytepiece/blob/main/docs/benchmarks.md)): open-corpus comparisons of the latest release against mainstream libraries on training, deterministic/randomized tokenization, and compression, plus the one-command script ([`docs/run_benchmark.py`](https://github.com/bojone/bytepiece/blob/main/docs/run_benchmark.py)).
- [Changelog](https://github.com/bojone/bytepiece/blob/main/docs/CHANGELOG_en.md) ([中文](https://github.com/bojone/bytepiece/blob/main/docs/CHANGELOG.md)): release notes since `0.8.0`.
- [Test Suite](https://github.com/bojone/bytepiece/blob/main/tests/README_en.md) ([中文](https://github.com/bojone/bytepiece/blob/main/tests/README.md)): full parameter matrix, API roundtrips, fuzzing, regression anchors, and Sanitizer instructions.
- Blog posts: [BytePiece](https://kexue.fm/archives/9752), [Minimum Entropy Principle (II): Vocabulary Construction](https://kexue.fm/archives/5476), [Viterbi Sampling](https://kexue.fm/archives/9768), [Perfect Sampling](https://kexue.fm/archives/9811).

## Key Features

- **High compression, low cross-entropy, zero pre-tokenization**: Starts directly from the 256 raw UTF-8 bytes with no regex, whitespace, or newline pre-tokenization; multi-round global Viterbi decoding with exact 1-gram merge entropy reduction $`\Delta\mathrm{NLL}`$ and Grow-and-Prune deletion-NLL pruning is inherently symmetric and hyperparameter-free, matching or surpassing greedy BPE compression while achieving the lowest cross-entropy (`BPB`) and naturally discovering cross-line structures (e.g., code indentation `\n    `); optionally pass `order=n` / `'inf'` (with `any-gram>=0.1.2`) to prune directly for higher-order $`\text{BPB-}n`$ / $`\text{BPB-}\infty`$.
- **Fast training & ultra-low memory**: Built-in C++17 engine (full-document exact single-pass Viterbi + 8-byte sharded `PackedPairMap` + 16 MiB RAM slabs / anonymous `pread` spill for huge corpora) with `numpy` as the sole runtime dependency; training is bit-identical across thread counts and storage modes.
- **Full-segment exact decoding & perfect sampling**: Ring-buffer scores + O(1) node-index backtracking (falling back to 1-byte length backpointers on very long texts), with single-thread and 32-thread zero-copy NumPy batching; perfect sampling strictly follows the full-length Boltzmann distribution and is token-for-token reproducible across thread counts under the same seed.
- **Production-ready LLM pipeline**: Compact `.bpk` binary models (millisecond `mmap` loading) and one-entry-per-line human-readable `.json` vocabularies (both storing raw counts with bit-identical bidirectional conversion), native `pickle`, orthogonal `atomic × special` token controls, pair/FIM/chat templates (including `{% generation %}` SFT assistant masks), offset mapping/truncation/padding, streaming UTF-8 decoding, and HuggingFace / Transformers / SentencePiece export.

## Algorithm Principles

BytePiece `0.9.4` returns to and fully engineers the local minimum-entropy merging principle from [Minimum Entropy Principle (II): Vocabulary Construction](https://kexue.fm/archives/5476): starting from the 256 single bytes, each round segments the corpus with global deterministic Viterbi under the current vocabulary, computes the exact 1-gram negative log-likelihood reduction $`\Delta\mathrm{NLL}(u, v)`$ for every adjacent token pair, adds the top batch along an unclamped $`1.5\times`$ geometric schedule (with 6-state UTF-8 valid-prefix gating when `ensure_unicode=True`), and trims transitional fragments back to $`K`$ via exact deletion-NLL pruning (Grow-and-Prune) at the first milestone with $`|V| \ge 1.5K`$. Unlike classic BPE's ~50,000 strictly sequential single-pair rewrites over in-memory inverted lists, this design executes ~12–15 full-core sequential read-only scans without any inverted position index—running roughly an order of magnitude faster at ~1/10th the memory on un-pretokenized byte streams. Randomized tokenization builds on [Viterbi Sampling](https://kexue.fm/archives/9768) and [Perfect Sampling](https://kexue.fm/archives/9811). See [Algorithm & Mathematical Principles](https://github.com/bojone/bytepiece/blob/main/docs/algorithm_en.md) for full derivations.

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
tokenizer.save('bytepiece.bpk')          # compact binary (recommended); use 'bytepiece.json' for inspectable JSON
```

- `max_vocab_size`: target vocabulary cap (may be slightly smaller after pruning; pass a list like `[100000, 50000]` to get a `list[Tokenizer]` in one run); `max_piece_length`: maximum piece byte length (default `36`, or `None` / `math.inf` for unlimited).
- `workers`: shared-memory C++ threads; results are fully deterministic regardless of thread count.
- High-order training: `order=1` (default, zero extra dependencies) optimizes 1-gram `BPB-1`; with `any-gram>=0.1.2` installed, pass `order=6` or `'inf'` to prune by document-level LOO perturbation for lower $`\text{BPB-}n`$ / $`\text{BPB-}\infty`$.
- Optional constraints: `isolate_digits=True` splits digits into single characters; `ensure_unicode=True` (default) keeps multi-byte tokens valid standalone Unicode.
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
| **BytePiece 0.9.4 (latest)** | **3.12s** | **624 MB** | 4.555 | 5.264 | 4.864 | **2.7277** | **61.2 MB/s** |
| BytePiece `0.9.3` (legacy BNLM, L2R) | 4.89s | 860 MB | 4.496 | 5.011 | 4.661 | 2.7530 | 61.2 MB/s |
| SP-Unigram `0.2.3` (default) | 70.32s | 1,885 MB | 4.184 | 2.357 | 3.269 | 3.0984 | 26.5 MB/s |
| SP-Unigram `0.2.3` (compression-tuned) | 91.79s | 2,417 MB | 4.505 | 4.473 | 4.435 | 2.8675 | 26.9 MB/s |
| SP-BPE `0.2.3` (default) | 13.27s | 1,686 MB | 4.266 | 2.473 | 3.431 | 3.1758 | 15.0 MB/s |
| SP-BPE `0.2.3` (compression-tuned) | 13.05s | 2,333 MB | **4.639** | 4.507 | 4.507 | 2.9543 | 15.3 MB/s |
| SP-BPE-Raw `0.2.3` (default, no whitespace split) | 28.42s | 3,579 MB | 4.187 | 3.786 | 4.167 | 3.0510 | 14.7 MB/s |
| SP-BPE-Raw `0.2.3` (compression-tuned, no whitespace split) | 27.48s | 4,775 MB | 4.614 | **5.280** | **4.892** | 2.8583 | 15.2 MB/s |
| HF `tokenizers` BPE `0.23.3` | 28.00s | 2,931 MB | 4.025 | 3.614 | 3.893 | 3.0644 | 3.2 MB/s |
| HF `tokenizers` Unigram `0.23.3` | 44.72s | 2,842 MB | 3.986 | 3.031 | 3.319 | 3.2428 | 2.1 MB/s |

> **Dual metrics**: Compression (`B/Tok`, higher is better) is total UTF-8 bytes divided by total tokens across the ZH, EN, and Code heldout sets; `BPB` (`Bit/B`, lower is better) is the log-probability cross-entropy per byte (native generative probabilities for Unigram; first-order empirical entropy fitted on training-split frequencies for BPE; per-domain EN figures in the full table). On 96 MB, `0.9.4` nearly matches greedy `SP-BPE-Raw` compression (`4.864` vs. `4.892`) while achieving the lowest cross-entropy (**`2.7277`**), **8.8× faster training (`3.12s`)**, and **1/7.7th the peak memory (`624 MB`)**. Scaling to 300 MB (50k) / 900 MB (100k), `0.9.4` finishes in **6.86 / 24.27s** (**18.65s** at 64 threads on 900 MB) using **1.07 / 2.46 GB** peak RSS, reaching **4.925 / 5.550** mixed compression (surpassing tuned `SP-BPE-Raw`'s `4.904 / 5.544`) and **2.7074 / 2.5407** Mixed BPB; single-run 4-tier export (`200k / 150k / 100k / 50k`) on 10 GB takes just **213.9s / 6.19 GB RSS** (81.6% less memory than `0.9.2`, with **every exported tier 100% bit-identical to standalone single-tier training**, hitting `B/Tok = 6.191`, `BPB = 2.4268` at 200k and `4.927 / 2.7223` at 50k). Encode throughput figures follow the `0.8.2` same-host baseline: single-thread ZH/EN/Code throughput is **61.2 / 27.7 / 35.5 MB/s** (**80.4 MB/s** on long ZH docs); 32-thread zero-copy `encode_batch_flat` reaches **661 / 344 / 675 MB/s**; single-thread perfect sampling reaches **31.3 / 10.4 / 10.0 MB/s** (**4.3–6.3×** SP `0.2.3` full-lattice sampling), with `0.9.4`'s O(1) `best_node` backtracking lifting standard-document encode speed by a further ~6%–9%. For full multi-scale tables, BPE speed attribution, and methodology, see [Benchmarks & Reproducible Evaluation](https://github.com/bojone/bytepiece/blob/main/docs/benchmarks_en.md).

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
