[[中文](benchmarks.md)|English]

# Benchmarks & Reproducible Evaluation

This document summarizes BytePiece's measured training speed, peak memory, tokenization throughput, and compression ratio—covering both the **`0.6.3` → `0.8.0` generational upgrade** and comparisons against the latest mainstream tokenizer libraries. Except for the explicitly labeled historical archive in Section 7, **all experiments use public HuggingFace open datasets** and can be reproduced with [`docs/run_benchmark.py`](run_benchmark.py).

---

## 1. Environment, Open Datasets & Reproduction

### 1.1 Hardware, Library Versions & Metric Definitions

- **Hardware & runtime**: Intel Xeon Platinum 8575C (192 vCPUs, all cores locked at 3.2 GHz, no single-core turbo), Python 3.12.
- **Baseline versions** (verified as the latest stable releases on PyPI; pre-releases such as `1.0.0rc` excluded):
  - `sentencepiece 0.2.3` (C++; `0.1.99` retained as an old-vs-new control, see Sections 3.1 & 6.3);
  - `tokenizers 0.23.3` (Rust; `0.21.1` also referenced), `tiktoken 0.14.0` (Rust; `0.9.0` also referenced);
  - `mistral-common 1.13.1` (`tekken v11`, Rust), public Qwen3 / Qwen2.5 vocabularies;
  - BytePiece `0.6.3` (git commit `2e72f3c`, Python + Cython + `pyahocorasick`) vs. `0.8.0` (C++17 engine);
  - `PreTrainedTokenizerFast` adapter verified compatible with `transformers 5.24.1`.
- **Compression (`B/tok`)**: `raw UTF-8 bytes / encoded tokens` (without BOS/EOS or other special tokens); higher means fewer tokens. **Mixed B/tok** is **`total bytes / total tokens`** across the three 8 MB heldout sets (ZH, EN, Code)—not the arithmetic mean of per-domain ratios.
- **Throughput (`MB/s`)**: $`10^6`$ bytes/second, best of 3 runs. `1T` is single-threaded single-document encoding; `Batch` is 32-way parallel encoding returning `list[list[int]]` (32 C++ threads for `0.8.0` and SP/tiktoken; 32-process `fork` Pool for `0.6.3`, which has no native batch API); `Flat` is BytePiece `0.8.0`'s 32-thread zero-copy NumPy API `encode_batch_flat`.
- **Training resources**: Each library trains in an **isolated subprocess**. Timing covers training + model saving only (module imports and trainer construction happen before the timer starts). We report both the main process's peak physical memory (Linux `VmHWM`, matching single-process C++/Rust libraries) and the **process-tree peak RSS** (parent + all child processes, sampled via `psutil` at 10 ms intervals with `VmHWM` as the floor), because `0.6.3` distributes Python dict shards across `multiprocessing` workers.
- **Run-to-run variance**: Figures are single-run records on a shared host (throughput takes the best of 3 runs). Background load and Python environment differences cause ~±3% throughput variance and ±0.5 s variance on short training jobs (e.g., `0.8.0` at 96 MB measured 3.14 / 3.82 / 3.60 s and 875–890 MB across three runs). **Training and decoding are fully deterministic**, so vocabulary contents and compression are identical across runs.

### 1.2 Open Datasets & Slicing Rules

All datasets require no authentication and carry clear licenses. For each shard, we take **the first 8 MB as the heldout evaluation set, then `--train-mb` MB as the training set** (strictly disjoint). Training mixes ZH/EN/Code 1:1:1 shuffled with fixed seed `42`:

| Domain | HuggingFace Dataset & Pinned Shards | License | Available Shard Text | Default Train Slice (32 MB/domain) | Heldout Eval Slice |
| :--- | :--- | :--- | ---: | ---: | ---: |
| Chinese | `wikimedia/wikipedia` (`20231101.zh/train-00002-of-00006.parquet`; automatically continues into `train-00001-of-00006.parquet` when exhausted) | CC BY-SA 3.0 / GFDL | 223.5 MB (624 MB joined) | 31,607 docs / 32.01 MB | 6,961 docs / 8.01 MB |
| English | `wikimedia/wikipedia` (`20231101.en/train-00028-of-00041.parquet`) | CC BY-SA 3.0 / GFDL | 316.1 MB | 13,276 docs / 32.15 MB | 3,685 docs / 8.00 MB |
| Code | `codeparrot/codeparrot-clean` (`file-000000000001.json.gz`, auto-generated files removed, permissive licenses only) | MIT / Apache-2.0 / BSD / ISC / MPL-2.0 | 594.3 MB | 3,035 files / 32.00 MB | 853 files / 8.00 MB |

The first 500 Chinese heldout articles are also concatenated in groups of 50 into 10 long documents (~51.5 KB each) to measure long-text throughput.

### 1.3 One-Command Reproduction & Fairness Settings

Run from the repository root (in mainland China, set `HF_ENDPOINT=https://hf-mirror.com`; if `numpy < 2.0`, install `pip install "pyarrow<18"`):

```bash
pip install . pyarrow huggingface_hub requests psutil
pip install "sentencepiece>=0.2.3" "tokenizers>=0.23.3" "tiktoken>=0.14.0"

python docs/run_benchmark.py --quick                             # smoke: 8 MB/domain, 16k vocab
python docs/run_benchmark.py                                     # default: 32 MB/domain (96 MB), 50k vocab
python docs/run_benchmark.py --train-mb 100 --vocab-size 50000   # 300 MB stress test
python docs/run_benchmark.py --train-mb 300 --vocab-size 100000 --min-count 32  # 900 MB stress test
python docs/run_benchmark.py --skip-train --sampling               # randomized tokenization comparison (Section 3.3)

# Optional: compare against BytePiece 0.6.3 (clone v0.6.3 and run `pip install .` or `python setup.py build_ext --inplace` inside it)
python docs/run_benchmark.py --legacy-repo /path/to/bytepiece-0.6.3 --libs bytepiece
```

Common flags: `--train-mb` (train MB per domain, default 32), `--eval-mb` (heldout MB per domain, default 8), `--vocab-size` (default 50000), `--min-count` (default 16), `--threads` (default `min(32, CPU cores)`, also caps HF Rayon), `--libs` (subset selection), `--legacy-repo` (enables `bytepiece_legacy` for `0.6.3` comparison plus a 600-doc cross-engine bit-exactness check), `--skip-train` (reuse trained models for evaluation only), `--data-dir` / `--out-dir` (default `docs/data` / `docs/results`, git-ignored). Missing optional libraries are skipped automatically.

**Baseline fairness settings**:
- **BytePiece `0.8.0` & `0.6.3`**: identical hyperparameters `order=6, max_piece_length=36, ensure_unicode=True, isolate_digits=False, batch_size=1000`;
- **SentencePiece `0.2.3`**: `train_extremely_large_corpus=True`, `byte_fallback=True`, NFC input preserving raw newlines, `identity` normalization, enlarged `max_sentence_length` to keep long documents. Besides the default whitespace-split `sp_bpe`, we also test **`sp_bpe_raw` with whitespace splitting disabled** (`split_by_whitespace=False`, giving BPE freedom to merge across words and indentation; unsupported on `0.1.99`, which crashes on `uint16_t` position limits). SP-Unigram fails with `isfinite` errors when whitespace splitting is disabled; on `>=900 MB`, both SP versions raise `NaN` with Python iterators because the sampler cannot determine input size, so the script automatically falls back to native `input=file` preserving newlines (resetting the timer before retry);
- **HF `tokenizers` `0.23.3`**: `NFC` + `ByteLevel` (GPT-2 regex pre-tokenization, full 256-byte alphabet). Its Unigram uses linear-space EM and panics with `likelihood is NAN` on unpre-tokenized paragraphs, so both BPE and Unigram train on regex pre-tokenized words;
- **tiktoken `o200k_base`**: official pretrained vocabulary, evaluated as an inference-only baseline (`encode_ordinary`).

---

## 2. Generational Comparison: BytePiece `0.6.3` vs `0.8.0` (Open Corpora)

Both versions are compared on **identical open data slices and hyperparameters** (`order=6, max_piece_length=36, ensure_unicode=True, min_count=16`, 32-way parallelism). Reproduce with `python docs/run_benchmark.py --legacy-repo /path/to/bytepiece-0.6.3 --libs bytepiece`.

### 2.1 Training Time, Peak Memory & Compression

| Train Size (Vocab) | Version | Actual Vocab | Train Time↓ | Main-Process Peak RSS↓ | Process-Tree Peak RSS↓ | ZH B/tok↑ | EN B/tok↑ | Code B/tok↑ | Mixed B/tok↑ |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **96 MB** (50k) | `0.6.3` (legacy) | 49,972 | 75.38 s | 2,391 MB | 42,387 MB | 4.330 | 4.193 | 4.742 | 4.410 |
| | **`0.8.0` (current)** | 49,971 | **3.60 s** | **890 MB** | **890 MB** | **4.330** | **4.193** | **4.742** | **4.410** |
| | **Improvement** | - | **20.9×** | **2.7×** | **47.6×** | Equal | Equal | Equal | Equal |
| **300 MB** (50k) | `0.6.3` (legacy) | 49,931 | 197.10 s | 3,243 MB | 88,489 MB | 4.255 | 4.392 | 4.985 | 4.523 |
| | **`0.8.0` (current)** | 49,931 | **10.22 s** | **1,466 MB** | **1,466 MB** | **4.255** | **4.392** | **4.985** | **4.523** |
| | **Improvement** | - | **19.3×** | **2.2×** | **60.4×** | Equal | Equal | Equal | Equal |
| **900 MB** (100k, `min_count=32`) | `0.6.3` (legacy) | 99,867 | 585.18 s | 8,661 MB | 168,091 MB | 4.894 | 4.664 | 5.389 | 4.964 |
| | **`0.8.0` (current)** | 99,867 | **29.59 s** | **3,441 MB** | **3,441 MB** | **4.894** | **4.664** | **5.389** | **4.964** |
| | **Improvement** | - | **19.8×** | **2.5×** | **48.8×** | Equal | Equal | Equal | Equal |

> **Memory methodology note**: `0.6.3` shards Python dicts across 32 `multiprocessing` workers and pickles them back through Queues for merging in the parent. Its main-process `VmHWM` is ~2.4–8.7 GB, but **total parent + child physical RSS** reaches **41.4 GiB / 86.4 GiB / 164.2 GiB** at 96 MB / 300 MB / 900 MB. `0.8.0` uses shared-memory C++ worker threads in a single process with a bounded streaming queue, so all threads share the same compact hash tables and process-tree RSS equals main-process RSS (just **0.87 / 1.43 / 3.36 GiB** across the three scales).

### 2.2 Tokenization Throughput, Model Loading & Serialization (96 MB, 50k Model)

| Metric | `0.6.3` (Aho-Corasick + Cython) | `0.8.0` (C++17 Double-Array Trie) | Improvement |
| :--- | ---: | ---: | ---: |
| ZH single-thread `1T` | 3.9 MB/s | **57.1 MB/s** | **14.6×** |
| ZH long docs (~51 KB) `1T` | 4.2 MB/s | **79.3 MB/s** | **18.9×** |
| EN single-thread `1T` | 2.7 MB/s | **25.1 MB/s** | **9.3×** |
| Code single-thread `1T` | 2.7 MB/s | **32.8 MB/s** | **12.1×** |
| 32-way `Batch` (ZH / EN / Code) | 58.2 / 59.7 / 50.0 MB/s (32-process fork Pool) | **306.2 / 206.4 / 306.4 MB/s** (32 threads) | **5.3× / 3.5× / 6.1×** |
| 32-thread zero-copy `Flat` (ZH / EN / Code) | Not supported | **649.3 / 346.0 / 657.0 MB/s** | **11.2× / 5.8× / 13.1×** (vs. legacy 32-proc) |
| JSON `.model` load time | 141.28 ms | **100.55 ms** (builds Double-Array Trie) | **1.4×** |
| Binary `.bpk` load time (default `mmap`) | Not supported | **1.55 ms** (zero-copy mapping, lazy indexes) | **91.1×** (vs. legacy JSON) |
| Model file size | 3.40 MB (indented JSON) | 3.40 MB (JSON) / **3.86 MB** (`.bpk` incl. prebuilt Trie) | - |
| `pickle` / `spawn` multiprocessing | Unsupported (AC automaton not picklable) | **Native** (serializes compact binary buffer) | - |
| Cross-engine encoding parity | Baseline | **Exact token-for-token match on 600 ZH/EN/Code docs (0 mismatches)** | - |

> **900 MB (100k vocab) model**: Single-thread ZH / EN / Code throughput rises from **3.7 / 2.5 / 2.5 MB/s** to **52.4 / 23.5 / 29.0 MB/s** (**14.2×** on ZH; **72.8 MB/s** on long ZH docs). Zero-copy 32-thread `Flat` reaches **576.1 / 312.2 / 578.7 MB/s** (**10.8×** the legacy 32-process Pool's 53.4 MB/s on ZH). The **7.64 MB** `.bpk` loads in **3.07 ms** vs. 282.68 ms for legacy JSON (**92.1× faster**), again with **0 cross-engine mismatches**.

**Why it's faster & fully compatible**:
- **Training**: `0.6.3` counted N-grams in nested Python dicts, ran BNLM as an $`n \times n`$ NumPy matrix recurrence, and repeatedly re-segmented pieces in Python during pruning. `0.8.0` packs $`1 \sim 7`$ byte N-grams into single `uint64_t` keys in open-addressed flat hash maps, aggregates through 256 shards, runs BNLM as a register-level recurrence, and prunes pieces in parallel over a Double-Array Trie—preserving the exact BNLM objective while eliminating Python object and IPC overhead (see [implementation_en.md](implementation_en.md)).
- **Tokenization**: `0.6.3`'s AC automaton allocated a Python tuple and boxed a float on every match, then backtracked via repeated `text = text[:s]` slicing and Python dict lookups. `0.8.0` scans forward from each byte offset along the Double-Array Trie with zero Python allocations in the hot loop, emits token IDs directly from Trie nodes during backtracking, and reuses `thread_local` buffers.
- **Zero quality trade-off (in `0.8.0`)**: `0.8.0` matches `0.6.3` compression at every scale (50k vocabularies differ by at most 1 piece due to floating-point ties) and encodes legacy models bit-for-bit identically—existing models get the full speedup without retraining (`0.8.1` goes further by fixing the `ensure_unicode` dead-path issue for higher compression, see [Section 3.4](#34-ensure_unicode-dead-path-fix--compression-comparison-v081)).

---

## 3. Same-Corpus Training Comparison (96 MB Mixed Corpus, 50k Vocab, 32 Threads)

### 3.1 Training Time, Peak Memory & Compression

| Library / Algorithm | Actual Vocab | Train Time↓ | Peak RSS↓ | ZH B/tok↑ | EN B/tok↑ | Code B/tok↑ | Mixed B/tok↑ |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **BytePiece 0.8.0** | 49,971 | **3.14 s** | **877 MB** | **4.330** | 4.193 | **4.742** | **4.410** |
| SP-Unigram `0.1.99` (legacy) | 50,000 | 51.34 s | 3,142 MB | 4.184 | 3.931 | 2.352 | 3.266 |
| SP-Unigram `0.2.3` (latest) | 50,000 | 60.99 s | 1,884 MB | 4.184 | 3.932 | 2.357 | 3.269 |
| SP-BPE `0.1.99` (legacy, whitespace split) | 50,000 | 625.31 s | 2,356 MB | 4.267 | 4.243 | 2.470 | 3.429 |
| SP-BPE `0.2.3` (latest, whitespace split) | 50,000 | 9.24 s | 1,683 MB | 4.266 | 4.243 | 2.473 | 3.431 |
| SP-BPE-Raw `0.2.3` (no whitespace split) | 50,000 | 22.77 s | 3,577 MB | 4.187 | **4.607** | 3.786 | 4.167 |
| HF `tokenizers` BPE `0.23.3` | 50,000 | 28.00 s | 2,931 MB | 4.025 | 4.075 | 3.614 | 3.893 |
| HF `tokenizers` Unigram `0.23.3` | 50,000 | 44.72 s | 2,842 MB | 3.986 | 3.095 | 3.031 | 3.319 |
| *Ref: tiktoken `o200k_base` `0.14.0` (200k pretrained)* | 200,019 | - | - | 3.118 | 4.301 | 4.094 | 3.762 |

### 3.2 Tokenization Throughput (MB/s, Single-Thread & 32-Thread Batch Across ZH/EN/Code)

| Library / Algorithm | ZH 1T↑ | ZH Long 1T↑ | EN 1T↑ | Code 1T↑ | Batch ZH/EN/Code↑ | Flat ZH/EN/Code↑ |
| :--- | ---: | ---: | ---: | ---: | :---: | :---: |
| **BytePiece 0.8.0** | **58.6** | **79.5** | **26.6** | **32.2** | **289.8 / 201.0 / 293.1** | **610.4 / 345.9 / 619.7** |
| SP-Unigram `0.1.99` (legacy) | 11.8 | 14.2 | 7.8 | 6.9 | 104.7 / 91.4 / 49.5 | - |
| SP-Unigram `0.2.3` (latest) | 31.9 | 41.3 | 17.4 | 18.9 | 138.2 / 123.1 / 74.8 | - |
| SP-BPE `0.1.99` (legacy) | 6.3 | 7.8 | 2.2 | 2.5 | 81.5 / 37.8 / 28.2 | - |
| SP-BPE `0.2.3` (latest) | 17.6 | 19.0 | 4.1 | 4.6 | 124.7 / 70.7 / 53.9 | - |
| SP-BPE-Raw `0.2.3` (no whitespace split) | 17.8 | 19.8 | 3.6 | 4.1 | 121.9 / 71.7 / 61.3 | - |
| HF `tokenizers` BPE `0.23.3` | 3.2 | 3.9 | 2.7 | 2.4 | 23.4 / 31.1 / 28.1 | - |
| HF `tokenizers` Unigram `0.23.3` | 2.1 | 3.1 | 2.1 | 1.6 | 8.9 / 6.9 / 5.2 | - |
| *Ref: tiktoken `o200k_base` `0.14.0`* | 12.8 | 14.7 | 20.7 | 19.1 | 47.0 / 79.2 / 102.6 | - |

**Key takeaways**:
- **Training efficiency**: Against `sp_bpe_raw` (equal boundary freedom), BytePiece trains **7.3× faster** at **25%** of the peak memory; **2.9× faster** than default `sp_bpe`, **8.9× faster** than HF BPE `0.23.3`, and **19.4× faster** than SP-Unigram `0.2.3`.
- **Compression**: BytePiece ranks first on Chinese (4.330), Code (4.742), and **Mixed (4.410)**. On English, boundary-free greedy BPE (`sp_bpe_raw`, 4.607) is higher because greedy BPE aggressively merges frequent phrases like `" of the "` to cut token counts directly, whereas Unigram maximizes likelihood $`\prod p(w_i)`$ and merges low-probability long phrases more conservatively. With only a 50k vocabulary, BytePiece already beats the 200k `o200k_base` on Chinese (28% fewer tokens) and Code (14% fewer tokens).
- **Throughput**: Against all upgraded baselines, BytePiece's single-thread Chinese throughput is still **1.8×** SP-Unigram `0.2.3` and **4.6×** `tiktoken 0.14.0`; zero-copy `Flat` reaches **346~620 MB/s** across the three domains. Every model passes NFC lossless reconstruction checks on 200 samples per domain.

### 3.3 Randomized Tokenization (Subword Regularization) Comparison

Randomized modes differ fundamentally across libraries: **tiktoken** has no randomized mode; **SP-BPE / HF-BPE** only support BPE-Dropout (randomly dropping merges rather than sampling from the segmentation posterior); **SP-Unigram / HF-Unigram** and **BytePiece** sample according to $`P(w) \propto \exp(\alpha S(w))`$. Throughput and same-seed reproducibility on the 96 MB / 50k models (`alpha=0.2`, `dropout=0.1` for BPE):

| Library / Randomized Mode | 1T ZH / EN / Code↑ | 32-Thread Batch ZH / EN / Code↑ | 1T Same-Seed Reproducible | 32T Same-Seed Reproducible | 1T == 32T |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **BytePiece perfect sampling (`alpha=0.2`)** | **29.8 / 10.2 / 9.7** | **186.9 / 87.9 / 88.0** (Flat **447.4 / 204.8 / 201.9**) | **Yes** | **Yes** | **Token-identical** |
| SP-Unigram `0.2.3` full lattice (`nbest=-1`) | 5.0 / 2.4 / 2.2 | 64.5 / 36.3 / 26.5 | Yes | **No** | **No** |
| SP-Unigram `0.2.3` Top-k (`nbest=64`) | 1.0 / 0.6 / 0.7 | 18.8 / 18.8 / 15.2 | Yes | **No** | **No** |
| HF-Unigram `0.23.3` (`nbest=0`) | 1.1 / 0.9 / 0.9 | 19.7 / 17.0 / 14.9 | No seed API | **No** | **No** |
| SP-BPE `0.2.3` (`dropout=0.1`) | 13.1 / 3.4 / 3.4 | 112.5 / 59.5 / 35.1 | Yes | **No** | **No** |
| HF-BPE `0.23.3` (`dropout=0.1`) | 3.0 / 2.2 / 2.1 | 33.6 / 29.1 / 29.0 | No seed API | **No** | **No** |
| tiktoken `0.14.0` | Unsupported | Unsupported | - | - | - |

We also verified **distributional exactness** on an identical toy vocabulary and log-probabilities: a 10-byte string admitting **251** valid segmentations, comparing 100,000 samples per engine against the exact Boltzmann distribution via Total Variation Distance (TVD) and KL divergence:
- **BytePiece perfect sampling**: Covers all **251/251** segmentations at $`\alpha = 0, 0.2, 1.0`$, with TVD **0.015–0.019** and KL **≈ 0.0011**—right at the Monte Carlo noise floor for $`N=10^5`$ samples ($`\mathbb{E}[\mathrm{KL}] \approx (K-1)/(2N) = 0.00125`$). Single-thread speed is **4.4–6.0×** SP's full-lattice sampler, 32-thread zero-copy is **5.6–7.6×**, and per-document seed derivation makes batch sampling **strictly reproducible across thread counts**.
- **SP-Unigram `0.2.3`**: `nbest=-1` is also exact (KL ≈ 0.0013), but multi-threaded OpenMP sampling **cannot be reproduced** even with `set_random_generator_seed`. Truncated `nbest=16` covers only 16/251 segmentations (KL **0.98–2.75**), while `nbest=64` frequently logs `NBest search exceeded max shrink count` on long inputs and **silently falls back to deterministic Viterbi**, making it the slowest option.
- **HF-Unigram `0.23.3`**: Requires an `unk_token` to sample without errors. `nbest_size=0` (supposedly full lattice) actually samples from only **16** candidates (identical to `nbest=16`, TVD **0.63–0.90**), and `alpha=0` collapses to a **single deterministic segmentation** (TVD **0.996**).

---

### 3.4 `ensure_unicode` Dead-Path Fix & Compression Comparison (v0.8.1)

In v0.8.0 and earlier, combining `ensure_unicode=True` with `min_count` pruning created all-$`-\infty`$ dead ends inside low-frequency multi-byte characters, degrading the rest of the line into single-byte fallback (~**88.6%** of docs hit dead paths on WuDao 10k at `min_count=32`). v0.8.1 replaces missing N-gram scores with a finite $`-1000`$ penalty (preserving character boundaries with no dead paths). Compression (`B/tok`) before vs. after the fix and with `ensure_unicode=False` under identical settings:

| Training Corpus (Settings) | Version / Config | Actual Vocab | Invalid UTF-8 Multi-Byte Pieces | ZH B/tok↑ | EN B/tok↑ | Code B/tok↑ | Mixed B/tok↑ |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Open 96 MB** (50k, `min_count=16`) | `0.8.0` (`ensure_unicode=True`) | 49,971 | 0 | 4.330 | 4.193 | **4.742** | 4.410 |
| | **`0.8.1` (`ensure_unicode=True`)** | 49,970 | 0 | **4.360** | 4.193 | 4.731 | **4.417** |
| | `0.8.1` (`ensure_unicode=False`) | 49,972 | 1,478 | 4.298 | **4.194** | 4.733 | 4.396 |
| **Open 300 MB** (50k, `min_count=16`) | `0.8.0` (`ensure_unicode=True`) | 49,931 | 0 | 4.255 | **4.392** | **4.985** | 4.523 |
| | **`0.8.1` (`ensure_unicode=True`)** | 49,930 | 0 | **4.285** | 4.391 | 4.980 | **4.532** |
| | `0.8.1` (`ensure_unicode=False`) | 49,930 | 908 | 4.251 | **4.392** | 4.981 | 4.520 |
| **WuDao 10k (~20 MB)** (target 50k, `min_count=32`, 5k heldout docs) | `0.8.0` (`ensure_unicode=True`) | 14,103 | 0 | 4.193 | - | - | - |
| | **`0.8.1` (`ensure_unicode=True`)** | **27,404** | 0 | **4.869 (+16.1%)** | - | - | - |
| | `0.8.1` (`ensure_unicode=False`) | 26,190 | - | 4.688 | - | - | - |

**Key takeaways**:
- **Major gains on small/medium corpora**: On WuDao 10k (`min_count=32`), dead paths previously capped the learned vocabulary at just 14,103 pieces (far below the 50k budget). With the fix, 27,404 valid pieces are learned, lifting heldout ZH compression from **4.193 to 4.869 (+16.1%)**. Open 96 MB / 300 MB ZH compression also improves by ~**0.7%**.
- **`ensure_unicode=True` beats `False`**: Disabling `ensure_unicode` pollutes the vocabulary with ~900–1,500 broken byte fragments, wasting slots and yielding lower ZH compression across all three experiments; EN and Code are virtually tied since ASCII dominates.
- **No extra training cost**: 96 MB training still takes ~3.5 s at ~877 MB peak RSS, unchanged from `0.8.0`.

---

## 4. Large-Scale Open-Corpus Stress Tests (96 MB / 300 MB / 900 MB)

Scaling training data on the same open shards (1:1:1 ZH/EN/Code mix, 32 threads):

| Train Size | Target Vocab | Library / Algorithm | Train Time↓ | Peak RSS↓ | ZH B/tok↑ | EN B/tok↑ | Code B/tok↑ | Mixed B/tok↑ |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **96 MB** | 50k | **BytePiece** | **3.14 s** | **877 MB** | **4.330** | 4.193 | **4.742** | **4.410** |
| | | SP-Unigram `0.1.99` / `0.2.3` | 51.34 / 60.99 s | 3,142 / 1,884 MB | 4.184 | 3.932 | 2.357 | 3.269 |
| | | SP-BPE `0.1.99` (legacy) | 625.31 s | 2,356 MB | 4.267 | 4.243 | 2.470 | 3.429 |
| | | SP-BPE `0.2.3` / Raw | 9.24 / 22.77 s | 1,683 / 3,577 MB | 4.266 / 4.187 | 4.243 / **4.607** | 2.473 / 3.786 | 3.431 / 4.167 |
| | | HF BPE / Unigram `0.23.3` | 28.00 / 44.72 s | 2,931 / 2,842 MB | 4.025 / 3.986 | 4.075 / 3.095 | 3.614 / 3.031 | 3.893 / 3.319 |
| **300 MB** | 50k | **BytePiece** | **10.08 s** | **1,452 MB** | **4.255** | 4.392 | **4.985** | **4.523** |
| | | SP-Unigram `0.1.99` / `0.2.3` | 139.63 / 227.44 s | 9,423 / 5,675 MB | 4.193 | 3.965 | 2.369 | 3.287 |
| | | SP-BPE `0.1.99` (legacy) | Not run (est. >30 min) | - | - | - | - | - |
| | | SP-BPE `0.2.3` / Raw | 26.05 / 70.76 s | 3,933 / 9,945 MB | 4.238 / 4.157 | 4.261 / **4.628** | 2.484 / 3.820 | 3.436 / 4.176 |
| | | HF BPE / Unigram `0.23.3` | 63.61 / 92.73 s | 6,145 / 3,330 MB | 4.007 / 3.973 | 4.091 / 2.982 | 3.633 / 2.893 | 3.900 / 3.216 |
| **900 MB** | 100k | **BytePiece** | **30.23 s** | **3,432 MB** | **4.894** | 4.664 | **5.389** | **4.964** |
| | | SP-Unigram `0.1.99` / `0.2.3` | 394.41 / 201.47 s | 28,201 / 10,035 MB | 4.371 | 4.128 | 2.301 | 3.313 |
| | | SP-BPE `0.1.99` (legacy) | Not run (est. >1.5 h) | - | - | - | - | - |
| | | SP-BPE `0.2.3` / Raw | 79.12 / 225.18 s | 11,239 / 28,720 MB | 4.687 / 4.599 | 4.553 / **5.140** | 2.543 / 4.069 | 3.631 / 4.561 |
| | | HF BPE / Unigram `0.23.3` | 203.39 / 259.79 s | 18,598 / 8,250 MB | 4.398 / 4.247 | 4.327 / 2.787 | 3.735 / 2.737 | 4.131 / 3.126 |

- **Near-linear scaling**: From 96 MB → 300 MB → 900 MB, BytePiece training time scales **3.14 → 10.08 → 30.23 s** and peak memory **0.88 → 1.45 → 3.43 GB**. At 900 MB / 100k, it is **7.4× faster** than `sp_bpe_raw` (at **12%** of its memory), **2.6× faster** than default `sp_bpe` (**31%** memory), **6.7× faster** than SP-Unigram `0.2.3` (**34%** memory), and **6.7× faster** than HF BPE `0.23.3` (**18%** memory).
- **Throughput**: The 300 MB (50k) model achieves **59.1 / 25.6 / 32.4 MB/s** single-threaded across ZH/EN/Code (**82.9 MB/s** on long ZH docs) and **637.0 / 337.8 / 645.1 MB/s** on Flat batch. The 900 MB (100k) model's larger Trie exceeds L2 cache, giving **52.2 / 23.6 / 29.2 MB/s** single-threaded (**74.2 MB/s** long ZH) while Flat batch stays at **574.7 / 328.9 / 593.5 MB/s**.
- **Compression vs. data scale**: BytePiece Mixed B/tok rises steadily **4.410 → 4.523 → 4.964** (ZH Wikipedia at 32 MB is slightly inflated because the eval slice sits right before the training slice in the same shard; more diverse training data converges to true generalization).

---

## 5. Pretrained Vocabulary Comparison (~130k–240k Tier)

Comparing the latest official open pretrained vocabularies, all evaluated on the **three open heldout sets** from Section 1:

| Pretrained Tokenizer | Actual Vocab | 1T ZH/EN/Code↑ | 32T ZH Batch↑ | ZH Wiki B/tok↑ | EN Wiki B/tok↑ | Code B/tok↑ | Mixed B/tok↑ |
| :----: | :----: | :----: | :----: | :----: | :----: | :----: | :----: |
| **BytePiece `eu.plus.240k` (general, 185GB ZH/EN/Code)** | 239,862 | **54.7 / 17.2 / 28.6** | **609.0** (Flat) | **3.424** | **5.361** | **4.280** | **4.212** |
| **BytePiece `eu.plus.160k` (general)** | 159,831 | **56.7 / 17.3 / 29.8** | **641.9** (Flat) | 3.068 | **5.200** | 3.990 | 3.902 |
| tiktoken `o200k_base` (`0.14.0`) | 200,019 | 14.2 / 23.5 / 21.0 | 41.6 | 3.118 | 4.301 | 4.094 | 3.762 |
| tiktoken `o200k_harmony` (`0.14.0`) | 201,088 | 14.0 / 24.6 / 21.4 | 42.8 | 3.118 | 4.301 | 4.094 | 3.762 |
| tiktoken `cl100k_base` (`0.14.0`) | 100,277 | 12.5 / 15.9 / 13.2 | 36.9 | 2.183 | 4.216 | 4.132 | 3.201 |
| Qwen3 / Qwen2.5 (`tokenizers 0.23.3`) | 151,669 / 151,665 | 2.9 / 2.2 / 2.1 | 15.9 | **3.406** | 4.002 | 4.025 | 3.788 |
| Mistral `tekken v11` (Small 3.2, `1.13.1`) | 131,072 | 9.1 / 11.8 / 11.0 | No native batch API | 2.765 | 4.004 | 3.786 | 3.426 |
| **BytePiece `zh.id.eu.240k` (ZH-web trained)** | 239,066 | **44.9 / 33.3 / 43.7** | **572.4** (Flat) | 2.864* | 3.317* | 2.058* | 2.640* |
| **BytePiece `zh.id.eu.160k` (ZH-web trained)** | 159,220 | **46.9 / 37.1 / 47.8** | **524.6** (Flat) | 2.796* | 3.037* | 1.946* | 2.498* |

**Conclusions & notes**:
- **Generational audit**: Although Mistral Small 3.2's `tekken v11` JSON contains 150k slots (adding multimodal and special-token configs), its core BPE vocabulary remains **131,072**, with compression identical to the older Nemo `v3`. Qwen3 and Qwen2.5 share the exact same `vocab.json` hash (Qwen3 only adds 4 special tokens), and `o200k_harmony` only extends conversation control tokens.
- **General-purpose use**: `eu.plus.240k` leads on English Wikipedia (5.361 vs. `o200k_base` 4.301 and Qwen3 4.002), Code (4.280 vs. 4.094 / 4.025), and **Mixed compression (4.212 vs. 3.762 / 3.788)**, while tying Qwen3 on Chinese Wikipedia (3.424 vs. 3.406). Single-thread ZH speed is **3.9×** `o200k_base`, and zero-copy ZH batch is **14.6×**.
- **Domain match matters**: The ZH-web-trained `zh.id.eu` series underperforms on out-of-domain English Wikipedia and code (*). Meanwhile, the **100k BytePiece** trained on the open mixed corpus in Section 4 reaches **4.964** Mixed B/tok on the open heldout sets—showing that domain-matched training beats simply scaling up a generic vocabulary.

---

## 6. Attribution Analysis & SentencePiece Version Evolution

### 6.1 Tokenization Speed Attribution (Why ~58.6 MB/s on ZH vs. ~26.6 MB/s on EN?)

Core-pinned in-process cross-checks confirm the current release remains **1.5%–8.2% faster** than the earlier slimmed-down `v_70` snapshot across all four eval sets (no regression); ±3% run-to-run variance comes from shared-host background load. Throughput differences across domains are governed by **Trie probes per byte** and **average document length**:

| Eval Set (same open 50k model) | Avg Doc Length | Trie Steps / Byte `steps/B` | DP Updates / Byte `upd/B` | 1-Thread Throughput |
| :--- | ---: | ---: | ---: | ---: |
| Chinese Wikipedia | 1,151 B | 1.76 | 1.03 | 58.6 MB/s |
| Chinese Long Docs (50-doc concat) | 51,482 B | 1.76 | 1.03 | **79.5 MB/s** |
| English Wikipedia | 2,171 B | **3.61** | 1.36 | 26.6 MB/s |
| GitHub Python Code | 9,379 B | **4.30** | 1.25 | 32.2 MB/s |

- In 3-byte UTF-8 Chinese characters, the two continuation bytes rarely start a long token, so each byte needs only 1.76 probes. In English, every letter prefixes many words (`t/th/the/there...`), and code prefixes are even denser (`s/se/sel/self/self.`), requiring **2.1–2.4×** more probes per byte than Chinese.
- A Chinese Wikipedia article averages just 1.15 KB, so per-document fixed costs (NFC, chunking, output list allocation) weigh heavily. Concatenating into ~51 KB documents amortizes that overhead, lifting throughput on the same model from **58.6 to 79.5 MB/s (+36%)**.

### 6.2 Why Is BPE (and Default SP) Compression Lower on Code?

**27.1%** of bytes in the code eval set are whitespace (indentation and newlines), and identifiers sit tightly against operators:
- **Regex / whitespace pre-tokenization boundaries**: HF BPE's GPT-2 regex splits letters, digits, punctuation, and whitespace into separate classes and treats `_` as punctuation, so `__init__` gets fragmented and `self.` or `=None` can never merge across classes. Default SP splits on whitespace and maps spaces to `▁`, turning a 12-space indent into 12 standalone `▁` tokens. Measured over the first 200 code files, **pure-whitespace token share** is **38.7%** for SP-BPE, **42.5%** for SP-Unigram, and **9.1%** for HF-BPE, versus just **7.9%** for BytePiece.
- **Cross-boundary atomic pieces**: With no pre-tokenization, BytePiece's 50k vocabulary contains **1,270** "indent + keyword" pieces and **4,372** "word + punctuation" pieces. On an identical code snippet, BytePiece needs only 16 tokens (including `'    def __init__(self, '`, `'        self.'`, `'            return []\n'`), compared to 36 for HF-BPE and 52 for SP-BPE.
- **Greedy merge vs. global optimum**: Even after upgrading to SP `0.2.3` and disabling whitespace splitting (`sp_bpe_raw`), Code B/tok rises to **3.786** (comparable to HF-BPE's 3.614) but still trails BytePiece's **4.742**. The remaining gap comes from BPE's local greedy merges (early frequent short merges can block longer words) versus BytePiece's global Viterbi optimum.

### 6.3 SentencePiece `0.1.99` vs `0.2.3` Evolution

Training time, peak memory, and single-thread ZH throughput across four scales (each version loads its own trained model for inference timing):

| Scale (Vocab) | Algorithm | `0.1.99` Train Time / Peak RSS | `0.2.3` Train Time / Peak RSS | `0.1.99` ZH 1T | `0.2.3` ZH 1T |
| :--- | :--- | :---: | :---: | ---: | ---: |
| **24 MB** (16k) | SP-Unigram | 19.41 s / 854 MB | 12.63 s / 523 MB | 10.4 MB/s | 35.5 MB/s |
| | SP-BPE (default) | 42.39 s / 658 MB | **1.63 s** / 516 MB | 7.6 MB/s | 23.4 MB/s |
| **96 MB** (50k) | SP-Unigram | 51.34 s / 3,142 MB | 60.99 s / 1,884 MB | 11.8 MB/s | 31.9 MB/s |
| | SP-BPE (default) | 625.31 s / 2,356 MB | **9.24 s** / 1,683 MB | 6.3 MB/s | 17.6 MB/s |
| | SP-BPE-Raw (no ws split) | Unsupported (`uint16_t` overflow crash) | **22.77 s** / 3,577 MB | - | 17.8 MB/s |
| **300 MB** (50k) | SP-Unigram | 139.63 s / 9,423 MB | 227.44 s / 5,675 MB | 11.7 MB/s | 32.0 MB/s |
| | SP-BPE (default) | Not run | **26.05 s** / 3,933 MB | - | 17.5 MB/s |
| | SP-BPE-Raw (no ws split) | Unsupported | **70.76 s** / 9,945 MB | - | 17.5 MB/s |
| **900 MB** (100k) | SP-Unigram | 394.41 s / 28,201 MB | 201.47 s / 10,035 MB | 9.8 MB/s | 26.1 MB/s |
| | SP-BPE (default) | Not run | **79.12 s** / 11,239 MB | - | 16.1 MB/s |
| | SP-BPE-Raw (no ws split) | Unsupported | **225.18 s** / 28,720 MB | - | 16.4 MB/s |

- **BPE trainer rewrite**: `0.1.99` linearly scanned the active set every round, rescanned the full cache every 100 rounds, and tracked all corpus positions in a red-black tree (`std::set`). `0.2.3` switches to a priority queue + contiguous position arrays + Fenwick-tree global search pruning—speeding up BPE training **68×** at 96 MB and **26×** at 24 MB, and removing the 65,535-symbol sentence limit so `sp_bpe_raw` can run.
- **Unigram memory & inference optimizations**: At 900 MB / 100k, `0.2.3` trains **2× faster** and cuts peak memory from 28.2 GB to **10.0 GB**. Both versions achieve nearly identical compression on the same input, while `0.2.3`'s C++ inference engine boosts single-thread ZH throughput by ~**2.7×**. In addition, `tokenizers 0.23.3` improves BPE batch throughput by **2.5–4×** over `0.21.1`, and `tiktoken 0.14.0` improves single-thread throughput by ~**2.8×** over `0.9.0`.

---

## 7. Early-Version Historical Archive (v0.2.0, from the Original Blog)

The figures below come from BytePiece's initial release (v0.2.0) on non-public corpora against contemporary SentencePiece, kept solely as a historical archive. For current performance, refer to the reproducible open-corpus results in Sections 2–5.

Small-scale comparison (100k WuDao docs, 50k vocab):

| | Train Time↓ | Peak Memory↓ | Compression↑ | Tokenization Speed↑ |
| :----: | :----: | :----: | :----: | :----: |
| SP-BPE | 55.3 min | 5.2 GB | 4.80 | 5.47 |
| SP-Unigram | 1.6 min | 2.5 GB | 4.73 | 7.84 |
| BytePiece | 6.5 min | 4.3 GB | 5.05 | 2.50 |

Large-scale comparison (13 GB ZH/EN mixed corpus, 100k vocab):

| | Train Time↓ | Peak Memory↓ | Compression (in-domain)↑ | Compression (out-of-domain)↑ | Tokenization Speed↑ |
| :----: | :----: | :----: | :----: | :----: | :----: |
| SP-BPE | 19.21 h | 97 GB | 4.52 | 4.46 | 1.27 |
| SP-Unigram | 2.02 h | 384 GB | 4.51 | 4.48 | 5.55 |
| BytePiece | 2.24 h | 51 GB | 5.39 | 4.51 | 1.92 |

See the [original blog post](https://kexue.fm/archives/9752#%E6%95%88%E6%9E%9C%E6%B5%8B%E8%AF%95) (in Chinese) for historical details.

---

## 8. Roadmap

- [x] **High-performance C++17 engine & ecosystem (v0.8.0, upgraded from v0.6.3)**: Double-Array Trie forward Viterbi, compact flat-hash N-gram counting, shared-memory multithreaded pipeline; removed `pyahocorasick` and `Cython`; `pickle` serialization (multiprocessing DataLoader ready), compact binary format with millisecond `mmap` loading, lossless HuggingFace `tokenizer.json` export & `PreTrainedTokenizerFast` adapter, `cibuildwheel` cross-platform wheel CI.
- [x] **Special tokens & templates (v0.8.0)**: Custom special-token registration (`lstrip`/`rstrip`) and `allowed_special`/`disallowed_special` matching controls; `TemplateProcessor`, FIM, and Jinja2/Callable chat templates.
- [x] **Structured outputs (v0.8.0)**: Char-level and byte-level offset mapping (NFC-aligned); built-in left/right truncation, sliding-window overflow, padding, `attention_mask` / `token_type_ids`, and NumPy / PyTorch tensor output.
- [x] **Streaming incremental decoding (v0.8.0)**: `IncrementalDecoder` / `decode_stream` with a built-in UTF-8 state machine buffering incomplete byte tails for autoregressive LLM generation.
- [x] **Reproducible open-corpus benchmarks**: One-command training/tokenization comparison script (`docs/run_benchmark.py`) on HuggingFace Chinese/English Wikipedia and GitHub Python, including optional `--legacy-repo` generational comparison.
- [ ] **Large-scale training & maintenance (under consideration)**: Optional disk-backed bucketing / approximate high-frequency pruning for bounded-memory training; incremental training and domain vocabulary expansion.
