[[中文](benchmarks.md)|English]

# Benchmarks & Reproducible Evaluation

This document summarizes measured training speed, peak memory, tokenization throughput, compression (`B/Tok`), and cross-entropy (`BPB`) for the **latest BytePiece (`0.9.4`, zero-BNLM deterministic bottom-up minimum-entropy merging engine)** against mainstream tokenizer libraries, along with the full `0.6.3` → `0.9.4` evolution. Except for the explicitly labeled historical archive in Section 7, **all experiments use public HuggingFace open datasets** and can be reproduced with [`docs/run_benchmark.py`](run_benchmark.py).

---

## 1. Environment, Open Datasets & Reproduction

### 1.1 Hardware, Library Versions & Metric Definitions

- **Hardware & runtime**: Intel Xeon Platinum 8575C (192 vCPUs, all cores locked at 3.2 GHz, no single-core turbo), Python 3.12.
- **Baseline versions** (verified as the latest stable releases on PyPI; pre-releases such as `1.0.0rc` excluded):
  - `sentencepiece 0.2.3` (C++; `0.1.99` retained as an old-vs-new control, see Sections 3.1 & 6.3);
  - `tokenizers 0.23.3` (Rust; `0.21.1` also referenced), `tiktoken 0.14.0` (Rust; `0.9.0` also referenced);
  - `mistral-common 1.13.1` (`tekken v11`, Rust), public Qwen3 / Qwen2.5 vocabularies;
  - BytePiece **`0.9.4` (latest: zero-BNLM deterministic bottom-up minimum-entropy merging + Grow-and-Prune, removing `order`/`min_count`/`direction`/`boundary_calibration` hyperparameters)**, with `0.9.3` / `0.9.2` / `0.9.1` / `0.9.0` / `0.8.3` / `0.8.2` / `0.8.1` / `0.8.0` / `0.6.3` retained for evolution comparison;
  - `PreTrainedTokenizerFast` adapter verified compatible with `transformers 5.24.1`.
- **Compression (`B/Tok`, higher is better)**: `raw UTF-8 bytes / encoded tokens` (without `<bos>`/`<eos>` or other special tokens), assigning every token a uniform cost of `1`. **Mixed compression** is **`total bytes / total tokens`** across the three 8 MB heldout sets (ZH, EN, Code)—not the arithmetic mean of per-domain ratios. Evaluated for all models, including pretrained `tiktoken o200k_base`.
- **Cross-Entropy (`BPB`, in `Bit/B`, lower is better)**: Computed over the deterministic token sequence as $`\text{BPB} = -\frac{1}{L}\sum_{i=1}^N \log_2 p(w_i)`$, factoring as $`(\text{B/Tok})^{-1} \times (\text{Bit/Tok})`$—capturing both token count and probability mass while naturally penalizing vocabulary bloat via $`\sum_w p(w) = 1`$. **All trainable models (Unigram and BPE) are evaluated on both compression and BPB**; pretrained `tiktoken` without public training data reports compression only, and randomized-sampling mode skips BPB. Unigram models use generative probabilities after sentinel exclusion and $`\ln Z`$ renormalization, while BPE models use empirical token frequencies fitted on the training split outside the training timer (first-order empirical entropy), with penalties for unseen characters and zero-count tokens (see [Section 3.5](#35-cross-entropy-bpb-compression--vocabulary-scaling) for full conventions and audits).
- **Throughput (`MB/s`)**: $`10^6`$ bytes/second, best of 3 runs. `1T` is single-threaded single-document encoding; `Batch` is 32-way parallel encoding returning `list[list[int]]` (32 C++ threads for `0.8.0` and SP/tiktoken; 32-process `fork` Pool for `0.6.3`, which has no native batch API); `Flat` is BytePiece's 32-thread zero-copy NumPy API `encode_batch_flat` (available since `0.8.0`).
- **Training resources**: Each library trains in an **isolated subprocess**. Timing covers training + model saving only (module imports and trainer construction happen before the timer starts). We report both the main process's peak physical memory (Linux `VmHWM`, matching single-process C++/Rust libraries) and the **process-tree peak RSS** (parent + all child processes, sampled via `psutil` at 10 ms intervals with `VmHWM` as the floor), because `0.6.3` distributes Python dict shards across `multiprocessing` workers.
- **Run-to-run variance**: Figures are single-run records on a shared host (throughput takes the best of 3 runs). Background load and Python environment differences cause ~±3–10% throughput variance and ±0.5 s variance on short training jobs (e.g., `0.8.0` at 96 MB measured 3.14 / 3.82 / 3.60 s and 875–890 MB across three runs). **Training and decoding are fully deterministic**, so vocabulary contents and compression are identical across runs.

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
python docs/run_benchmark.py --train-mb 300 --vocab-size 100000            # 900 MB stress test
python docs/run_benchmark.py --skip-train --sampling               # randomized tokenization comparison (Section 3.3)

# Optional: compare against BytePiece 0.6.3 (clone v0.6.3 and run `pip install .` or `python setup.py build_ext --inplace` inside it)
python docs/run_benchmark.py --legacy-repo /path/to/bytepiece-0.6.3 --libs bytepiece
```

Common flags: `--train-mb` (train MB per domain, default 32), `--eval-mb` (heldout MB per domain, default 8), `--vocab-size` (default 50000), `--threads` (default `min(32, CPU cores)`, also caps HF Rayon), `--libs` (subset selection), `--legacy-repo` (enables `bytepiece_legacy` for `0.6.3` comparison plus a 600-doc cross-engine bit-exactness check), `--skip-train` (reuse trained models for evaluation only), `--data-dir` / `--out-dir` (default `docs/data` / `docs/results`, git-ignored). Missing optional libraries are skipped automatically.

**Baseline fairness settings**:
- **BytePiece `0.9.4` (current latest)**: uses `max_piece_length=36, ensure_unicode=True, isolate_digits=False, batch_size=1000` (no N-gram order, count cutoff, scan direction, or boundary-calibration hyperparameters needed); legacy `0.6.3`–`0.9.3` BNLM benchmarks all used `order=6, max_piece_length=36, ensure_unicode=True` (see Section 3.4 for version-by-version evolution);
- **SentencePiece `0.2.3`**: `byte_fallback=True`, NFC input preserving raw newlines, `identity` normalization, `add_dummy_prefix=False, remove_extra_whitespaces=False`, enlarged `max_sentence_length` to keep long documents. **The script benchmarks two configurations side-by-side by default**: (1) **Default settings** (`sp_unigram_default` / `sp_bpe_default` / `sp_bpe_raw_default`, preserving SP's out-of-the-box split behavior for users who rely on defaults); (2) **Compression-tuned settings** (`sp_unigram` / `sp_bpe` / `sp_bpe_raw`, enabling lossless compression-friendly flags `split_by_unicode_script=False, split_by_number=False, allow_whitespace_only_pieces=True, max_sentencepiece_length=36, treat_whitespace_as_suffix=True` to allow cross-script, alphanumeric, and pure-whitespace/indentation pieces, matching BytePiece's 36-byte cap—see Section 3.6 for the tuning ablations). Besides whitespace-split `sp_bpe` / `sp_unigram`, we also test **`sp_bpe_raw` with whitespace splitting disabled** (`split_by_whitespace=False`; unsupported on `0.1.99`, which crashes on `uint16_t` position limits). SP-Unigram fails with `isfinite` errors when whitespace splitting is disabled; on `>=900 MB`, feeding whole documents lets cross-line space-free strings (up to 11 KB) underflow SP's linear-space forward EM (`isfinite(score)`), so the script automatically retries with **streaming chunks of at most 32 lines and 2 KB (split at safe UTF-8 boundaries)** (avoiding both underflow and pathological lattice blowup on multi-KB single-line Wikitables while keeping internal `\n` for training; native `input=file` or single-line splitting would strip trailing `\n` and drop newlines from the vocabulary entirely);
- **HF `tokenizers` `0.23.3`**: `NFC` + `ByteLevel` (GPT-2 regex pre-tokenization, full 256-byte alphabet). Its Unigram uses linear-space EM and panics with `likelihood is NAN` on unpre-tokenized paragraphs, so both BPE and Unigram train on regex pre-tokenized words;
- **tiktoken `o200k_base`**: official pretrained vocabulary, evaluated as an inference-only baseline (`encode_ordinary`).

---

## 2. Generational Comparison: BytePiece `0.6.3` vs `0.8.0` (Open Corpora)

This section records the `0.8.0` pure C++ engineering rewrite baseline (behaviorally aligned with `0.6.3`); **see Sections 3–5 for the latest `0.9.4` results**. Both versions are compared on **identical open data slices and hyperparameters** (`order=6, max_piece_length=36, ensure_unicode=True`, `min_count=16` at 96/300 MB and `min_count=32` at 900 MB, 32-way parallelism). Reproduce with `python docs/run_benchmark.py --legacy-repo /path/to/bytepiece-0.6.3 --libs bytepiece`.

### 2.1 Training Time, Peak Memory & Compression

| Train Size (Vocab) | Version | Actual Vocab | Train Time↓ | Main-Process Peak RSS↓ | Process-Tree Peak RSS↓ | ZH B/Tok↑ | EN B/Tok↑ | Code B/Tok↑ | Mixed B/Tok↑ |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **96 MB** (50k) | `0.6.3` (legacy) | 49,972 | 75.38 s | 2,391 MB | 42,387 MB | 4.330 | 4.193 | 4.742 | 4.410 |
| | **`0.8.0` (C++ baseline)** | 49,971 | **3.60 s** | **890 MB** | **890 MB** | **4.330** | **4.193** | **4.742** | **4.410** |
| | **Improvement** | - | **20.9×** | **2.7×** | **47.6×** | Equal | Equal | Equal | Equal |
| **300 MB** (50k) | `0.6.3` (legacy) | 49,931 | 197.10 s | 3,243 MB | 88,489 MB | 4.255 | 4.392 | 4.985 | 4.523 |
| | **`0.8.0` (C++ baseline)** | 49,931 | **10.22 s** | **1,466 MB** | **1,466 MB** | **4.255** | **4.392** | **4.985** | **4.523** |
| | **Improvement** | - | **19.3×** | **2.2×** | **60.4×** | Equal | Equal | Equal | Equal |
| **900 MB** (100k, `min_count=32`) | `0.6.3` (legacy) | 99,867 | 585.18 s | 8,661 MB | 168,091 MB | 4.894 | 4.664 | 5.389 | 4.964 |
| | **`0.8.0` (C++ baseline)** | 99,867 | **29.59 s** | **3,441 MB** | **3,441 MB** | **4.894** | **4.664** | **5.389** | **4.964** |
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
- **Zero quality trade-off (in `0.8.0`)**: `0.8.0` matches `0.6.3` compression at every scale (50k vocabularies differ by at most 1 piece due to floating-point ties), with identical piece probabilities and thus identical BPB (Mixed BPB `3.0166` at 96 MB). Legacy-model encodings are likewise reproduced identically—save for rare equiprobable runs like `ppp` where a 1-ULP rounding difference flips `pp+p` vs. `p+pp` without changing probability or compression—so existing models get the full speedup without retraining (see [Section 3.4](#34-algorithm-evolution--compression-comparison-080--094) for the `0.8.1`–`0.9.4` evolution and the zero-BNLM upgrade).

---

## 3. Same-Corpus Training Comparison (96 MB Mixed Corpus, 50k Vocab, 32 Threads)

### 3.1 Training Time, Peak Memory & Compression

| Library / Algorithm | Actual Vocab | Train Time↓ | Peak RSS↓ | ZH B/Tok↑ | EN B/Tok↑ | Code B/Tok↑ | Mixed B/Tok↑ | Mixed Bit/B↓ |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **BytePiece 0.9.4 (latest, zero-BNLM)** | 50,000 | **3.12 s** | **624 MB** | 4.555 | 4.826 | 5.264 | 4.864 | **2.7277** |
| BytePiece `0.9.3` (legacy BNLM, L2R) | 50,000 | 4.89 s | 860 MB | 4.496 | 4.512 | 5.011 | 4.661 | 2.7530 |
| SP-Unigram `0.1.99` (legacy default splits) | 50,000 | 51.34 s | 3,142 MB | 4.184 | 3.931 | 2.352 | 3.266 | 3.1061 |
| SP-Unigram `0.2.3` (default) | 50,000 | 70.32 s | 1,885 MB | 4.184 | 3.932 | 2.357 | 3.269 | 3.0984 |
| SP-Unigram `0.2.3` (compression-tuned, §3.6) | 50,000 | 91.79 s | 2,417 MB | 4.505 | 4.331 | 4.473 | 4.435 | 2.8675 |
| SP-BPE `0.1.99` (legacy default splits) | 50,000 | 625.31 s | 2,356 MB | 4.267 | 4.243 | 2.470 | 3.429 | 3.1850 |
| SP-BPE `0.2.3` (default) | 50,000 | 13.27 s | 1,686 MB | 4.266 | 4.243 | 2.473 | 3.431 | 3.1758 |
| SP-BPE `0.2.3` (whitespace split, tuned) | 50,000 | 13.05 s | 2,333 MB | **4.639** | 4.382 | 4.507 | 4.507 | 2.9543 |
| SP-BPE-Raw `0.2.3` (default, no whitespace split) | 50,000 | 28.42 s | 3,579 MB | 4.187 | 4.607 | 3.786 | 4.167 | 3.0510 |
| SP-BPE-Raw `0.2.3` (no whitespace split, tuned) | 50,000 | 27.48 s | 4,775 MB | 4.614 | **4.827** | **5.280** | **4.892** | 2.8583 |
| HF `tokenizers` BPE `0.23.3` | 50,000 | 28.00 s | 2,931 MB | 4.025 | 4.075 | 3.614 | 3.893 | 3.0644 |
| HF `tokenizers` Unigram `0.23.3` | 50,000 | 44.72 s | 2,842 MB | 3.986 | 3.095 | 3.031 | 3.319 | 3.2428 |
| *Ref: tiktoken `o200k_base` `0.14.0` (200k pretrained)* | 200,019 | - | - | 3.118 | 4.301 | 4.094 | 3.762 | - |

### 3.2 Tokenization Throughput (MB/s, Single-Thread & 32-Thread Batch Across ZH/EN/Code)

| Library / Algorithm | ZH 1T↑ | ZH Long 1T↑ | EN 1T↑ | Code 1T↑ | Batch ZH/EN/Code↑ | Flat ZH/EN/Code↑ |
| :--- | ---: | ---: | ---: | ---: | :---: | :---: |
| **BytePiece (inference engine, `0.8.2` baseline / `0.9.4` vocab)** | **61.2** / 56.2 | **80.4** / 77.2 | **27.7** / 23.6 | **35.5** / 32.5 | **306.8 / 194.3 / 291.9** (`0.9.4`: 292.9 / 201.2 / 278.8) | **660.9 / 343.6 / 674.5** (`0.9.4`: 606.4 / 326.3 / 649.3) |
| SP-Unigram `0.1.99` (legacy) | 11.8 | 14.2 | 7.8 | 6.9 | 104.7 / 91.4 / 49.5 | - |
| SP-Unigram `0.2.3` (default) | 26.5 | 37.6 | 14.8 | 15.4 | 98.4 / 88.3 / 58.9 | - |
| SP-Unigram `0.2.3` (compression-tuned) | 26.9 | 35.5 | 15.3 | 13.9 | 92.7 / 80.1 / 82.5 | - |
| SP-BPE `0.1.99` (legacy) | 6.3 | 7.8 | 2.2 | 2.5 | 81.5 / 37.8 / 28.2 | - |
| SP-BPE `0.2.3` (default) | 15.0 | 17.3 | 3.7 | 4.2 | 91.9 / 54.7 / 42.1 | - |
| SP-BPE `0.2.3` (compression-tuned) | 15.3 | 16.7 | 3.8 | 3.4 | 103.7 / 58.1 / 45.1 | - |
| SP-BPE-Raw `0.2.3` (default) | 14.7 | 16.7 | 3.6 | 4.0 | 92.6 / 55.3 / 46.1 | - |
| SP-BPE-Raw `0.2.3` (compression-tuned) | 15.2 | 14.8 | 3.4 | 2.9 | 88.6 / 50.6 / 41.1 | - |
| HF `tokenizers` BPE `0.23.3` | 3.2 | 3.9 | 2.7 | 2.4 | 23.4 / 31.1 / 28.1 | - |
| HF `tokenizers` Unigram `0.23.3` | 2.1 | 3.1 | 2.1 | 1.6 | 8.9 / 6.9 / 5.2 | - |
| *Ref: tiktoken `o200k_base` `0.14.0`* | 12.8 | 14.7 | 20.7 | 19.1 | 47.0 / 79.2 / 102.6 | - |

**Key takeaways**:
- **Training efficiency**: `0.9.4` (zero-BNLM deterministic bottom-up minimum-entropy merging + Grow-and-Prune) finishes in just **3.12 s / 624 MB**—**1.57× faster** and **27% lower memory** than legacy `0.9.3` default L2R (`4.89 s / 860 MB`), **8.8× faster** at **13.1%** the memory of compression-tuned `sp_bpe_raw` (`27.48 s / 4,775 MB`, equal boundary freedom), **4.2× faster** than tuned `sp_bpe`, **9.0× faster** than HF BPE `0.23.3`, and **29.4× faster** than tuned SP-Unigram `0.2.3`.
- **Compression & BPB**: For fairness, SP `0.2.3` lists both default and compression-tuned split flags side-by-side (ablations in §3.6). On 96 MB, `0.9.4` lifts Mixed compression from `0.9.3`'s `4.661` to **`4.864`** (nearly matching greedy `SP-BPE-Raw` on EN `4.826` vs. `4.827` and Code `5.264` vs. `5.280`, while surpassing `SP-BPE-Raw` outright on 300 MB / 900 MB, see Section 4); meanwhile **`0.9.4` ranks first across the entire table on Mixed (`2.7277`), ZH (`2.9870`), EN (`2.7296`), and Code (`2.4661`) BPB** (`0.1306 bit/byte` below tuned `SP-BPE-Raw` and `0.1398 bit/byte` below tuned `SP-Unigram`). With just a 50k vocabulary, BytePiece beats the 200k `o200k_base` on Chinese (32% fewer tokens), English (11% fewer tokens), and Code (22% fewer tokens).
- **Throughput**: `0.9.4` upgrades `unigram_decode` to O(1) `best_node` backtracking for standard-length texts ($`n \le 65536`$), speeding up same-vocabulary encoding by ~**6%–9%** over `0.8.2`–`0.9.3`. Because `0.9.4`'s vocabulary has ~9% longer average pieces than `0.8.2` (slightly more Trie steps per byte, see §6.1), its own-vocabulary throughput still reaches **56.2 / 23.6 / 32.5 MB/s** single-threaded (**77.2 MB/s** on long ZH docs) and **606 / 326 / 649 MB/s** on zero-copy `Flat`—still **2.1×** SP-Unigram `0.2.3` and **4.4×** `tiktoken 0.14.0` on single-thread ZH. Every model passes NFC lossless reconstruction checks on 200 samples per domain.

### 3.3 Randomized Tokenization (Subword Regularization) Comparison

Randomized modes differ fundamentally across libraries: **tiktoken** has no randomized mode; **SP-BPE / HF-BPE** only support BPE-Dropout (randomly dropping merges rather than sampling from the segmentation posterior); **SP-Unigram / HF-Unigram** and **BytePiece** sample according to $`P(w) \propto \exp(\alpha S(w))`$. Throughput and same-seed reproducibility on the 96 MB / 50k models (`alpha=0.2`, `dropout=0.1` for BPE):

| Library / Randomized Mode | 1T ZH / EN / Code↑ | 32-Thread Batch ZH / EN / Code↑ | 1T Same-Seed Reproducible | 32T Same-Seed Reproducible | 1T == 32T |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **BytePiece perfect sampling (`alpha=0.2`, `0.8.2` / `0.9.4` vocab)** | **31.3 / 10.4 / 10.0** (`0.9.4`: 31.3 / **11.1 / 11.0**) | **216.8 / 94.0 / 97.7** (`0.9.4`: 216.0 / **101.6 / 109.8**; Flat **478.0 / 218.5 / 211.1**) | **Yes** | **Yes** | **Token-identical** |
| SP-Unigram `0.2.3` full lattice (`nbest=-1`) | 5.0 / 2.4 / 2.2 | 64.5 / 36.3 / 26.5 | Yes | **No** | **No** |
| SP-Unigram `0.2.3` Top-k (`nbest=64`) | 1.0 / 0.6 / 0.7 | 18.8 / 18.8 / 15.2 | Yes | **No** | **No** |
| HF-Unigram `0.23.3` (`nbest=0`) | 1.1 / 0.9 / 0.9 | 19.7 / 17.0 / 14.9 | No seed API | **No** | **No** |
| SP-BPE `0.2.3` (`dropout=0.1`) | 13.1 / 3.4 / 3.4 | 112.5 / 59.5 / 35.1 | Yes | **No** | **No** |
| HF-BPE `0.23.3` (`dropout=0.1`) | 3.0 / 2.2 / 2.1 | 33.6 / 29.1 / 29.0 | No seed API | **No** | **No** |
| tiktoken `0.14.0` | Unsupported | Unsupported | - | - | - |

We also verified **distributional exactness** on an identical toy vocabulary and log-probabilities: a 10-byte string admitting **251** valid segmentations, comparing 100,000 samples per engine against the exact Boltzmann distribution via Total Variation Distance (TVD) and KL divergence:
- **BytePiece perfect sampling**: Covers all **251/251** segmentations at $`\alpha = 0, 0.2, 1.0`$, with TVD **0.015–0.019** and KL **≈ 0.0011**—right at the Monte Carlo noise floor for $`N=10^5`$ samples ($`\mathbb{E}[\mathrm{KL}] \approx (K-1)/(2N) = 0.00125`$). With full-segment exact decoding (since `0.8.2`), sampling **strictly follows the full-length Boltzmann distribution** on any realistic input (up to 1 GB, with no window-conditioning approximation). Single-thread speed is **4.3–6.3×** SP's full-lattice sampler, 32-thread zero-copy is **6.0–8.0×**, and per-document seed derivation makes batch sampling **strictly reproducible across thread counts**.
- **SP-Unigram `0.2.3`**: `nbest=-1` is also exact (KL ≈ 0.0013), but multi-threaded OpenMP sampling **cannot be reproduced** even with `set_random_generator_seed`. Truncated `nbest=16` covers only 16/251 segmentations (KL **0.98–2.75**), while `nbest=64` frequently logs `NBest search exceeded max shrink count` on long inputs and **silently falls back to deterministic Viterbi**, making it the slowest option.
- **HF-Unigram `0.23.3`**: Requires an `unk_token` to sample without errors. `nbest_size=0` (supposedly full lattice) actually samples from only **16** candidates (identical to `nbest=16`, TVD **0.63–0.90**), and `alpha=0` collapses to a **single deterministic segmentation** (TVD **0.996**).

---

### 3.4 Algorithm Evolution & Compression Comparison (`0.8.0` → `0.9.4`)

On top of the C++17 engine baseline (`0.8.0`), `0.8.1` through `0.9.4` span eight algorithmic iterations:
1. **`0.8.1` fixes `ensure_unicode` rare-character dead paths**: Previously, combining `ensure_unicode=True` with `min_count` pruning created all-$`-\infty`$ dead ends inside low-frequency multi-byte characters, degrading the rest of the line into single-byte fallback. `0.8.1` replaces missing N-gram scores with a finite $`-1000`$ penalty, preserving character boundaries with no dead paths.
2. **`0.8.2` removes hard newline boundaries**: `\n` participates as an ordinary byte so cross-line structures like `:\n    ` merge naturally; training adopts 8 KB survivor-coalescing windows, and inference upgrades to full-segment exact decoding via a score ring buffer and 1-byte length backpointers.
3. **`0.8.3` exact deletion-NLL truncation**: Instead of cutting by raw frequency in one shot beyond `max_vocab_size`, pieces are ranked by the **exact global NLL increase $`\Delta\mathrm{NLL}(w)`$ caused by deleting them**, truncated over 4 geometric rounds with per-round count redistribution, directly targeting minimal `BPB`.
4. **`0.9.0` explicit boundary calibration (BOW/EOW Calibration)**: Refines classic BNLM's zero transition scores $`T_{u,v}`$ and unconditional token-start emission $`E(i,0)`$—an intermediate pruned vocabulary analytically yields hierarchical suffix-backoff end-of-word probabilities $`q(h)`$ and token-initial probabilities $`p_{\text{bow}}(c)`$, followed by one re-segmentation pass for a cleaner candidate pool.
5. **`0.9.1` unified halving pruning**: Merges `0.8.3`'s single `min_count` cutoff and 4-round geometric NLL schedule into one halving trajectory—while candidates exceed $`4K_{\max}`$, halve by current count with redistribution; within $`4K_{\max}`$, apply the `min_count` floor and deduplication, then halve by $`\Delta\mathrm{NLL}(w)`$ down to $`K`$, letting frequently split words accumulate counts before competing to further lower BPB.
6. **`0.9.2` adaptive BNLM threshold & cutoff-free pruning**: `min_count='auto'` sets the N-gram threshold via the parameter-free square-root law $`\mathrm{round}(\max(2, \sqrt{N_0/K}))`$, and once candidates reach $`4K_{\max}`$ the `min_count` floor is **removed entirely**, proceeding directly to deduplication and $`\Delta\mathrm{NLL}`$ refinement—eliminating manual tuning while further cutting training time and memory.
7. **`0.9.3` bidirectional BNLM pre-segmentation with deferred fusion**: Adds `direction='r2l' | 'bi-am' | 'bi-gm'`, combining mirrored forward/backward scans with symmetric fusion after independent coarse deduplication to eliminate unidirectional scan bias; default `'l2r'` remains bit-identical to `0.9.2` (see the four-mode ablation at the end of this section).
8. **`0.9.4` zero-BNLM deterministic bottom-up minimum-entropy merging + Grow-and-Prune**: Retires the legacy BNLM engine and grows directly from the 256 raw bytes along an unclamped $`1.5\times`$ geometric schedule over ~12–15 full-document exact single-pass Viterbi rounds, trimming and exporting at the first milestone with $`|V| \ge 1.5K`$ (bit-identical to standalone single-tier training; see [algorithm_en.md](algorithm_en.md) Section 3)—surpassing `0.9.3` on speed, peak memory, compression, and BPB simultaneously while overtaking tuned `SP-BPE-Raw` on 300 MB / 900 MB compression.

Compression and BPB across versions on the same open slices under identical settings (`ensure_unicode=True`, 32 threads; `0.9.1` and earlier use fixed `min_count=16/32`, `0.9.2`/`0.9.3` use default `'auto'`, and `0.9.4` needs no `min_count`/`direction` hyperparameters; last column is Mixed `Bit/B` across the three heldout domains):

| Training Corpus (Settings) | Version | Actual Vocab | Train Time | ZH B/Tok↑ | EN B/Tok↑ | Code B/Tok↑ | Mixed B/Tok↑ | Bit/B↓ |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Open 96 MB** (50k) | `0.8.0` | 49,971 | 3.60 s | 4.330 | 4.193 | 4.742 | 4.410 | 3.0166 |
| | `0.8.1` | 49,970 | 3.77 s | 4.360 | 4.193 | 4.731 | 4.417 | 2.9923 |
| | `0.8.2` | 49,982 | 3.77 s | 4.398 | 4.225 | 4.820 | 4.467 | 2.9798 |
| | `0.8.3` | 50,000 | 3.14 s | 4.359 | 4.106 | 4.667 | 4.365 | 2.9629 |
| | `0.9.0` | 50,000 | 6.66 s | 4.512 | 4.493 | 4.897 | 4.627 | 2.7987 |
| | `0.9.1` | 50,000 | 8.39 s | 4.456 | 4.472 | 4.881 | 4.595 | 2.7493 |
| | `0.9.2` / `0.9.3` (L2R) | 50,000 | 4.89 s | 4.496 | 4.512 | 5.011 | 4.661 | 2.7530 |
| | **`0.9.4` (zero-BNLM)** | **50,000** | **3.12 s** | **4.555** | **4.826** | **5.264** | **4.864** | **2.7277** |
| **Open 300 MB** (50k) | `0.8.0` | 49,931 | 10.22 s | 4.255 | 4.392 | 4.985 | 4.523 | 2.9646 |
| | `0.8.1` | 49,930 | 10.36 s | 4.285 | 4.391 | 4.980 | 4.532 | 2.9543 |
| | `0.8.2` | 49,947 | 8.20 s | 4.351 | 4.434 | 5.148 | 4.618 | 2.9311 |
| | `0.8.3` | 50,000 | 7.36 s | 4.404 | 4.280 | 4.922 | 4.519 | 2.8943 |
| | `0.9.0` | 50,000 | 16.05 s | 4.463 | 4.497 | 5.071 | 4.661 | 2.7657 |
| | `0.9.1` | 50,000 | 19.49 s | 4.471 | 4.486 | 5.018 | 4.645 | 2.7270 |
| | `0.9.2` / `0.9.3` (L2R) | 50,000 | 12.59 s | 4.496 | 4.492 | 5.030 | 4.659 | 2.7279 |
| | **`0.9.4` (zero-BNLM)** | **50,000** | **6.86 s** | **4.565** | **4.894** | **5.385** | **4.925** | **2.7074** |
| **Open 900 MB** (100k) | `0.8.0` | 99,867 | 29.59 s | 4.894 | 4.664 | 5.389 | 4.964 | 2.8246 |
| | `0.8.1` | 99,870 | 30.32 s | 4.903 | 4.666 | 5.385 | 4.967 | 2.8179 |
| | `0.8.2` | 99,939 | 24.36 s | 4.962 | 4.681 | 5.479 | 5.019 | 2.8069 |
| | `0.8.3` | 100,000 | 22.45 s | 4.921 | 4.579 | 5.324 | 4.923 | 2.7904 |
| | `0.9.0` | 100,000 | 42.44 s | 5.016 | 5.095 | 5.694 | 5.251 | 2.6254 |
| | `0.9.1` | 100,000 | 55.19 s | 5.014 | 5.163 | 5.702 | 5.276 | 2.5634 |
| | `0.9.2` / `0.9.3` (L2R) | 100,000 | 39.99 s | 5.050 | 5.122 | 5.701 | 5.276 | 2.5615 |
| | **`0.9.4` (zero-BNLM)** | **100,000** | **24.27 s** | **5.140** | **5.528** | **6.057** | **5.550** | **2.5407** |

**Key takeaways**:
- **`0.9.4` surpasses even bidirectional `0.9.3` on all four axes**: Cumulative Mixed BPB reduction over `0.8.0` reaches **9.57% / 8.68% / 10.05%** across 96 / 300 / 900 MB; compared to `0.9.3` `bi-am` (`2.7369 / 2.7137 / 2.5534`), `0.9.4` lowers BPB further while lifting Mixed `B/Tok` by **+4.9% / +6.1% / +5.7%** and speeding up training by **3.7–4.2×**. On **10 GB**, single-run 4-tier export (`200k / 150k / 100k / 50k`, 64 threads) takes just **213.9 s / 6.19 GB peak RSS**, with every tier 100% bit-identical to standalone training (`4.927 / 2.7223` at 50k and `6.191 / 2.4268` at 200k).
- **Consistent evolution across all three open scales**: `0.8.1`'s dead-path fix and `0.8.2`'s cross-line merging lift uniform compression (96 MB Mixed `B/Tok` **4.410 → 4.467**, 300 MB **4.523 → 4.618**), while `0.8.3`'s exact deletion NLL, `0.9.0`'s boundary calibration, and `0.9.1`'s unified halving pruning steadily lower cross-entropy.
- **`0.9.0` improves candidate generation; `0.9.1` pushes BPB lower**: `0.9.0` boosts both `B/Tok` and `BPB` at the candidate-generation source; `0.9.1`'s unified halving pruning lowers Mixed BPB by a further **1.77% / 1.40% / 2.36%** on 96 MB / 300 MB / 900 MB at **~16%–25%** extra back-to-back streaming training time.
- **`0.9.2` removes tuning, speeds up training, and lifts `B/Tok`**: Versus `0.9.1`, `0.9.2` cuts training time by **33% / 35% / 28%** and peak memory by **11% / 24% / 15%** across the three scales; Mixed `B/Tok` improves across the board (**4.595 → 4.661**, **4.645 → 4.659**, 5.276 unchanged), and 900 MB Mixed BPB drops further to **2.5615** (96 / 300 MB shift by just +0.13% / +0.03%, still lowest in the table). Cumulative Mixed BPB reduction since `0.8.0` reaches **8.74%** at 96 MB (`3.0166 → 2.7530`) and **9.31%** at 900 MB (`2.8246 → 2.5615`).
- **`0.9.3` bidirectional pre-segmentation further removes scan bias**: Default L2R is bit-identical to `0.9.2`; with `'bi-am'`, Mixed BPB at 96 / 300 / 900 MB drops further to **2.7369 / 2.7137 / 2.5534** (cumulative reductions of **9.27% / 8.46% / 9.60%** over `0.8.0`; see the bidirectional ablation at the end of this section).
- **Disabling `ensure_unicode` still introduces fragments**: In `0.8.2` measurements, turning it off adds ~1,000–1,700 broken UTF-8 byte fragments that waste slots, so keeping the default `True` is recommended.

#### Non-Wikipedia Single-Domain Comparison Across Engines & Versions (32 MB / 300 MB, 50k Vocab)

On repetitive single-domain corpora, legacy classic BNLM (`0.8.3`) suffered from phrase gluing and under-filled vocabularies; `0.9.0` filled all 50k slots via BOW/EOW boundary calibration, yet small single-domain BPB still trailed fairly tuned SP-Unigram. **`0.9.4` (zero-BNLM) flips the table completely across all six login-free 32 MB single-domain datasets—sweeping 6–0 on BPB against fairly tuned SP-Unigram / SP-BPE / SP-BPE-Raw and overtaking `SP-BPE-Raw` on Contest Code compression as well** (32 threads, 4 MB heldout each; SP uses the compression-friendly flags + whitespace suffix from Section 3.6):

| Domain (Dataset) | `0.8.3` B/Tok / Bit/B (vocab) | `0.9.0` B/Tok / Bit/B | SP-Unigram B/Tok / Bit/B | SP-BPE-Raw B/Tok / Bit/B | **`0.9.4` B/Tok / Bit/B (Time)** |
| :--- | ---: | ---: | ---: | ---: | ---: |
| ZH synthetic (`chinese-cosmopedia`) | 5.463 / 2.2194 (35k) | 6.225 / 2.0629 | 6.433 / 2.0347 | **6.754** / 2.0469 | 6.542 / **2.0022** (1.19s) |
| EN web (`fineweb-edu`) | 4.243 / 2.7272 (28k) | 5.283 / 2.3526 | 5.073 / 2.3303 | **5.922** / 2.3597 | 5.845 / **2.2359** (2.24s) |
| Contest code (`code_contests`) | 5.211 / 2.1540 (18k) | 6.545 / 1.8434 | 4.654 / 2.2117 | 7.836 / 1.7450 | **7.912** / **1.5920** (1.34s) |
| Math (`finemath`) | 3.760 / 3.3101 (50k) | 4.496 / 2.7536 | 5.097 / 2.4020 | **5.681** / 2.4047 | 5.105 / **2.3356** (2.71s) |
| JA web (`fineweb-2 jpn`) | 5.533 / 2.1812 (40k) | 6.356 / 1.9858 | 6.769 / 1.9256 | **6.950** / 1.9849 | 6.750 / **1.9133** (1.53s) |
| RU web (`fineweb-2 rus`) | 5.666 / 2.0288 (19k) | 7.507 / 1.7544 | 8.065 / 1.5566 | **8.754** / 1.5972 | 8.587 / **1.5034** (4.84s) |

- **6–0 single-domain sweep**: Under legacy BNLM, `0.9.0` trailed SP-Unigram on small 32 MB single-domain BPB. Free from N-gram cutoff artifacts and growing directly from the 256 raw bytes by exact $`\Delta\mathrm{NLL}_{\text{merge}}`$, **`0.9.4` beats fairly tuned SP-Unigram and SP-BPE-Raw on BPB across all six domains** (`-0.094` on EN web, `-0.066` on Math, `-0.053` on RU web, and `-0.153 bit/byte` on Contest Code while also beating `SP-BPE-Raw` on compression `7.912 > 7.836`), finishing each domain in just **1.2–4.8 s** with zero tuning.
- **300 MB single-domain scaling (32 MB heldout + 300 MB train each, 50k)**: Scaling 10× to 300 MB, **`0.9.4` finishes in 5.3–13.8 s** across the five non-code domains—ZH synthetic (**`6.780 / 1.9492`**, 5.28s), EN web (**`5.893`** / `2.2349`, 8.49s), JA web (**`6.740 / 1.9268`**, 5.58s), RU web (**`8.673 / 1.4923`**, 13.77s), and Math (**`4.676 / 2.6300`**, 8.80s). Versus the previous strongest `0.9.3` bidirectional `bi-am` (archived below), `0.9.4` lifts compression by **+2.7%–+11.8%** across all five domains and sets new BPB lows on ZH/JA/RU/Math (`-4.5%` on RU web; EN web BPB is essentially tied while `B/Tok` jumps +4.8%).

> **Note**: The three subsections below (no-calibration, `min_count='auto'`, and bidirectional fusion ablations) are **archived historical ablations for the retired `0.9.0`–`0.9.3` BNLM pipeline**. The current `0.9.4` zero-BNLM engine removes all of those hyperparameters while outperforming them across all four metrics.

#### Ablation Without Boundary Calibration (`--no-boundary-calibration`)

With calibration disabled, `0.9.0` is bit-identical to `0.8.3` (classic two-pass BNLM + single `min_count` cutoff + 4-round geometric NLL pruning), isolating the standalone contribution of **unified halving pruning** (32 threads, streaming training):

| Mixed Corpus (Vocab, `min_count`) | Version | Train Time | Peak RSS | ZH / EN / Code B/Tok | Mixed B/Tok↑ | Mixed Bit/B↓ |
| :--- | :--- | ---: | ---: | :---: | ---: | ---: |
| **96 MB** (50k, 16) | `0.9.0` | 4.32 s | 949 MiB | 4.359 / 4.106 / 4.667 | 4.365 | 2.9629 |
| | **`0.9.1`** | 4.11 s | 948 MiB | 4.373 / 4.483 / 4.886 | **4.571 (+4.70%)** | **2.7867 (-5.95%)** |
| **300 MB** (50k, 16) | `0.9.0` | 9.19 s | 1,496 MiB | 4.404 / 4.280 / 4.922 | 4.519 | 2.8943 |
| | **`0.9.1`** | 10.40 s | 1,550 MiB | 4.413 / 4.548 / 5.052 | **4.655 (+3.02%)** | **2.7592 (-4.67%)** |
| **900 MB** (100k, 32) | `0.9.0` | 24.48 s | 3,746 MiB | 4.920 / 4.579 / 5.324 | 4.923 | 2.7904 |
| | **`0.9.1`** | 29.79 s | 3,765 MiB | 4.941 / 5.169 / 5.689 | **5.248 (+6.61%)** | **2.5963 (-6.96%)** |

Single-domain corpora (300 MB train / 32 MB heldout, 50k, `min_count=16`; Code is 3.65 GB with `min_count=32`):

| Domain | `0.9.0` B/Tok / Bit/B (vocab) | **`0.9.1` B/Tok / Bit/B (vocab)** | Δ B/Tok / Δ BPB |
| :--- | ---: | ---: | ---: |
| ZH synthetic | 5.895 / 2.1119 (50,000) | **6.552 / 1.9889** (50,000) | **+11.1% / -5.83%** |
| EN web | 4.671 / 2.6128 (45,979) | **5.578 / 2.3096** (**50,000**) | **+19.4% / -11.60%** |
| JA web | 6.023 / 2.0665 (50,000) | **6.541 / 1.9514** (50,000) | **+8.6% / -5.57%** |
| RU web | 6.319 / 1.9184 (33,683) | **7.864 / 1.6699** (**50,000**) | **+24.4% / -12.96%** |
| Math | 4.343 / 2.8441 (50,000) | **4.394 / 2.6856** (50,000) | **+1.2% / -5.57%** |
| Code (3.65 GB) | 5.702 / 2.2067 (50,000) | **5.736 / 2.1134** (50,000) | **+0.6% / -4.23%** |

- **Both metrics improve across all nine settings**: Without calibration, `B/Tok` rises and `BPB` falls everywhere (EN and RU web fill all 50k slots even without calibration), with none of the small uniform-`B/Tok` trade-offs seen at 96 / 300 MB under calibration.
- **Why gains are larger without calibration**: Classic two-pass BNLM cuts only at N-gram count cliffs, so frequent words are more often split into sub-threshold fragments and killed by the old single `min_count` cutoff; halving redistribution directly fixes this underestimated frequency (900 MB EN `B/Tok` `4.579 → 5.169`, +12.9%). Boundary calibration already cleans up the candidate pool in Pass 3, so the two mechanisms partially overlap and yield the best combined result.
- **Two-pass `0.9.1` beats three-pass `0.9.0` on BPB**: Without calibration, `0.9.1` achieves lower Mixed BPB (`2.7867 / 2.7592 / 2.5963`) than calibrated `0.9.0` (`2.7987 / 2.7657 / 2.6254`) while skipping one corpus pass and training **~35%–40% faster**.

#### Adaptive Count Threshold (`min_count='auto'`)

The old default `min_count=2` retains too many accidental cross-boundary N-grams on large corpora, gluing spurious fragments. `0.9.2` restricted `min_count` to **BNLM N-gram pruning only** (candidate pruning runs wasted-piece elimination at $`4K`$ with no hard count cutoff) and derived its value from the parameter-free square-root law $`m = \mathrm{round}(\max(2, \sqrt{N_0/K}))`$ (parentheses show $`m`$; 32 threads, heldout `Bit/B`):

| Corpus (Target Vocab) | Small-Threshold Baseline Bit/B↓* | Reference Grid Optimum Bit/B (`m`)* | **`auto` Bit/B↓ (auto $`m`$)** |
| :--- | ---: | ---: | ---: |
| Mixed 96 MB (50k) | 2.7986 | **2.7480** (24) | 2.7530 (44) |
| Mixed 96 MB (100k) | 2.6922 | **2.6197** (25, new) | 2.6219 (31) |
| Mixed 300 MB (50k) | 2.7551 | **2.7239** (24) | 2.7280 (77) |
| Mixed 300 MB (100k) | 2.6305 | **2.5823** (24) | 2.5878 (55) |
| Mixed 900 MB (50k) | 2.7412 | **2.7019** (128) | 2.7078 (134) |
| Mixed 900 MB (100k) | 2.5979 | 2.5574 (64) | **2.5615** (95) |
| ZH synthetic 300 MB (50k) | 1.9804 | 1.9590 (64) | **1.9568** (77) |
| EN web 300 MB (50k) | 2.2453 | **2.2173** (48) | 2.2247 (77) |
| JA web 300 MB (50k)† | 1.9480 | **1.9428** (32) | 1.9458 (77) |
| RU web 300 MB (50k)† | 1.5893 | **1.5709** (78, new) | **1.5709** (78) |
| Math 300 MB (50k)† | 2.6539 | **2.6448** (48) | 2.6478 (77) |
| Code 3.65 GB (50k) | 2.1016 | **2.0815** (270, new) | **2.0815** (270) |

*Except for entries marked "new", the first two columns come from `0.9.1` wide-grid scans sharing one `m` across BNLM and pruning (mathematically equivalent at `m=2`; † starts at `m=4` for JA/RU/Math). The `auto` column is measured on `0.9.2`.*

On **200k vocabularies**, the parameter-free square-root law likewise sits right inside the sweet basin without any piecewise guards: at 96 MB (200k), `auto` picks `22` for `2.5363` (neighboring `10 / 14 / 18` yield `2.5404 / 2.5363 / 2.5326`); at 900 MB (200k), `auto` picks `67` for `2.4456` (neighboring `54 / 72 / 90` yield `2.4440 / 2.4463 / 2.4487`).

On a **10 GB mixed validation run** (exporting all four tiers from a single 200k-calibrated run, 24 MB NFC-normalized heldout; fixed-`m` rows measured on `0.9.1`, `auto` row measured on `0.9.2`; see Section 3.5 for `0.9.4`):

| Configuration | 50k Bit/B↓ | 100k Bit/B↓ | 150k Bit/B↓ | 200k Bit/B↓ | Peak RSS |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `m=2` (old default) | 2.7398 | 2.5798 | 2.5070 | 2.4619 | 35,761 MiB |
| `m=32` | 2.7304 | 2.5705 | 2.4940 | 2.4479 | 39,894 MiB |
| `m=64` | 2.7307 | 2.5682 | 2.4926 | 2.4463 | 38,602 MiB |
| **`auto` (222)** | **2.7264** | **2.5633** | **2.4881** | **2.4414** | 34,409 MiB |
| `m=384` | **2.7264** | 2.5638 | 2.4884 | 2.4424 | **30,703 MiB** |

- **Wide sweet spot shifting sublinearly with scale**: With zero fitted constants in $`\sqrt{N_0/K}`$, `auto` **beats or ties the reference optimum on 4 of the 12 tasks** and stays within **0.34%** on the remaining eight. Across all 14 exact runs (including the two 200k tasks), mean regret relative to each task's best sampled $`m`$ on the new engine is just **0.040%** (max **0.144%**), with substantial gains over the old default `m=2` everywhere.
- **10 GB held-out validation improves both metrics at all tiers**: `auto` picks `222`, lowering BPB by **0.49%–0.83%** over `m=2` and **0.15%–0.28%** over `m=32`, while raising `B/Tok` at every tier (e.g. 50k `4.6037 → 4.6176`, 200k `5.8468 → 5.8538`) and skipping the extra prune-stage cutoff pass.
- **Robust across orders and without calibration**: On the 300 MB mix (50k), `order=4/5/6/7` reduces BPB over `m=2` by **1.64% / 1.77% / 0.98% / 1.02%**, respectively. Without boundary calibration, the empirical sweet spots at 300 MB (50k) and 900 MB (100k) lie at `m=64` (`2.7419`) and `m=64~96` (`2.5856`), with `auto`'s `77` and `95` sitting squarely inside the sweet basin.

#### Bidirectional Pre-Segmentation & Fusion Ablation (L2R / R2L / BI-AM / BI-GM, v0.9.3)

v0.9.3 offered four `direction` modes primarily to **eliminate unidirectional scan bias**: sharing the Pass 1 N-gram table, L2R and R2L **independently** completed pre-segmentation, coarse count-halving to $`4K_{\max}`$, and deduplication, then symmetrically fused counts into $`\Delta\mathrm{NLL}`$ refinement (5 corpus passes, zero new hyperparameters). Historical archive measured on `0.9.3` at 32 threads with default `min_count='auto'`:

| Mixed Corpus (Vocab) | `direction` | Train Time | Peak RSS | ZH / EN / Code B/Tok | Mixed B/Tok↑ | Mixed Bit/B↓ |
| :--- | :--- | ---: | ---: | :---: | ---: | ---: |
| **96 MB** (50k) | `'l2r'` (L2R, default) | **6.46 s** | 940 MiB | 4.496 / **4.512** / **5.011** | **4.661** | 2.7530 |
| | `'r2l'` (R2L) | 6.63 s | **878 MiB** | 4.538 / 4.502 / 4.968 | 4.660 | 2.7434 (-0.35%) |
| | **`'bi-am'` (BI-AM)** | 11.71 s | 944 MiB | 4.548 / 4.458 / 4.935 | 4.638 | **2.7369 (-0.58%)** |
| | **`'bi-gm'` (BI-GM)** | 11.98 s | 919 MiB | **4.568** / 4.454 / 4.945 | **4.646** (best bidir) | **2.7501 (-0.11%)** |
| **300 MB** (50k) | `'l2r'` (L2R, default) | **15.55 s** | 1,459 MiB | 4.496 / **4.492** / **5.030** | **4.659** | 2.7279 |
| | `'r2l'` (R2L) | 15.84 s | 1,474 MiB | 4.521 / 4.469 / 5.010 | 4.654 | 2.7198 (-0.30%) |
| | **`'bi-am'` (BI-AM)** | 28.47 s | **1,427 MiB** | 4.540 / 4.428 / 4.993 | 4.641 | **2.7137 (-0.52%)** |
| | **`'bi-gm'` (BI-GM)** | 28.94 s | 1,452 MiB | **4.569** / 4.429 / 4.978 | **4.647** (best bidir) | **2.7265 (-0.05%)** |
| **900 MB** (100k) | `'l2r'` (L2R, default) | **48.44 s** | **2,611 MiB** | 5.050 / **5.122** / **5.701** | **5.276** | 2.5615 |
| | `'r2l'` (R2L) | 48.45 s | 2,610 MiB | 5.050 / 5.105 / 5.676 | 5.262 | 2.5596 (-0.07%) |
| | **`'bi-am'` (BI-AM)** | 90.22 s | 2,920 MiB | 5.072 / 5.057 / 5.665 | 5.250 | **2.5534 (-0.32%)** |
| | **`'bi-gm'` (BI-GM)** | 89.17 s | 2,904 MiB | **5.108** / 5.029 / 5.619 | 5.239 | 2.5721 (+0.41%) |

300 MB single-domain corpora (50k, `min_count='auto'`, 32 MB heldout each):

| Domain | L2R B/Tok / Bit/B | R2L B/Tok / Bit/B | BI-AM B/Tok / Bit/B | BI-GM B/Tok / Bit/B |
| :--- | ---: | ---: | ---: | ---: |
| ZH Cosmopedia | **6.6664** / 1.9568 | 6.6332 / 1.9569 | 6.6040 / **1.9548 (-0.10%)** | 6.6226 / 1.9579 (+0.06%) |
| EN Web | **5.6251** / **2.2247** | 5.5825 / 2.2373 | 5.5652 / 2.2283 (+0.16%) | 5.5064 / 2.2528 (+1.26%) |
| JA Web | **6.5241** / 1.9457 | 6.4961 / 1.9442 | 6.5049 / **1.9397 (-0.31%)** | 6.4641 / 1.9500 (+0.22%) |
| RU Web | **7.9425** / **1.5709** | 7.7364 / 1.5748 | **7.7592** / **1.5633 (-0.48%)** | 7.7023 / 1.5931 (+1.41%) |
| Math | **4.4634** / 2.6478 | 4.3449 / 2.6536 | 4.3624 / **2.6448 (-0.11%)** | 4.3620 / 2.6671 (+0.73%) |

- **BI-AM: lowest mixed BPB at every scale, beating L2R on all three domain splits**: Mixed BPB drops **0.32%–0.58%** across the three tiers, and **ZH, EN, and Code BPB all improve over L2R simultaneously** at every tier (e.g., 900 MB `2.7830 / 2.5751 / 2.3018` vs. `2.7959 / 2.5778 / 2.3104`); 7 of 8 tasks achieve lower BPB (only EN Web single-domain rises `+0.16%`).
- **BI-GM: strongest on unspaced Chinese Wikipedia, at the cost of space-delimited domains**: Across all three mixed tiers, the **ZH split** gains **+1.14% to +1.62%** `B/Tok` and **-1.44% to -2.14%** `BPB`, with the highest overall `B/Tok` among bidirectional modes and lower 96 / 300 MB mixed BPB than L2R. However, on the 900 MB mix and EN/RU/Math single domains, the $`\sqrt{C}`$ discount on single-sided evidence penalizes genuine words in cleanly delimited text, raising BPB by **0.2%–1.4%**.
- **Deferred fusion slashes memory and removes coarse-ranking bias**: Compared to summing raw noisy pools (early fusion), independent coarse deduplication before fusion cuts 900 MB bidirectional peak RSS from **5,095 MiB to 2,920 MiB** (just 12% above L2R, and below L2R at 300 MB), lowers mixed BPB from `2.5557` to `2.5534`, and eliminates double-counted short subwords and over-long cross-boundary templates. Pure geometric hard intersection ($`\alpha=0`$, early or late) vetoes complementary long words and degrades 96 MB mixed BPB to `2.79+`, leaving BI-AM and BI-GM as the two sweet spots.
- **Cost & default**: Bidirectional modes take **1.8–1.9×** unidirectional training time, producing the exact same model structure as unidirectional modes with no change to inference speed or sampling. v0.9.3 keeps **`'l2r'` as the default** (bit-identical to `0.9.2`); choose `'bi-am'` for the lowest mixed-corpus `BPB`, or `'bi-gm'` for Chinese-dominant corpora prioritizing both compression and `BPB`.

### 3.5 Cross-Entropy (BPB), Compression & Vocabulary Scaling

While compression assigns a unit cost to every token, BPB charges each token by its log-probability $`-\log_2 p(w_i)`$ (fitted from training-split token frequencies for BPE). Heldout BPB (`Bit/B`) and compression (`B/Tok`) across 50k models trained on the 96 MB open mix:

| Model | ZH Bit/B↓ | EN Bit/B↓ | Code Bit/B↓ | Mixed Bit/B↓ | Mixed B/Tok↑ |
| :--- | ---: | ---: | ---: | ---: | ---: |
| BytePiece `0.8.0` | 3.2068 | 3.0875 | 2.7552 | 3.0166 | 4.410 |
| BytePiece `0.8.1` | 3.1754 | 3.0642 | 2.7369 | 2.9923 | 4.417 |
| BytePiece `0.8.2` | 3.1767 | 3.0561 | 2.7062 | 2.9798 | 4.467 |
| BytePiece `0.8.3` | 3.1424 | 3.0487 | 2.6974 | 2.9629 | 4.365 |
| BytePiece `0.9.0` | 3.0024 | 2.8232 | 2.5700 | 2.7987 | 4.627 |
| BytePiece `0.9.2` / `0.9.3` (legacy BNLM, L2R) | 3.0064 | 2.7631 | 2.4890 | 2.7530 | 4.661 |
| **BytePiece `0.9.4` (latest, zero-BNLM)** | **2.9870** | **2.7296** | **2.4661** | **2.7277** | 4.864 |
| SP-Unigram `0.1.99` (default splits) | 3.1908 | 2.9351 | 3.1922 | 3.1061 | 3.266 |
| SP-Unigram `0.2.3` (default) | 3.1963 | 2.9360 | 3.1627 | 3.0984 | 3.269 |
| SP-Unigram `0.2.3` (compression-tuned) | 3.0385 | 2.8513 | 2.7125 | 2.8675 | 4.435 |
| HF Unigram `0.23.3` | 3.2312 | 3.3276 | 3.1696 | 3.2428 | 3.319 |
| SP-BPE `0.1.99` (default splits, freq-fitted) | 3.2281 | 2.9926 | 3.3341 | 3.1850 | 3.429 |
| SP-BPE `0.2.3` (default, freq-fitted) | 3.2277 | 2.9918 | 3.3080 | 3.1758 | 3.431 |
| SP-BPE `0.2.3` (compression-tuned, freq-fitted) | 3.0595 | 2.9592 | 2.8440 | 2.9543 | 4.507 |
| SP-BPE-Raw `0.2.3` (default, freq-fitted) | 3.1965 | 2.9200 | 3.0364 | 3.0510 | 4.167 |
| SP-BPE-Raw `0.2.3` (compression-tuned, freq-fitted) | 3.0344 | 2.8995 | 2.6406 | 2.8583 | **4.892** |
| HF BPE `0.23.3` (freq-fitted) | 3.2219 | 2.9451 | 3.0260 | 3.0644 | 3.893 |

We further evaluate single-run multi-tier export (`[200k, 150k, 100k, 50k]`) on a **10 GB open mix** (2.62 GB full ZH Wikipedia + 3.65 GB EN Wikipedia + 3.65 GB permissive GitHub Python, evaluated on the same 24 MB heldout sets):

| Version (10 GB single-run 4-tier export) | Train Time / Peak RSS | 50k Bit/B↓ (B/Tok↑) | 100k Bit/B↓ (B/Tok↑) | 150k Bit/B↓ (B/Tok↑) | 200k Bit/B↓ (B/Tok↑) |
| :--- | :---: | ---: | ---: | ---: | ---: |
| `0.8.3` (legacy BNLM) | - | 2.8103 (4.591) | 2.7078 (5.119) | 2.6647 (5.394) | 2.6428 (5.558) |
| `0.9.0` (`m=32`, 32T) | 376.4 s / ~38 GB | 2.7458 (4.602) | 2.6020 (5.205) | 2.5371 (5.549) | 2.4954 (5.837) |
| `0.9.1` (`m=32`, 32T) | 527.4 s / 39.0 GB | 2.7304 (4.611) | 2.5705 (5.222) | 2.4940 (5.577) | 2.4479 (5.838) |
| `0.9.2` (`auto=222`, 32T) | - / 33.6 GB | 2.7264 (4.618) | 2.5633 (5.230) | 2.4881 (5.585) | 2.4414 (5.854) |
| **`0.9.4` (latest, zero-BNLM, 64T)** | **213.9 s / 6.19 GB** | **2.7223 (4.927)** | **2.5554 (5.540)** | **2.4778 (5.898)** | **2.4268 (6.191)** |

On 10 GB, `0.9.4` exports all four tiers (`200k` down to `50k`) in a single run in **213.9 s** (68.3 s Python JSONL reading + 145.6 s pure C++ across 17 merge rounds and 4 prunes) with just **6.19 GB peak RSS**—cutting memory by **81.6%** vs. `0.9.2` (33.6 GB) and running **2.5× faster** at **84% less memory** than `0.9.1`. Because each tier forks in-flight at the first growth milestone with $`V \ge 1.5 K_i`$, **every exported tier is 100% bit-identical to standalone single-tier training**, lifting Mixed `B/Tok` by **+5.6%–+6.7%** at every tier (`200k` reaches **`6.191 B/Tok`**, with ZH/EN/Code `5.592 / 6.278 / 6.829` and BPB `2.7216 / 2.3941 / 2.1643`).

**Key observations**:
- **BytePiece `0.9.4` leads across Mixed, ZH, EN, and Code BPB**: At 96 MB, `0.9.4` lowers Mixed BPB to **`2.7277`** (ZH **`2.9870`**, EN **`2.7296`**, Code **`2.4661`**), beating legacy `0.9.3` (L2R `2.7530`, bidirectional `'bi-am'` `2.7369`) and every third-party baseline. ZH BPB drops **6.9%** cumulatively since `0.8.0` (`3.2068 → 2.9870`), and Code BPB beats tuned `SP-BPE-Raw` (`2.6406`) by `0.1745 bit/byte`.
- **BPE's uniform-compression gains shrink under BPB**: Compression-tuned SP-BPE `0.2.3` has higher (worse) Mixed BPB than same-version SP-Unigram at both 96 and 300 MB (`2.9543 / 2.9465` vs. `2.8675 / 2.8461`). Even without whitespace splitting, `SP-BPE-Raw` edges `0.9.4` by just `0.028` B/Tok at 96 MB (`4.892` vs. `4.864`) while trailing badly on Mixed BPB (`2.8583` vs. `2.7277`), and loses on both metrics at 300 MB and 900 MB. Greedy BPE minimizes token count without shaping the probability distribution, confirming that **shortest token sequence $`\ne`$ minimum-entropy coding**.
- **Comprehensive English lead**: BytePiece `0.9.4` beats suffix-space tuned SP-Unigram on both EN compression (`4.827` vs. `4.331`) and EN BPB (`2.7296` vs. `2.8513`), as well as the prefix-space 4-flag SP-Unigram ablation (`2.8092`).
- **Frequency re-estimation (EM) yields small, consistent BPB gains**: Running Hard-EM on a fixed 50k vocabulary leaves compression unchanged while monotonically lowering BPB (2.9798 → 2.9724, ~-0.25% on the `0.8.2` vocabulary), confirming that EM optimizes cross-entropy rather than token count.
- **No vocabulary-bloat penalty up to 200k**: On 10 GB, `0.9.4` mixed compression climbs monotonically from **4.927** (50k) to **6.191** (200k) while Mixed BPB drops monotonically from **2.7223** to **2.4268** (-0.167 → -0.078 → -0.051 bits/byte), filling every vocabulary slot exactly.

**BPE frequency fitting, renormalization & `<unk>` methodology audit**:
In an open character set, `<unk>` represents an event set of infinitely many unseen tokens, whose strict probability must factor as $`P(\text{<unk>}) \cdot Q(w \mid \text{<unk>})`$. Auditing SP `0.2.3` source code and saved models shows:
1. **$`Z`$-correction does not touch `<unk>` mass**: SP assigns `<unk>` zero probability during EM. At the end of its final EM round (including the Post-Lasso refit), surviving pieces sum to exactly `1`; the subsequent unreachable-piece pruning and hard vocabulary cutoff drop pieces *without* renormalizing, leaving $`Z = \sum_{w \in V_{\text{normal}}} p(w)`$ at `0.980–0.995`. Subtracting $`\ln Z`$ thus only repairs the post-EM truncation artifact—it does not take probability mass away from `<unk>`.
2. **The true asymmetry lies in unseen-character fallback**: BytePiece is strictly normalized over the closed 256-byte alphabet, charging unseen characters by their true per-byte probabilities. SP's `<0xXX>` entries are mere placeholders (sentinel score `0.0`); at inference, SP inserts one `<unk>` lattice node per uncovered UTF-8 character at a fixed penalty of `40–43 bits/char` (more expensive than real byte probabilities for 1-byte characters, yet potentially cheaper than 4 separate bytes for 4-byte characters).
3. **Rankings are fully robust to the `<unk>` convention**: Uncovered characters account for just **0.11%–0.14%** of heldout bytes across the three scales. Whether charging SP's native `<unk>` cost, spreading the missing $`1-Z`$ mass uniformly over ~150k Unicode codepoints, or even making `<unk>` entirely free, SP's Mixed BPB remains higher than BytePiece's:

| Train Size | SP Uncovered Bytes | SP (`<unk>` free, normal only) | SP ($`1-Z`$ over Unicode) | SP (native `<unk>`) | **BytePiece `0.9.4` (zero-BNLM)** |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **96 MB** | 0.123% | 2.8511 | 2.8605 | 2.8675 | **2.7277** |
| **300 MB** | 0.140% | 2.8265 | 2.8381 | 2.8461 | **2.7074** |
| **900 MB** | 0.106% | 2.7146 | 2.7227 | 2.7293 | **2.5407** |

4. **Scope of empirical BPE BPB**: BPE is a deterministic rewrite system, not a generative model; its BPB measures the **first-order cross-entropy of the deterministic BPE token stream** (a single path, excluding alternative segmentations of the same text), which differs conceptually from Unigram's generative likelihood but still fairly reflects order-1 entropy-coding cost. Measured BPE vocabularies contain **0.39%–2.05%** zero-count "ghost tokens" (intermediate merges fully shadowed by later longer merges, decreasing with corpus size); they are hit ~1,300–2,200 times on the heldout sets and are charged `min_logprob - 10`.

---

### 3.6 SP Hyperparameter Fairness Ablation & BytePiece Single- vs. Multi-Tier Calibration

#### SentencePiece split-flag ablation (96 MB, 50k vocab)

By default, SP sets `split_by_unicode_script=True`, `split_by_number=True`, `allow_whitespace_only_pieces=False`, `max_sentencepiece_length=16`, and `treat_whitespace_as_suffix=False`. Relaxing these lossless constraints step by step (all runs use `identity` normalization and `byte_fallback=True`):

| Model Configuration | ZH B/Tok↑ | EN B/Tok↑ | Code B/Tok↑ | Mixed B/Tok↑ | Mixed Bit/B↓ |
| :--- | ---: | ---: | ---: | ---: | ---: |
| SP-BPE (SP default splits) | 4.266 | 4.243 | 2.473 | 3.431 | 3.1758 |
| SP-BPE (whitespace-only pieces only) | 4.272 | 4.241 | 3.712 | 4.058 | 3.0492 |
| SP-BPE (no script/number split only) | 4.609 | 4.405 | 2.767 | 3.725 | 3.0821 |
| SP-BPE (`max_sentencepiece_length=36` only) | 4.264 | 4.243 | 2.475 | 3.432 | 3.1756 |
| SP-BPE (all 4 flags) | 4.629 | 4.403 | 4.439 | 4.488 | 2.9586 |
| **SP-BPE (all 4 + whitespace suffix)** | **4.639** | 4.382 | 4.507 | **4.507** | **2.9543** |
| SP-BPE-Raw (no whitespace split, other SP defaults) | 4.187 | 4.607 | 3.786 | 4.167 | 3.0510 |
| **SP-BPE-Raw (all 4 + whitespace suffix)** | **4.614** | **4.827** | **5.280** | **4.892** | **2.8583** |
| SP-Unigram (SP default splits) | 4.184 | 3.932 | 2.357 | 3.270 | 3.0984 |
| **SP-Unigram (all 4 + whitespace suffix)** | **4.505** | 4.331 | **4.473** | **4.435** | **2.8675** |
| **BytePiece `0.9.4` (latest, zero-BNLM)** | 4.555 | **4.826** | 5.264 | 4.864 | **2.7277** |
| BytePiece `0.9.3` (legacy BNLM, L2R) | 4.496 | 4.512 | 5.011 | 4.661 | 2.7530 |

- **Main drivers**: `allow_whitespace_only_pieces=True` merges code indentation (Code B/Tok `2.473 → 3.712` alone); disabling `split_by_unicode_script` and `split_by_number` merges Kanji-Kana and alphanumeric words (ZH `4.266 → 4.609` alone); `treat_whitespace_as_suffix=True` further improves both B/Tok and BPB; raising `max_sentencepiece_length=36` alone has almost no effect.
- **EM iterations already converge**: Raising SP-Unigram `num_sub_iterations` from `2` to `4` leaves Mixed BPB unchanged (`2.8677` vs. `2.8675`) at +35% training time; `shrinking_factor=0.85` gains only `0.0014` BPB (0.05%) at +43% time.
- **Takeaway**: With fair split flags, `SP-BPE-Raw` slightly edges `0.9.4` on 96 MB uniform compression (`4.892` vs. `4.864`), yet **`0.9.4` surpasses `SP-BPE-Raw` on compression as well at 300 MB and 900 MB (`4.925 vs. 4.904`, `5.550 vs. 5.544`)** while **outperforming every SP variant by a wide margin on Mixed BPB across all scales (`2.7277 / 2.7074 / 2.5407`)**—all at ~10× higher speed and ~1/10th the memory.

#### Single-tier training (50k) vs. multi-tier export (200k → 50k)

In `0.9.4`, the main trajectory grows along an unclamped $`1.5\times`$ geometric schedule and forks a snapshot of the exact Viterbi counts at the first round with $`V \ge 1.5 K_i`$ for each target $`K_i`$. Consequently, **multi-tier export is 100% bit-identical to standalone single-tier training at every tier with zero extra corpus scans** (legacy `0.9.1` kept below for contrast):

| Corpus & Version | Standalone 50k (B/Tok / Bit/B) | 200k Multi-Tier Export → 50k (B/Tok / Bit/B) |
| :--- | ---: | ---: |
| **10 GB (`0.9.4`, zero-BNLM)** | **4.927 / 2.7223** | **4.927 / 2.7223 (100% bit-identical)** |
| **10 GB (`0.9.1`, legacy BNLM)** | 4.604 / 2.7364 | **4.611 / 2.7304** |
| **96 MB (`0.9.1`, legacy BNLM)** | 4.595 / 2.7493 | **4.682 / 2.7486** |
| **300 MB (`0.9.1`, legacy BNLM)** | **4.645 / 2.7270** | 4.628 / 2.7352 |

Passing `[200000, 150000, 100000, 50000]` exports all four tiers in a single run with zero drift relative to training each tier independently (verified bit-for-bit in `test_audit_round2.py`).

---

## 4. Large-Scale Open-Corpus Stress Tests (96 MB / 300 MB / 900 MB / 10 GB)

Scaling training data on the same open shards (1:1:1 ZH/EN/Code mix, 32 threads unless marked 64T):

| Train Size | Target Vocab | Library / Algorithm | Train Time↓ | Peak RSS↓ | ZH B/Tok↑ | EN B/Tok↑ | Code B/Tok↑ | Mixed B/Tok↑ | Mixed Bit/B↓ |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **96 MB** | 50k | **BytePiece 0.9.4 (latest, zero-BNLM)** | **3.12 s** | **624 MB** | 4.555 | 4.826 | 5.264 | 4.864 | **2.7277** |
| | | BytePiece `0.9.3` (legacy BNLM, L2R) | 4.89 s | 860 MB | 4.496 | 4.512 | 5.011 | 4.661 | 2.7530 |
| | | SP-Unigram `0.1.99` (default splits) | 51.34 s | 3,142 MB | 4.184 | 3.931 | 2.352 | 3.266 | 3.1061 |
| | | SP-Unigram `0.2.3` (default) | 70.32 s | 1,885 MB | 4.184 | 3.932 | 2.357 | 3.269 | 3.0984 |
| | | SP-Unigram `0.2.3` (compression-tuned) | 91.79 s | 2,417 MB | 4.505 | 4.331 | 4.473 | 4.435 | 2.8675 |
| | | SP-BPE `0.1.99` (default splits) | 625.31 s | 2,356 MB | 4.267 | 4.243 | 2.470 | 3.429 | 3.1850 |
| | | SP-BPE `0.2.3` (default) | 13.27 s | 1,686 MB | 4.266 | 4.243 | 2.473 | 3.431 | 3.1758 |
| | | SP-BPE `0.2.3` (compression-tuned) | 13.05 s | 2,333 MB | **4.639** | 4.382 | 4.507 | 4.507 | 2.9543 |
| | | SP-BPE-Raw `0.2.3` (default) | 28.42 s | 3,579 MB | 4.187 | 4.607 | 3.786 | 4.167 | 3.0510 |
| | | SP-BPE-Raw `0.2.3` (compression-tuned) | 27.48 s | 4,775 MB | 4.614 | **4.827** | **5.280** | **4.892** | 2.8583 |
| | | HF BPE / Unigram `0.23.3` | 28.00 / 44.72 s | 2,931 / 2,842 MB | 4.025 / 3.986 | 4.075 / 3.095 | 3.614 / 3.031 | 3.893 / 3.319 | 3.0644 / 3.2428 |
| **300 MB** | 50k | **BytePiece 0.9.4 (latest, zero-BNLM)** | **6.86 s** | **1,097 MB** | 4.565 | **4.894** | **5.385** | **4.925** | **2.7074** |
| | | BytePiece `0.9.3` (legacy BNLM, L2R) | 12.59 s | 1,463 MB | 4.496 | 4.492 | 5.030 | 4.659 | 2.7279 |
| | | SP-Unigram `0.1.99` (default splits) | 139.63 s | 9,423 MB | 4.193 | 3.965 | 2.369 | 3.287 | 3.0914 |
| | | SP-Unigram `0.2.3` (default) | 227.44 s | 5,675 MB | 4.193 | 3.965 | 2.369 | 3.287 | 3.0860 |
| | | SP-Unigram `0.2.3` (compression-tuned) | 350.99 s | 6,665 MB | 4.518 | 4.369 | 4.568 | 4.483 | 2.8461 |
| | | SP-BPE `0.1.99` (legacy) | Not run (est. >30 min) | - | - | - | - | - | - |
| | | SP-BPE `0.2.3` (default) | 26.05 s | 3,933 MB | 4.238 | 4.261 | 2.484 | 3.436 | 3.1688 |
| | | SP-BPE `0.2.3` (compression-tuned) | 38.09 s | 5,536 MB | **4.599** | 4.395 | 4.543 | 4.511 | 2.9465 |
| | | SP-BPE-Raw `0.2.3` (default) | 70.76 s | 9,945 MB | 4.157 | 4.628 | 3.820 | 4.176 | 3.0434 |
| | | SP-BPE-Raw `0.2.3` (compression-tuned) | 91.07 s | 12,737 MB | 4.576 | **4.849** | **5.347** | **4.904** | 2.8475 |
| | | HF BPE / Unigram `0.23.3` | 63.61 / 92.73 s | 6,145 / 3,330 MB | 4.007 / 3.973 | 4.091 / 2.982 | 3.633 / 2.893 | 3.900 / 3.216 | 3.0576 / 3.2884 |
| **900 MB** | 100k | **BytePiece 0.9.4 (latest, zero-BNLM)** | **24.27 s** | **2,514 MB** | 5.140 | **5.528** | **6.057** | **5.550** | **2.5407** |
| | | BytePiece `0.9.3` (legacy BNLM, L2R) | 39.99 s | 4,013 MB | 5.050 | 5.122 | 5.701 | 5.276 | 2.5615 |
| | | SP-Unigram `0.1.99` (default splits) | 394.41 s | 28,201 MB | 4.371 | 4.128 | 2.301 | 3.313 | - |
| | | SP-Unigram `0.2.3` (default, 32-line chunks) | 201.47 s | 10,035 MB | 4.371 | 4.128 | 2.301 | 3.313 | 2.9795 |
| | | SP-Unigram `0.2.3` (tuned, 2 KB chunks) | 528.03 s | 11,286 MB | 4.976 | 4.833 | 5.040 | 4.948 | 2.7293 |
| | | SP-BPE `0.1.99` (legacy) | Not run (est. >1.5 h) | - | - | - | - | - | - |
| | | SP-BPE `0.2.3` (default) | 79.12 s | 11,239 MB | 4.687 | 4.553 | 2.543 | 3.631 | 3.0454 |
| | | SP-BPE `0.2.3` (compression-tuned) | 116.72 s | 14,844 MB | **5.207** | 4.795 | 4.980 | 4.988 | 2.7921 |
| | | SP-BPE-Raw `0.2.3` (default) | 225.18 s | 28,720 MB | 4.599 | 5.140 | 4.069 | 4.561 | 2.9011 |
| | | SP-BPE-Raw `0.2.3` (compression-tuned) | 250.18 s | 36,263 MB | 5.171 | **5.474** | **6.059** | **5.544** | 2.6784 |
| | | HF BPE / Unigram `0.23.3` | 203.39 / 259.79 s | 18,598 / 8,250 MB | 4.398 / 4.247 | 4.327 / 2.787 | 3.735 / 2.737 | 4.131 / 3.126 | 2.9389 / 3.3246 |
| **10 GB** | 50k / 200k | **BytePiece 0.9.4 (64T, 4-tier export)** | **213.9 s** | **6.19 GB** | 4.495 / **5.592** | 4.941 / **6.278** | 5.437 / **6.829** | 4.927 / **6.191** | 2.7223 / **2.4268** |

- **Near-linear scaling & BPE speed/memory attribution**: From 96 MB → 300 MB → 900 MB, `0.9.4` scales **3.12 → 6.86 → 24.27 s** in training time (**18.65 s** at 64 threads on 900 MB) and **0.61 → 1.07 → 2.46 GB** in peak memory (single-run 4-tier export `200k/150k/100k/50k` on 10 GB takes just **213.9 s / 6.19 GB** at 64 threads). At 900 MB / 100k, `0.9.4` is **10.3× faster** than tuned `sp_bpe_raw 0.2.3` (**13.4×** at 64 threads, **6.9%** of its memory) while beating it on both Mixed `B/Tok` (**5.550** vs. `5.544`) and Mixed `BPB` (**2.5407** vs. `2.6784`); it is **8.4× faster** than `HF BPE 0.23.3` (**13.5%** memory) and **21.8× faster** than tuned `SP-Unigram 0.2.3` (**22.3%** memory). This order-of-magnitude gap is **not** due to weak third-party code (`SP-BPE 0.2.3` and `HF-BPE 0.23.3` are highly optimized C++/Rust engines), but to two **structural algorithmic differences**: (1) standard BPE is strictly sequential single-pair merging (~100,000 dependent steps that cannot saturate many cores), whereas BytePiece leverages global Viterbi to grow geometrically at $`1.5\times`$ in just **13–15 embarrassingly parallel read-only passes**; (2) without whitespace splitting, standard BPE maintains corpus-wide doubly linked lists and inverted position indices (36.3 GB RAM + cache-hostile random jumps), whereas BytePiece executes purely sequential read-only scans (full-document exact decoding + 8-byte packed hash maps + `pread` spill) with zero inverted indices or in-place mutation. *(Caveat: specialized BPE trainers that first collapse text into a tiny unique-word frequency table via strict language regexes can also run fast, at the cost of binding to hand-crafted regexes and forbidding cross-space/punctuation/line merges.)*
- **Throughput**: The inference path is unchanged since `0.8.2`. Engine benchmarks on same-size open models: 300 MB (50k) reaches **62.0 / 26.6 / 34.2 MB/s** single-threaded and **622.0 / 337.7 / 665.6 MB/s** on Flat batch; 900 MB (100k) exceeds L2 cache with its doubled Trie, giving **53.4 / 23.3 / 30.0 MB/s** single-threaded while Flat batch stays at **607.1 / 328.3 / 616.7 MB/s**.
- **Ultra-long newline-free stress test**: On a **64 MB single string with zero newlines** (~67.1M tokens), the 512 B score ring buffer + 1-byte length backpointers (since `0.8.2`) require only **64 MB** of DP workspace (**12× less** than the **768 MB** needed by naive unbounded decoding and `0.8.1` on the same input), reaching **126.4 MB/s** single-threaded (~**30% faster** than small-window chunking, with zero window-boundary approximation).
- **Both metrics improve with corpus & vocabulary scale**: `0.9.4` mixed compression climbs **4.864 (96 MB, 50k) → 4.925 (300 MB, 50k) → 5.550 (900 MB, 100k) → 6.191 (10 GB, 200k)** while Mixed BPB drops **2.7277 → 2.7074 → 2.5407 → 2.4268** (ZH Wikipedia at 32 MB is slightly inflated because the eval slice sits right before the training slice in the same shard; more diverse training data converges to true generalization).
- **Note on SP BPB at 900 MB**: The default SP-Unigram `0.2.3` train time, memory, and compression figures above come from native `input=file`. However, `input=file` strips `\n` as line delimiters, so `\n` never enters the vocabulary and triggers `<unk>` on every newline at inference, inflating BPB to 3.7722 (`0.1.99` is likewise inflated to 3.8134 and marked `-`). For a fair BPB comparison, we therefore evaluate the **streaming 32-line-chunk model** that preserves internal newlines (2,020 newline-containing pieces; `\n` score `-4.129` vs. `-4.112` for whole-document training at smaller scales). With compression-tuned flags and byte-bounded streaming chunks (528.03 s / 11,286 MB), tuned SP-Unigram yields ZH / EN / Code / Mixed BPB of `2.9108 / 2.7062 / 2.5706 / 2.7293` (vs. BytePiece `0.9.4`'s **`2.7882 / 2.5455 / 2.2880 / 2.5407`** and legacy `0.9.3` L2R's `2.7959 / 2.5778 / 2.3104 / 2.5615`).

### 4.1 High-Order Language-Model Pruning (`order=1` vs. `order=6` vs. `order='inf'`, `1.0.0` in development)

When downstream evaluation targets higher-order conditional cross-entropy ($`\text{BPB-}n`$ and $`\text{BPB-}\infty`$, evaluated on held-out text via [`any-gram`](https://github.com/bojone/any-gram)) rather than unigram `BPB-1` alone, `Trainer(order=6)` or `Trainer(order='inf')` reuses the fast 1st-order $`1.5\times`$ growth phase and switches pruning to document-level LOO deletion perturbation (`anygram_prune`). Full-corpus unsampled benchmarks on the same 1:1:1 ZH/EN/Code corpora and held-out splits:

| Scale (Target Vocab, Threads) | `order` | Train Time↓ | Peak RSS↓ | Actual Vocab | Mixed B/Tok | BPB-1↓ | BPB-3↓ | BPB-6↓ | Mixed BPB-$`\infty`$↓ | Code BPB-$`\infty`$↓ |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **300 MB** (32k, 32T) | `1` (default) | **7.01 s** | **0.91 GB** | 32,000 | **4.407** | **2.9084** | 1.9699 | 1.8975 | 1.8880 | 1.5619 |
| | `6` | 13.53 s | 3.13 GB | 31,972 | 3.841 | 3.0546 | **1.9451** | 1.8376 | 1.8256 | 1.5072 |
| | **`'inf'`** | 14.62 s | 3.13 GB | 31,936 | 3.702 | 3.0920 | 1.9488 | **1.8317** | **1.8173 (-3.74%)** | **1.4921** |
| **900 MB** (64k, 32T) | `1` (default) | **22.43 s** | **2.07 GB** | 64,000 | **4.979** | **2.7364** | 1.7990 | 1.7203 | 1.7073 | 1.2910 |
| | `6` | 46.55 s | 8.98 GB | 63,804 | 4.296 | 2.8718 | **1.7839** | 1.6605 | 1.6450 | 1.2391 |
| | **`'inf'`** | 45.65 s | 8.99 GB | 63,778 | 4.121 | 2.9056 | 1.7974 | **1.6575** | **1.6381 (-4.05%)** | **1.2253** |
| **10 GB** (50k, 64T) | `1` (default) | **148.7 s** | **4.28 GB** | 50,000 | **4.927** | **2.7215** | **1.4146** | 1.1729 | 1.1459 | 0.5586 |
| | `6`* | 470.5 s | - | 49,997 | 4.617 | 2.8109 | 1.4156 | **1.1525** | 1.1257 | 0.5525 |
| | **`'inf'`** (`any-gram 0.1.2`) | 372.2 s | 65.62 GB | 49,990 | 4.381 | 2.8602 | 1.4726 | 1.1607 | **1.1213 (-2.15%)** | **0.5417** |

*\*Note: 10 GB `order=6` was timed prior to `any-gram 0.1.2`'s continuous-width memory upgrade (its BPB is bit-identical under `0.1.2`). With `any-gram 0.1.2`, 10 GB `order='inf'` peaks at **65.62 GB**, and total high-order training time across 300 MB / 900 MB / 10 GB is roughly **2.0×–2.5×** that of `order=1` at the same thread count (32-thread 300 MB / 900 MB `order='inf'` further speeds up to `10.67 s / 34.06 s`).*

- **Direct objective alignment**: `order=1` stays best on `B/Tok` and `BPB-1`; `order=6` achieves the lowest `BPB-6` at 10 GB (**`1.1525`**); `order='inf'` achieves the lowest `BPB-∞` at every scale (**-3.74% / -4.05% / -2.15%** vs. `order=1`, and **-5.09%** on 900 MB Code), improving ZH, EN, and Code simultaneously.
- **Transparent trade-off**: High-order pruning intentionally drops over-glued long pieces that harm cross-context sharing, so `B/Tok` and `BPB-1` trade off slightly as expected; the resulting model remains a standard BytePiece Unigram vocabulary with unchanged inference speed and perfect sampling.

---

## 5. Pretrained Vocabulary Comparison (~130k–240k Tier)

Comparing the latest official open pretrained vocabularies, all evaluated on the **three open heldout sets** from Section 1:

| Pretrained Tokenizer | Actual Vocab | 1T ZH/EN/Code↑ | 32T ZH Batch↑ | ZH Wiki B/Tok↑ | EN Wiki B/Tok↑ | Code B/Tok↑ | Mixed B/Tok↑ |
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
- **Domain match matters**: The ZH-web-trained `zh.id.eu` series underperforms on out-of-domain English Wikipedia and code (*). Meanwhile, the **100k BytePiece `0.9.4`** trained on the open mixed corpus in Section 4 reaches **5.550** mixed compression (and **6.191** at 10 GB / 200k) on the open heldout sets—showing that domain-matched training beats simply scaling up a generic vocabulary.

---

## 6. Attribution Analysis & SentencePiece Version Evolution

### 6.1 Tokenization Speed Attribution (Why Is ZH Much Faster Than EN and Code?)

Core-pinned in-process cross-checks confirm the current release remains **1.5%–8.2% faster** than the earlier slimmed-down `v_70` snapshot across all four eval sets (no regression); ±3% run-to-run variance comes from shared-host background load. Throughput differences across domains are governed by **Trie probes per byte** and **average document length** (instrumented below on the `0.8.x` open 50k model; see §3.2 for latest-version throughput):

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
- **Regex / whitespace pre-tokenization boundaries**: HF BPE's GPT-2 regex splits letters, digits, punctuation, and whitespace into separate classes and treats `_` as punctuation, so `__init__` gets fragmented and `self.` or `=None` can never merge across classes. Default SP splits on whitespace and maps spaces to `▁`, turning a 12-space indent into 12 standalone `▁` tokens. Measured over the first 200 code files, **pure-whitespace token share under default splits** is **38.7%** for SP-BPE, **42.5%** for SP-Unigram, and **9.1%** for HF-BPE, versus just **7.9%** for BytePiece (enabling `allow_whitespace_only_pieces=True` largely resolves this for SP, see below).
- **Cross-boundary & cross-line atomic pieces**: With no pre-tokenization, `0.8.0`'s 50k vocabulary already contained **1,270** "indent + keyword" pieces and **4,372** "word + punctuation" pieces. `0.8.2` further removes hard newline boundaries so cross-line structures like `:\n    ` and `\n    return ` merge directly, reducing `\n`-containing fragments from 3,944 to 2,588 and lifting Code compression to **4.820 / 5.148** at 96 MB / 300 MB.
- **Greedy merge vs. global optimum**: Under SP's default split flags, SP-BPE's Code compression is low (`2.473`); once compression-tuned with whitespace splitting disabled (`sp_bpe_raw`), it reaches `5.280` at 96 MB—nearly tied by `0.9.4` (`5.264`), surpassed by `0.9.4` at 300 MB (`5.385 vs. 5.347`), and tied at 900 MB (`6.057 vs. 6.059`). On **Code BPB**, BytePiece `0.9.4`'s full-segment global Viterbi (**`2.4661`** at 96 MB, **`2.2880`** at 900 MB) leads `sp_bpe_raw` (`2.6406` / `2.46+`) across the board.

### 6.3 SentencePiece `0.1.99` vs `0.2.3` Evolution

Training time, peak memory, and single-thread ZH throughput across four scales **under default split flags** (each version loads its own trained model for inference timing):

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
- **Unigram memory & inference optimizations**: At 900 MB / 100k, `0.2.3` trains **2× faster** and cuts peak memory from 28.2 GB to **10.0 GB**. Both versions achieve nearly identical compression on the same input, while `0.2.3`'s C++ inference engine boosts single-thread ZH throughput by ~**2.7×**. In addition, `tokenizers 0.23.3` improves BPE batch throughput by **2.5–4×** over `0.21.1`, and `tiktoken 0.14.0` improves single-thread throughput by ~**2.8×** over legacy `tiktoken 0.9.0`.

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

## 8. Future Directions

- **Bounded-memory training at very large scales**: Optional disk-backed bucketing / approximate high-frequency pruning so training memory on tens-of-GB+ corpora no longer grows linearly with vocabulary and context size;
- **Incremental training & domain adaptation**: Low-cost adaptation of an existing vocabulary to new domain corpora (see [CHANGELOG_en.md](CHANGELOG_en.md) for release history).
