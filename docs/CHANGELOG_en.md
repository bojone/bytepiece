[Home](../README_en.md) · [Guide](guide_en.md) · [Algorithm](algorithm_en.md) · [Code](implementation_en.md) · [Benchmarks](benchmarks_en.md) · [Models](../models/README_en.md) · **Changelog** · [Tests](../tests/README_en.md) &nbsp;|&nbsp; [中文](CHANGELOG.md)

# Changelog

## [1.0.2]

### Higher-order pruning with a document-prefix cache

- `Trainer` adds a boolean `cache` option, defaulting to `True`. With an integer `order` above 1 or `'inf'`, deletion scores can use frequencies and suffix matches from the observed document prefix. Set `cache=False` for the any-gram 0.2.0 base model. The default `order=1` uses the built-in unigram scorer.
- Grow ranks merges by unigram gain. With `min_compression` alone, the higher-order stopping probe uses the base model at the requested order. `cache` applies to the subsequent higher-order Prune stage, which runs for up to two rounds. The resulting vocabulary works with existing tokenization, sampling and export APIs.
- Higher-order training now requires `any-gram>=0.2.0`. Install with `pip install -U "bytepiece[high-order]"`. To reproduce the older baseline, use BytePiece 1.0.1 with any-gram 0.1.3.
- The [evaluation script](../benchmarks/eval_high_order.py) reports base and cached BPB and split delta statistics for the same tokenization. The [benchmarks](benchmarks_en.md#21-higher-order-pruning) distinguish pruning settings from held-out scoring settings.

## [1.0.1] - 2026-12-22

**Comprehensive C++/Python architecture refactoring, finer digit isolation, and unified `'inf'` limit parameters.** Version 1.0.1 reorganizes the native engine and Python pipeline around shared abstractions, generalizes `isolate_digits` to cap consecutive ASCII digits, standardizes unlimited bounds on `'inf'`, and fixes several training and batching edge cases.

### Upgrading from 1.0.0

- `isolate_digits` now takes a non-negative integer or `'inf'` (default `0`), rejects `True`/`False`, and applies only to ASCII digits `0`–`9`:
  - `0` imposes no constraint;
  - `1` puts each ASCII digit in its own chunk;
  - `k >= 2` separates digit runs from other text and caps digit pieces at `k` digits;
  - `'inf'` uses the same chunks with only `max_piece_length` limiting piece length.
- `max_piece_length` now takes a positive integer or `'inf'` (default `36`). It rejects `None`, `math.inf`, and other floats.
- Each `train()` call rereads and validates `max_piece_length`, `isolate_digits`, and `order`.

### Architecture Refactoring

- **Nine-chapter C++17 engine reorganization (`bytepiece/_core.cpp`)**: Restructures the native core in dependency order—foundations, segmentation, tokenizer model, corpus traversal, vocabulary growth, constrained pruning, leave-one-out scoring, training schedule, and CPython bindings—decoupling core algorithms from Python glue:
  - **Shared segmentation and model I/O**: `forward_scores` and `traceback` unify deterministic `Viterbi`, perfect sampling (`SamplePath`), and alternative deletion splits (`alt_viterbi_split`, reusing the same graph with edge length capped at `n - 1`); binary `.bpk` serialization and zero-copy loading share a single `BinLayout` offset calculation.
  - **Shared corpus traversal and growth rules**: `CorpusReader::scan` unifies RAM slabs, `pread` spill files, and streaming reads; `PairRun` applies one non-overlapping run-counting rule across Round 0 bytes and later piece merges; `MergeRanking::score` shares one merge-gain scorer across dense and sharded pair tables.
  - **Shared pruning budgets and schedule**: `DeletionCost`, `PruneTarget`, `PruneRanking`, and `solve_prune` unify first-order and high-order deletion costs, per-round budgets, and nested-split checks; `TrainingTier` and `TrainingPlan` cleanly separate multi-tier export and compression-probe scheduling.
- **Unified Python pipeline and vocabulary management (`pipeline.py`, `tokenizer.py`, `trainer.py`, `converters.py`)**:
  - Extracts `_Options`, `_Encoded`, and `_Pipeline` so single-text, pair, and batch encoding share one row-transformation and packing pipeline (offsets, templates, truncation/stride windows, padding/masks, and tensor output), leaving `Tokenizer` as a lean API facade and fast-path dispatcher.
  - Centralizes built-in, registered, and normal piece ID assignment in `_assign_ids` / `_number_pieces` / `_available_ids`; unifies `max_piece_length`, `isolate_digits`, and `order` validation in `_int_or_inf`; shares `_iter_pieces` vocabulary traversal across SentencePiece, Hugging Face, and Transformers exporters.
- **Project layout, native tests, and docs**: Consolidates benchmark and evaluation scripts into `benchmarks/`; adds native C++ mathematical reference tests in `tests/test_core.cpp` (verifying tie-breaking, traceback direction, 1st-order LOO numerators/denominators, repeated-subword deletion loss, brute-force optimal pruning subsets, and multi-tier scheduling); rewrites bilingual `implementation.md` reading guides with automated chapter/entry verification in `test_docs.py`.

### Features, Fixes & Performance

- **Digit isolation and training fix**: `split_training_chunks` splits on ASCII `'0'`–`'9'` and Grow tightens the merge length limit on digit runs to `min(max_piece_length, isolate_digits)`; fixes the 1st-order `min_compression`-only growth probe to use the held-out token denominator (excluding the current document's tokens).
- **Batching performance and correctness**: Caches hardware concurrency, writes flat batch offsets directly, scales flat copy threads by output size, reuses the decode buffer across `decode_batch`, and shares decoding across Python sequences and native integer buffers; fixes unpadded attention masks and deterministic earliest-index error reporting in multithreaded batch encoding.

## [1.0.0] - 2026-12-17

**Train the same Unigram tokenizer for different prediction orders.** Version 1.0.0 introduces document-level leave-one-out pruning and a minimum training compression ratio to control token counts.

| Goal | Configuration |
| :--- | :--- |
| First-order pruning with a vocabulary cap | `Trainer(max_vocab_size=64000)` |
| Higher-order pruning with a vocabulary cap | `Trainer(max_vocab_size=64000, order='inf')` |
| Compression floor only | `Trainer(min_compression=4.0, order='inf')` |

### Upgrading from 0.9.x

- Existing models need no conversion. `order` now selects the language model for pruning. Higher-order training requires `any-gram>=0.1.3`.
- Remove `batch_size` from `Trainer.train()`. Batching is automatic.
- Replace `Tokenizer(..., prune=True)` with `Tokenizer(..., drop_dead=True)`.

[Guide](guide_en.md) · [Training algorithm](algorithm_en.md#3-grow-and-prune) · [Results](benchmarks_en.md#21-higher-order-pruning)

<details>
<summary>Algorithm & Training Engine</summary>

- **Unified any-order document-level LOO pruning & minimum-compression constraint (`Trainer(order=..., min_compression=...)`)**: Unifies vocabulary capping (`max_vocab_size`, $`|V| \leq K`$) and minimum training compression (`min_compression`, $`B/\text{tok}(V) \geq C`$) under one pure-inequality objective $`\min_V \text{BPB-}n(V)`$, sharing the single KKT 1D dual solver `solve_prune` and trie nested-split conservative upper bound `eval_nested_inc` across all orders $`1 \le n \le \infty`$ (zero heuristic overshoot constants; unified $`2^{20} - 1`$ structural ceiling; see [algorithm_en.md](algorithm_en.md) Sections 3.4–3.5):
  - **1st-order document-level LOO closed form ($`\Phi_{\text{LOO}}`$, zero external dependencies)**: Adds a single-pass self-consistent histogram document-level LOO correction $`\delta\Phi(w) = \min(0,\, \Phi_{\text{LOO}}(w) - f_0\ln f_0)`$ into the exact global 1st-order formula, pruning single-document overfit pieces and simultaneously improving held-out `B/Tok` and $`\text{BPB-1}`$ across 96 MB / 300 MB / 900 MB (`4.985 B/Tok` and `2.7346 BPB-1` on 900 MB / 64k);
  - **Unified 2-round high-order pruning (optional `any-gram>=0.1.3`, version and C API verified at startup)**: Reuses the fast 1st-order Grow phase and runs an equally split 2-round `any-gram` document-level LOO deletion loop that clears all harmful over-glued pieces; lowers held-out mixed $`\text{BPB-}\infty`$ by **5.04% / 5.81%** vs. `order=1` on 300 MB ($`\le 32\text{k}`$) / 900 MB ($`\le 64\text{k}`$) (**`1.6082`** overall and **`1.1950` / -7.43%** on 900 MB Code), while `order=6` sets a new low on 900 MB $`\text{BPB-6}`$ (**`1.6423`**);
  - **Fixed minimum compression with automatic vocabulary sizing & dual constraints**: Passing `min_compression=C` alone monitors each order's document-level LOO $`\mathrm{NLL}_{n,\text{LOO}}`$ inflection point once $`B/\text{tok}(V) \geq C`$ is crossed, grows 2 extra rounds, and runs the branchless 2-round KKT pruner to auto-determine optimal vocabulary size $`V^\ast`$ uniformly across all orders (on 300 MB at $`C=4.0`$, orders 1, 3, and infinity each have the lowest BPB at their own order, and unbounded pruning also has a slightly lower BPB-6 than order 6; on 900 MB, `min_compression=4.0, order='inf'` converges to **`35,467` pieces** at `4.048` train / `3.878` held-out B/Tok, achieving **`1.6472` BPB-6 / `1.6257` BPB-$`\infty`$** and outperforming every third-party 64k library and 200k `tiktoken` on high-order BPB with ~half the vocabulary); combine with `max_vocab_size` for dual constraints (preserving $`|V| \leq K`$ and maximizing compression if infeasible). Multi-tier export remains bit-identical to standalone training, outputting standard BytePiece Unigram models with unchanged inference speed, file format, and perfect sampling.

</details>

<details>
<summary>Correctness Hardening, Performance & Engineering Polish</summary>

- **Edge-case bug fixes**: Fixes positional argument offset bug in `CoreTokenizer.decode` / `decode_batch`; skips unreachable states and guards non-final window backtracking in `unigram_decode`; orders streaming `encode_stream` batches by monotonic `batch_idx` for thread-independent determinism while propagating iterator exceptions and `pread` I/O errors cleanly; validates `anygram_config` bounds in `_core.train`; rejects `bool` as integer piece counts in `Tokenizer`; removes the stale `min_count` argument from the cache-less fallback in `tests/test_regression.py`.
- **Lossless training, decoding & offset-mapping speedups (bit-identical output)**: ① 64-byte cache-line alignment on `PackedPairMap` and the 256 pair-count shard structs eliminates cross-thread false sharing and doubling thread-local maps to 2 MiB speeds up both 1st-order and high-order Grow phases by **6%–14.6%**; ② `decode` / `decode_batch` add a zero-copy 1D contiguous integer buffer fast path (NumPy `int32`/`int64`/`uint32`/`uint64`, `array.array`, `memoryview`), speeding up `int32` decoding by **4.2×** (19.7 → **82.0 M tok/s**, **271.1 MB/s** single-thread batch); ③ plain `return_offsets=True` calls compute character offsets directly in C++ for NFC-unchanged inputs (falling back automatically on NFC changes), speeding up 32-thread `encode_batch(return_offsets=True)` by **2.7×** (15.2 → **40.8 MB/s**); ④ an OS-backed `BigAlloc` allocator (`mmap` / `VirtualAlloc` + Linux Transparent Huge Pages, returning freed pages directly to the kernel) eliminates multi-thread `malloc` arena retention, cutting peak RSS by **5%–20%** at standard vocabulary sizes (900 MB 64k `order=1`: 2.30 → 1.96 GB; 96 MB 50k: 0.75 → 0.62 GB); ⑤ a dedicated multi-child cursor `multi_free` in `DoubleArrayTrie::build` removes quadratic probing in dense large-vocabulary regions, cutting 500k-piece Trie construction from **48.3 s to 0.98 s (49×)**; ⑥ `encode_stream` parallelizes count and $`\Phi_{\text{LOO}}`$ shard reductions, and `solve_prune` pre-filters the harmful-piece subset on compression-only steps to speed up Lagrangian bisection.
- **Symmetric naming & streamlined C++ engine**: Standardizes terminology to **Grow-and-Prune** and **`drop_dead`** with symmetric `unigram_prune` / `anygram_prune` pruners (`[Prune (K=..., C>=...)]` logs); unifies all three `encode_stream` storage tiers (RAM / `pread` / streaming) onto per-batch `FlatBatch` buffers with eager `release_grow_state` memory release; switches `Utf8Text::init` to `PyObject_Vectorcall` (Python 3.9+) for ~3%–4.6% faster non-ASCII inference; consolidates duplicated C++ boilerplate into `run_threads`, `for_each_spill_batch`, `build_vocab_trie`, and `finish_export`.
- **Remove redundant `batch_size` from `Trainer.train()` & unify `drop_dead` API**: Internal pipeline chunking is handled automatically by fixed `kBatchDocs = 1000` and `kBatchBytes = 4 MiB`, simplifying the signature to `train(texts, workers=1, verbose=True)`; renames `Tokenizer(..., prune=...)` to `drop_dead` (folding duplicate `_prune_counts` into `_build_items`) and aligns the C++ export to `_core.unigram_prune(pieces, max_vocab_sizes=None, ...)`.
- **Tests & docs**: Adds `tests/test_high_order.py` (12 suites total, 69 parameter matrix groups, all covered by ASan+UBSan / LSan / TSan) and updates all bilingual docs with high-order math, implementation details, guide examples, and multi-scale benchmarks.

</details>

## [0.9.4] - 2026-12-14

Replaced BNLM with Grow-and-Prune and retired legacy training options.

<details>
<summary>Full release notes</summary>

### Algorithm & Training Engine (Major Upgrade)
- **Retire BNLM in favor of bottom-up Grow-and-Prune minimum-entropy training**: Removes the legacy 6-gram BNLM hash model, pre-segmentation, boundary calibration, and bidirectional fusion code in favor of a fully engineered local minimum-entropy merging engine—starting from the 256 single bytes, running full-core single-pass streaming Viterbi rounds with 1st-order merge entropy loss $`\Delta\mathrm{NLL}_{\text{merge}}(u, v)`$ along an unclamped $`1.5\times`$ geometric schedule, and pruning transitional pieces via deletion entropy loss (`cpp_prune`) at the first milestone with $`|V| \ge 1.5 K`$ (see [algorithm_en.md](algorithm_en.md) Section 3):
  - **Bit-exact multi-tier == single-tier parity (zero extra scans)**: Multi-tier export (e.g., `[200k, 150k, 100k, 50k]`) forks directly from the exact full-corpus Viterbi counts already computed at the round that first crosses each $`1.5 K_i`$, making every exported tier 100% bit-identical to standalone single-tier training with zero extra corpus passes.
  - **Four-axis sweep over `0.9.3` across all scales**: Across 96 MB (50k) / 300 MB (50k) / 900 MB (100k), 32-thread training times drop to **`3.12s / 6.86s / 24.27s`** (64 threads hit **`18.65s`** on 900 MB / 100k), peak RSS drops to **`0.61 / 1.07 / 2.46 GB`**, mixed compression `B/Tok` jumps to **`4.864 / 4.925 / 5.550`** (surpassing tuned `SP-BPE-Raw`'s `4.904 / 5.544` on both 300 MB and 900 MB), and mixed `BPB` drops to **`2.7277 / 2.7074 / 2.5407`**. Single-run 4-tier export (`200k / 150k / 100k / 50k`) on **10 GB** takes just **`213.9s / 6.19 GB`** (81.6% less memory than `0.9.2`), reaching **`6.191 / 5.898 / 5.540 / 4.927`** `B/Tok` and **`2.4268 / 2.4778 / 2.5554 / 2.7223`** `BPB`.
  - **Faster backtracking in inference**: `unigram_decode` records `best_node` for O(1) Trie-free backtracking on standard-length inputs ($`n \le 65536`$), lifting 1-thread / 32-thread encode throughput by an extra **6%–9%** while still falling back to 1-byte `best_len` on very long single texts.
  - **6-state UTF-8 valid-prefix merge gating (`ensure_unicode=True`)**: Single-instruction hot-loop gate allows 2–4 byte UTF-8 characters to close cleanly while blocking all cross-character partial-byte merges; any rare unclosed transitional prefixes redistribute counts conservatively back to single bytes before trimming, guaranteeing zero invalid UTF-8 pieces.
  - **Ultra-low-memory engineering**: Zero-Viterbi dense `256×256` Round 0; fixed 16 MiB RAM slabs up to 4 GB (eliminating `std::vector` 2× growth spikes) with automatic anonymous unlinked `pread` spill above 4 GB (avoiding `mmap` page-table `VmHWM` inflation); single-pass full-document exact reverse-free Viterbi (16 MiB safety cap, matching inference) + 8-byte `PackedPairMap` + lossless pigeonhole per-shard truncation; bit-identical across thread counts and storage modes (RAM / `pread` / streaming).

### API Simplification (Breaking Changes)
- **Streamlined `Trainer.__init__`**: Removes the retired BNLM-specific parameters (`order`, `min_count`, `direction`, `boundary_calibration`) and internal `_core.auto_min_count`, leaving five clean orthogonal parameters (`max_vocab_size`, `max_piece_length=36`, `isolate_digits=False`, `ensure_unicode=True`, `special_tokens=None`) with zero directional bias or threshold tuning; `Tokenizer` inference, serialization, and `.bpk` / `.json` formats remain 100% backward-compatible.

</details>

## [0.9.3] - 2026-12-07

Added bidirectional pre-tokenization and deferred fusion; updated model storage.

<details>
<summary>Full release notes</summary>

### Algorithm & Training
- **Bidirectional BNLM pre-segmentation with deferred fusion (`Trainer(direction=...)`, new feature)**: Adds four `direction` modes—`'l2r'` (L2R, left-to-right, default and bit-identical to `0.9.2`), `'r2l'` (R2L, mirrored right-to-left), `'bi-am'` (BI-AM, bidirectional arithmetic fusion), and `'bi-gm'` (BI-GM, bidirectional Laplace-smoothed geometric fusion). Designed to **eliminate the directional bias of unidirectional pre-segmentation**, bidirectional modes share a single substring count table (L2R divides by prefix counts, R2L by suffix counts, keeping the `min_count='auto'` law unchanged), independently coarse-prune and deduplicate each direction to $`4K_{\max}`$ before symmetrically fusing counts into $`\Delta\mathrm{NLL}`$ refinement (5 passes total, or 3 without calibration, with zero new hyperparameters; archived in [benchmarks_en.md](benchmarks_en.md) Section 6.3):
  - **BI-AM ($`C_L+C_R`$)**: Preserves full recall of complementary long words for the lowest mixed-corpus `BPB`—drops mixed `BPB` by **0.58% / 0.52% / 0.32%** over L2R at 96 / 300 / 900 MB, simultaneously improving ZH, EN, and Code `BPB` at every scale;
  - **BI-GM ($`\lfloor\sqrt{(C_L+1)(C_R+1)}-1\rfloor`$)**: Exact diagonal identity $`f(C,C)=C`$ with a sublinear discount on single-sided evidence—gains **+1.14% to +1.62%** `B/Tok` and **-1.44% to -2.14%** `BPB` on the Chinese split across all three tiers, while also beating L2R on 96 / 300 MB mixed `BPB`;
  - **Memory & inference**: Never holds the raw union candidate pool in memory, cutting 900 MB bidirectional peak RSS from 5,095 MiB (raw-pool merging) to **2,920 MiB** (and below L2R at 300 MB); ~1.8–1.9× training time; bidirectional and unidirectional modes produce the exact same model structure, leaving inference speed and sampling unaffected (see [benchmarks_en.md](benchmarks_en.md) Section 6.3 for full results and ablations).
- **Lower peak memory during candidate extraction**: `ShardedTable::extract()` pre-reserves output and frees each shard's table and string arena as it extracts, eliminating double residency (900 MB unidirectional peak RSS drops from 2,774 MiB to 2,659 MiB with bit-identical output).
- **Drop `tqdm` dependency in favor of built-in C++ stage logging**: Removes the Python `_Corpus` wrapper and passes `verbose` directly to `_core.train`, where the C++ RAII `Progress` helper logs every stage—including N-gram counting/pruning, pre-segmentation, coarse/fine pruning (`Coarse Prune` / `Fine Prune`, previously silent), and boundary calibration. Each stage prints a `done` timing summary (exact docs/MB/MB/s for scans, surviving piece counts for pruning), with one progress line every 30s for longer stages; `verbose=False` is completely silent. **`numpy` is now the sole runtime dependency.**

### Format & Serialization
- **Require a `dict` for in-memory `Tokenizer` vocabularies**: Both `Tokenizer(pieces)` and `Tokenizer(pieces, prune=True)` now accept only `{piece: count}` dicts for in-memory vocabularies (including JSON entry dicts; counts of `str` and `bytes` keys mapping to the same bytes are summed), dropping `[(piece, count)]` list support; loading from file paths, file objects, and binary buffers is unchanged.
- **JSON and `.bpk` both preserve exact raw integer counts for strictly lossless bidirectional conversion**: The third column of `Tokenizer.save('x.json')` once again stores the **exact raw integer counts** from training/pruning (matching the `0.6.3`–`0.9.1` `.model` format for easy human inspection). The `.bpk` binary layout advances to `version 3`, placing a `uint64_t` raw-count array right after the log-score array (~0.64 MB extra for an 80k vocabulary, while the loader retains compatibility with legacy `version 2` `.bpk` files). Exporting JSON from a `Trainer`, `.bpk`, `pickle`, or JSON yields the exact same file, and `JSON ↔ BPK` round-trips keep pieces, IDs, counts, and log-scores **strictly bit-identical** (normalized on load via `math.log(c) - math.log(sum(c))`, eliminating `exp → log` round-trip error). Adds `Tokenizer.piece_count(piece)` to query raw counts (`0` when unavailable). Only when built from float weights or legacy count-free `.bpk` files does the third column fall back to normalized probabilities; both legacy count-based and probability-based `.model` / `.json` files load seamlessly.

</details>

## [0.9.2] - 2026-12-07

Selected frequency thresholds from corpus statistics.

<details>
<summary>Full release notes</summary>

### Algorithm & Training
- **Adaptive BNLM count threshold (`Trainer(min_count='auto')`, new default)**: Grounded in the signal-to-noise tradeoff of BNLM candidate generation, N-gram survival scaling $`D(N_0, m) \propto N_0^a / m^b`$, and Heaps' vocabulary law $`K \propto D^c`$, the engine derives the parameter-free threshold $`m = \mathrm{round}\big(\max(2, \sqrt{N_0 / K})\big)`$ right after Pass 1 with zero extra corpus scans (see the [blog post](https://kexue.fm/archives/12042) and archived ablations in [benchmarks_en.md](benchmarks_en.md) Section 6.3):
  - **Consistently lower BPB across scales and domains**: Across 96 MB–3.65 GB mixed corpora (50k/100k/200k), ZH/EN/JA/RU/Math/Code single domains, and a 10 GB validation run (exporting 50k–200k in one pass), `BPB` drops by **0.49%–2.61%** over the old default `min_count=2`; across 14 exact training runs, mean regret relative to each task's best sampled $`m`$ is just **0.040%**;
  - **Faster, leaner, and tuning-free**: On same-harness open benchmarks (96 / 300 / 900 MB), training speeds up by **33% / 35% / 28%** over `0.9.1` (**5.65 / 12.72 / 39.99 s**) with **11% / 24% / 15%** lower peak RSS, while Mixed `B/Tok` improves at all three scales (**4.661 / 4.659 / 5.276**). Tiny corpora fall back to `2`.
- **Remove `min_count` cutoff from candidate pruning**: Once coarse count-halving redistribution reaches $`4K_{\max}`$, pruning no longer applies a `min_count` floor; it directly runs wasted-piece elimination and switches to exact deletion-$`\Delta\mathrm{NLL}`$ selection. `min_count` is thus clarified to control **only the BNLM N-gram minimum count**, and `_core.prune` drops its `min_count` parameter. Regression anchors now use open-corpus slices exclusively (no longer relying on the non-public WuDao 10k set).

</details>

## [0.9.1] - 2026-12-05

Unified progressive pruning and improved edge-case handling.

<details>
<summary>Full release notes</summary>

### Algorithm & Training
- **Unified halving pruning (replaces single `min_count` cutoff + 4-round geometric NLL pruning)**: Unifies count pre-filtering and exact deletion-NLL truncation into a single trajectory that halves the candidate count $`n`$ each round—starting from count $`\ge 2`$ with one redistribution; while $`n \gt \max(256, 4K_{\max})`$, each round keeps the top half by current count and redistributes dropped counts (the effective count quantile adapts to corpus scale and budget; wasted pieces absorb no mass, skipping intermediate deduplication). Upon first reaching $`4K_{\max}`$, the `min_count` floor and full deduplication run once, followed by halving via exact deletion $`\Delta\mathrm{NLL}(w)`$ with redistribution and deduplication down to $`K`$. With boundary calibration, this applies to both $`V_0`$ and the final pool; trained vocabularies are no longer bit-identical to `0.9.0`:
  - **Lower BPB across open mixed benchmarks**: On 96 MB (50k) / 300 MB (50k) / 900 MB (100k), Mixed `BPB` drops from `2.7987 / 2.7657 / 2.6254` to **`2.7493 / 2.7270 / 2.5634`** (**-1.77% / -1.40% / -2.36%**). At 900 MB, `B/Tok` also rises to **5.276 (+0.48%)**; at 96 MB / 300 MB, a 0.35%–0.69% shift in uniform `B/Tok` buys a better probability distribution. Exporting `[200k, 100k, 50k]` from a single calibration on 96 MB yields a 50k model with **4.6815** `B/Tok` and **2.7486** `BPB`, beating standalone 50k training on both metrics;
  - **Single-domain & 10 GB validation**: On 300 MB non-Wikipedia single-domain corpora (ZH/EN/JA/RU/Math), `BPB` drops by **1.02%–6.55%** across all five domains (four improve both `B/Tok` and `BPB`); on 10 GB, all four exported tiers `[50k, 100k, 150k, 200k]` improve both metrics (`BPB` down **0.56%–1.90%**);
  - **Ablation without boundary calibration**: In classic two-pass mode, `0.9.1` improves `B/Tok` by **4.70% / 3.02% / 6.61%** and lowers `BPB` by **5.95% / 4.67% / 6.96%** on 96 / 300 / 900 MB over `0.9.0` (`0.8.3`), achieving lower two-pass BPB than calibrated three-pass `0.9.0`; single-domain gains reach **+24.4%** `B/Tok` and **-13.0%** `BPB` (see `benchmarks` §6.3);
  - **Training cost**: Additional count-redistribution rounds add work, while building the Trie once avoids repeated construction. End-to-end time depends on corpus and vocabulary budget and should be compared with the same harness. The model format and decoding/sampling algorithms are unchanged.

### Optimizations & Hardening
- **Fix temporary batch-input lifetime**: `Utf8Text` holds a strong reference to the input buffer owner, preventing temporary ASCII / bytes from generators from being freed before batch decoding. This avoids text copies and covers ordinary batches, Flat output, and sampling.
- **Training-time Trie & pruning hot-path optimizations**: Pruning directly reuses standard `DoubleArrayTrie` construction, building the topology only once per run; subsequent deletions disable terminals and remap IDs, while count changes refresh scores in $`O(|V|)`$. Wasted-piece elimination and deletion-NLL evaluation share that structure. Deletion-NLL selection uses `nth_element` + partial `sort`, and dense accumulation activates only when `items.size() >= vocab.size() * n_threads`, avoiding hundreds of MB of sparse clearing on large pools.
- **Cache Chat template compilation**: Cache up to 32 compiled templates by content instead of repeatedly parsing the same Jinja2 source. Messages, dynamic parameters, and rendered output are not cached; sandboxing, assistant masks, and serialization behavior are preserved.
- **Closed byte-alphabet floor for tiny vocabularies**: When `max_vocab_size` is below `259 + reserved special tokens`, the learned-piece budget is floored at all 256 single bytes, preventing extreme vocab caps from dropping high-numbered fallback bytes and breaking lossless UTF-8 encoding.

</details>

## [0.9.0] - 2026-12-04

Added word-boundary calibration and simplified training APIs.

<details>
<summary>Full release notes</summary>

### Algorithm & Training
- **Explicit boundary calibration for BNLM (BOW/EOW Calibration, `boundary_calibration=True` by default)**: Classic BNLM fixes legal transitions at $`T_{u,v}=0`$ and scores token starts with the unconditional byte frequency $`\log p(c_i)`$, which glues cross-word phrases and leaves vocabularies under-filled on single-domain corpora. Inspired by the end-of-word generative model (Eq. 4) and hierarchical backoff in Goldwater et al. (2006):
  - **Generative refinement**: Keeps the $`n`$-state Viterbi recurrence unchanged while refining $`E(i,0)`$ to the token-initial distribution $`\log p_{\text{bow}}(c_i)`$ and the cut/continue transitions to $`\log q(h_u)`$ and $`\log(1-q(h_u))`$;
  - **Analytic cross-model calibration**: Runs classic two-pass BNLM and prunes an intermediate Unigram vocabulary $`V_0`$ at the largest target size, then analytically estimates a Dirichlet-smoothed BOW distribution and **hierarchical suffix-backoff EOW** probabilities $`q(h)`$ over $`V_0`$ (no extra corpus scan, avoiding the positive-feedback trap of raw fragment bootstrapping), followed by a third re-segmentation pass;
  - **Simultaneous gains in compression and BPB** (open held-out sets vs. `0.8.3`): 96 MB (50k) mixed `BPB` **2.9629 → 2.7987 (-5.54%)** and `B/Tok` **4.365 → 4.627 (+6.0%)**; 300 MB (50k) `BPB` **2.8943 → 2.7657 (-4.44%)**; 900 MB (100k) `BPB` **2.7904 → 2.6254 (-5.91%)** and `B/Tok` **4.923 → 5.251 (+6.67%)**; on 32 MB non-Wikipedia single-domain corpora (ZH/EN/JA/RU/Math/Code), `BPB` drops **7%–17%** and `B/Tok` rises **11%–26%**, eliminating the under-filled vocabulary bottleneck (competition code fills all 50k slots with `B/Tok` **5.21 → 6.55**); on 10 GB, the 50k / 100k / 150k / 200k tiers improve `BPB` by **2.29% / 3.91% / 4.79% / 5.58%** (200k reaches **2.4954** with `B/Tok` **5.558 → 5.837**);
  - **Training cost & zero inference changes**: 96 MB training takes **6.66 s** (**910 MB** peak RSS); multi-size export calibrates once at the largest tier (costing only 0.15%–0.22% BPB at 50k on 96 MB / 300 MB); exported models remain pure Unigram vocabularies with identical inference speed, format, and perfect sampling. Passing `boundary_calibration=False` reproduces `0.8.3` training bit-for-bit.
  - **SP baseline fairness expansion (default vs. compression-tuned side-by-side)**: Following a hyperparameter ablation, `docs/run_benchmark.py` now benchmarks both **default** SP split settings (`sp_unigram_default` / `sp_bpe_default` / `sp_bpe_raw_default`) and **compression-tuned** settings (`sp_unigram` / `sp_bpe` / `sp_bpe_raw`, enabling `split_by_unicode_script=False, split_by_number=False, allow_whitespace_only_pieces=True, max_sentencepiece_length=36, treat_whitespace_as_suffix=True`) by default. Tuning lifts SP-BPE Mixed B/Tok by 31% and SP-Unigram by 36%; tuned SP-BPE-Raw surpasses BytePiece on mixed compression (96 MB `4.892` vs. `4.627`), and SP-Unigram leads BPB on small single-domain corpora, while BytePiece `0.9.0` retains the **lowest Mixed BPB across the 96 MB–900 MB mixtures (`2.7987 / 2.7657 / 2.6254`)** and trains **12.4–21.9× faster** than tuned SP-Unigram (saving 1.5–6.8 GB of peak RSS).

### API Simplification (Breaking Changes)
- **`Trainer` returns `Tokenizer` directly**: `Trainer.train()` no longer caches intermediate count dicts (`trainer.pieces`); it returns a ready-to-use `Tokenizer` (or `list[Tokenizer]` for multiple sizes, also stored in `trainer.tokenizers`). Removed `Trainer.to_tokenizer()`, `Trainer.save()`, and `Trainer.dump()`.
- **Unified saving via `Tokenizer.save()`**: Renamed `Tokenizer.save_binary()` to `Tokenizer.save()`. By extension (or `format=`), it writes either the native `.bpk` binary (prebuilt Trie + all added tokens, bit-exact, millisecond `mmap` loading) or **human-readable JSON** (standardized on the `.json` extension or `format='json'`, `{base64_piece: [id, text, probability]}` for inspecting learned tokens in a text editor; all pretrained archives under `models/` now contain `.json` files, while legacy `.model` files are still auto-detected by content on load).
- **External frequency import via `Tokenizer(..., prune=True)`**: Removed module-level `convert_to_bytepiece()`. Passing a `{word: count}` dict with `prune=True` automatically eliminates wasted Unigram pieces and adds all 256 single-byte fallbacks.
- **Removed Python-shadowed C++ `CoreTokenizer.from_bytes`**: Python's `Tokenizer.from_bytes()` is unchanged.

### Optimizations & Hardening
- **Strict determinism across Python & NumPy versions**: Log-probability normalization when building a `Tokenizer` from counts or JSON now uses the standard library's `math.log` (the same `libm` log as C++ `std::log`, with exact arbitrary-precision summation for integer counts) instead of `np.log`. This permanently eliminates the 1-ULP rounding drift between NumPy 1.x and 2.x that could flip tie-broken segmentations: trained models, JSON loads, and `.bpk` loads are now bit-for-bit identical on the same platform (differing from `0.8.x`'s `np.log` only by ≤1 ULP, while pure-C++ vocabularies and counts remain bit-identical to `0.8.3`).
- **Lock-free per-order EOW tables & dead-state skipping**: `calibrate_boundaries` stores EOW entries in per-order tables `eow_len[1..n]`, reading only finalized lower-order tables during ascending construction to eliminate cross-shard races; `log(q)` and `log1p(-q)` are packed as two `float`s in a `uint64_t`; the DP skips hash lookups for `NEG_INF` dead states, and `FlatU64Map::find` now guards empty tables. Classic and calibrated DP transitions share a unified loop; calibration always covers all 256 single bytes; the internal C++ trainer is consolidated from the stateful three-method `CoreTrainer` into a single stateless `_core.train` function whose lexical scopes (RAII) release the unpruned candidate arena and N-gram tables before re-segmentation and final pruning to lower peak memory; Python's `_Corpus` automatically labels each pass's progress bar, and `docs/run_benchmark.py` adds `--no-boundary-calibration` for ablations.
- **Tests & documentation**: `test_regression.py` locks SHA256 anchors for both classic two-pass (`0.8.3`) and calibrated three-pass modes; `test_audit_round2.py` cross-checks classic and calibrated BNLM (incl. >8 KB windows) bit-for-bit against a pure-Python mathematical reference; `test_all_params.py` and the pure-C++ LeakSanitizer harness cover boundary calibration; bilingual docs (`algorithm`, `implementation`, `guide`, `benchmarks`, `README`) document the derivations and open-corpus results.
- **Benchmark script robustness**: `docs/run_benchmark.py`'s `TreeRssMonitor` falls back to kernel `resource.getrusage` peak RSS when `/proc` or `psutil` is unavailable; SP-Unigram's underflow retry now bounds streaming chunks to at most 32 lines and 2 KB (split at safe UTF-8 boundaries), preventing pathological single-thread lattices on multi-KB single-line Wikitables/code.

</details>

## [0.8.3] - 2026-11-30

Pruned by deletion loss and expanded evaluation.

<details>
<summary>Full release notes</summary>

### Algorithm & Training
- **Vocabulary truncation upgraded to the exact deletion-NLL criterion ($`\Delta\mathrm{NLL}`$)**: Truncation beyond `max_vocab_size` no longer cuts by raw frequency in one shot. For each candidate piece, the best alternative segmentation is found with its whole-piece edge forbidden, and the exact total NLL increase $`\Delta\mathrm{NLL}(w)`$ from deleting it (including subword count transfer and global renormalization) is evaluated. Pieces are kept in descending $`\Delta\mathrm{NLL}`$ over 4 geometric rounds with per-round count redistribution:
  - **Lower BPB at every scale**: Mixed BPB drops from **2.9798 → 2.9629 (-0.57%)** at 96 MB (50k), **2.9311 → 2.8943 (-1.26%)** at 300 MB (50k), and **2.8069 → 2.7904 (-0.59%)** at 900 MB (100k); on 10 GB, the 50k / 100k / 150k / 200k tiers improve by **2.21% / 1.48% / 1.13% / 0.91%** (50k reaches **2.8103**), with simultaneous gains across ZH, EN, and Code;
  - **Full slot utilization & speed**: Progressive redistribution eliminates newly redundant pieces, filling target vocabularies exactly (e.g., 50,000 / 100,000); training takes **3.14 s** at 96 MB (**957 MB** peak RSS), **7.82 s** at 300 MB, and **22.65 s** at 900 MB;
  - **Metric trade-off**: Prioritizing BPB shifts a small fraction of slots from short symbol pairs with very cheap subtokens (e.g., `'= '`) toward longer words with costlier subtokens, slightly trimming compression (`B/Tok`) versus `0.8.2` (96 MB mixed 4.467 → 4.365; 900 MB 5.019 → 4.923) while remaining well ahead of all baselines;
  - **Regression anchor fix**: Restored `LEGACY_SHA256` in `test_regression.py` to `477be14c...` (the `np.log` JSON-loading path; an intermediate commit had mistakenly recorded the `std::log` hash, which differs only on a 1-ULP `ppp` tie).

### Optimizations & Simplifications
- **Faster, leaner pruning & loading**: `retokenize_counts` and `deletion_costs` share `build_unigram_trie`; the miniature DP uses a uniform Trie-stepping loop with leaner backpointer buffers and guards against no-op rounds at `target+1`. `TokenizerCore::init` drops redundant Trie re-initialization (~14% faster 200k JSON loading); special-token lookup uses a transparent-comparator `std::map` with zero-allocation `string_view` queries; removed the Python-shadowed C++ `get_special_tokens`.
- **Self-contained tests & cross-validation**: Removed the assertion-free `tiktoken` demo from `test_special_fix.py`; added a pure-Python mathematical reference cross-check for exact deletion-NLL pruning in `test_audit_round2.py` (duplicate subwords, `target+1` boundary, >255-byte pieces, multi-size export).

### Evaluation & Documentation
- **Established dual evaluation metrics: compression + `BPB`**: Compression ratio is labeled **`B/Tok` (Bytes-Per-Token, higher is better)** in tables, joined by cross-entropy code length **`BPB` (Bits-Per-Byte, labeled `Bit/B`, $`-\frac{1}{L}\sum_i \log_2 p(w_i)`$, lower is better)**. `docs/run_benchmark.py` reports held-out compression and BPB for all trainable models—both Unigram and BPE (BPB is skipped in randomized-sampling mode; pretrained `tiktoken` without public training data reports compression only):
  - **Unigram models**: Use native generative log-probabilities, excluding sentinel-`0.0` special tokens and SP `<0xXX>` placeholders, renormalized by $`\ln Z`$ (removing SP/HF's post-pruning truncation penalty), and matching SentencePiece's internal per-character `<unk>` lattice cost exactly;
  - **BPE models** (`sp_bpe`, `sp_bpe_raw`, `hf_bpe`): Fit empirical token frequencies on the training split outside the training timer (first-order empirical entropy), charging zero-count shadowed "ghost tokens" `min_logprob - 10` and reporting fit diagnostics;
- Updated Chinese & English `benchmarks` and `README` docs with dual-metric comparisons (including BPE vs. Unigram compression/BPB divergence and the English rank inversion), 50k–200k vocabulary scaling on a 10 GB open corpus, fair newline-preserving SP BPB at 900 MB, and an open-vocabulary `<unk>` & renormalization sensitivity audit (`algorithm` docs now also note BytePiece's closed byte-level normalization).

</details>

## [0.8.2] - 2026-11-29

Allowed pieces to span line breaks and decoded whole segments at inference.

<details>
<summary>Full release notes</summary>

### Algorithm & Compression
- **Removed hard newline boundaries: coalescing training windows + exact full-segment inference**:
  - **Cross-line tokens**: `\n` is no longer a forced chunk boundary and participates like any ordinary byte, allowing cross-line structures such as `:\n    ` and `\n    if ` to merge naturally while eliminating fragmented `line-end + \n` pieces and glued indentation.
  - **Training windows**: Whole documents are streamed without length pre-chunking, while BNLM internally coalesces all `ord` states back to a token start within 8 KB windows (doubling if not yet coalesced). Markov memorylessness guarantees mathematical equivalence to unwindowed BNLM while capping `routes` at ~48 KB per thread.
  - **Full-segment exact inference**: A 512 B score ring buffer + 1-byte length backpointers (auto-fallback to 4-byte nodes when `max_len > 255`) decode entire segments at once (falling back to windows only beyond 1 GB to prevent `int32_t` overflow). Both deterministic and randomized decoding are strictly equal to full-length unbounded solutions, and legacy vocabularies encode bit-for-bit identically to `0.6.3`. DP workspace on ultra-long newline-free inputs drops from 12 bytes/byte in `0.8.1` to **1 byte/byte** (768 MB → **64 MB** on a 64 MB string), reaching **126.4 MB/s** single-threaded.
  - **Measured gains** (1:1:1 ZH/EN/Code open mix, 32 threads vs. `0.8.1`): at 96 MB (50k), mixed compression **4.417 → 4.467 B/Tok (+1.13%)**, Code **4.731 → 4.820 (+1.9%)**, training **3.77 s / 930 MB**; at 300 MB (50k), training ~10 s → **8.20 s**, mixed compression **4.532 → 4.618 (+1.9%)**, Code **4.980 → 5.148 (+3.4%)**; at 900 MB (100k), training **24.36 s**, mixed compression **5.019**. Single-thread deterministic ZH/EN/Code throughput **53.6 / 26.5 / 33.8 MB/s** (measured under ~50% background host load; ~60 MB/s ZH when idle); randomized sampling (`alpha=0.2`) reaches **28.8 / 9.6 / 8.9 MB/s**, preserving exact full-length Boltzmann sampling and cross-thread reproducibility.

### Changed
- **Unified the missing N-gram penalty to `-1000.0`**: Removed the conditional split between `-1000.0` and $`-\infty`$ based on `ensure_unicode`; missing N-gram lookups now uniformly return `-1000.0`. With `ensure_unicode=False`, starting a single-byte token always dominates crossing a missing N-gram (even accounting for higher-order context loss at any realistic corpus scale), so training results are bit-for-bit identical to `0.8.1`. Simplifies `ShardedNGramModel::lookup` and `bnlm_count_chunk` via the named constant `MISSING_NGRAM_PENALTY`.
- **Pipeline & export simplifications**: Added a 4 MB batch byte cap (`kBatchBytes`) to bound queue memory on large-document corpora; removed the unused legacy `normalize` helper; HF export (`to_hf_tokenizer`) drops `\n+` pre-tokenization in favor of plain regex-free `ByteLevel`.

</details>

## [0.8.1] - 2026-11-28

Fixed segmentation of rare UTF-8 characters.

<details>
<summary>Full release notes</summary>

### Fixed (Algorithm)
- **Fixed BNLM rare-character DP dead paths when `ensure_unicode=True`**:
  - **Issue**: Previously, when a multi-byte character's internal N-grams were pruned below `min_count` while `ensure_unicode=True` forbade starting a token at its continuation bytes, all DP states at that position became $`-\infty`$, degrading the rest of the line into single-byte fallback (~88.6% of documents affected on WuDao 10k at `min_count=32`).
  - **Fix**: With `ensure_unicode=True`, **missing N-gram lookups now receive a finite penalty of `-1000.0`** (structural $`-\infty`$—illegal state jumps, out-of-context states at chunk starts, and the continuation-byte start ban—remain unchanged), and state 0 is allowed at chunk starts to tolerate raw `bytes` with orphan continuation bytes. DP paths never die; rare characters traverse as whole-character candidates and are pruned naturally by `min_count`, keeping 100% of multi-byte pieces valid Unicode.
  - **Compatibility**: `ensure_unicode=False` training remains bit-for-bit identical to `0.6.3` / `0.8.0`. Tokenization inference is unchanged—loading older models yields zero encoding mismatches.

### Performance & Compression
- **Higher compression** (identical corpora & hyperparameters vs. `0.8.0` with `ensure_unicode=True`):
  - WuDao 10k (~20 MB, target 50k, `min_count=32`): learned vocabulary grows from 14,103 to 27,404 pieces; true held-out (docs 10,000–15,000) ZH compression **4.126 → 4.753 B/Tok (+15.2%)** *(erratum: the previously reported `4.193 → 4.869` accidentally measured the first 5,000 training docs because `zip(range(10000, 15000), f)` on a reopened file did not skip the first 10,000 lines)*;
  - Open 96 MB mix (50k, `min_count=16`): ZH **4.330 → 4.360**, Mixed **4.410 → 4.417 B/Tok**;
  - Open 300 MB mix (50k, `min_count=16`): ZH **4.255 → 4.285**, Mixed **4.523 → 4.532 B/Tok**.
- **Faster perfect sampling**: Algebraic simplification replaces 2 `exp` calls + 1 division per candidate edge with 1 `exp` + multiply-add, speeding up single-thread sampling by **13%–25%** (reaching **29.8 / 10.2 / 9.7 MB/s** on ZH/EN/Code, **4.4–6.0×** SP `0.2.3` full-lattice sampling).

### Documentation & Examples
- Replaced the quickstart in `README` and `docs/guide.md` / `guide_en.md` with a 4-sentence diverse mini-corpus that cleanly segments into `['今天', '天气', '不错']`; removed the misleading `* 50` duplicated-sentence example and documented why context diversity matters for BNLM.
- Updated Chinese and English `algorithm`, `implementation`, and `benchmarks` docs with pre/post-fix and `ensure_unicode` ablation results.

### Build & Release
- Standardized `MACOSX_DEPLOYMENT_TARGET=11.0` in CI (removed hardcoded `-mmacosx-version-min=10.14` from `setup.py`, fixing `delocate-wheel` failures on macOS 15 Intel runners).
- Focused Windows prebuilt wheels on `AMD64` (dropped experimental `win_arm64` cross-compilation that failed in `delvewheel repair`).
- Enabled automatic PyPI publishing on `v*` tag pushes with `skip-existing: true` for safe re-runs.

</details>

## [0.8.0] - 2026-11-28

Moved to C++17 and removed Cython and pyahocorasick.

<details>
<summary>Full release notes</summary>

### Core Engine & Dependencies
- **Migrated to a built-in C++17 engine**, **completely removing `pyahocorasick` and `Cython`**. Runtime dependencies are only `numpy` and `tqdm`; building from source requires only a C++17 compiler (supports Python 3.8–3.14).
- **Tokenization engine**: Replaced the Aho-Corasick automaton with an XOR-addressed **Double-Array Trie**, featuring an L1 root lookup table, a separate `fwd_score` array, main/tail split scanning, and scratch-free backtracking directly emitting token IDs. Deterministic Viterbi and perfect sampling share a compile-time template (`SplitMix64` + reservoir sampling).
- **Training engine**: Bounded single-producer/multi-consumer thread pipeline (releasing the GIL), $`1 \sim 7`$-byte N-grams packed into single `uint64_t` keys in open-addressed flat hash maps, thread-local buffers flushed into 256 shards, register-level BNLM recurrence, and parallel Double-Array Trie re-tokenization pruning—fully deterministic regardless of thread count.

### Performance vs. `0.6.3` (96 MB open mix, 50k vocab, 32-way parallelism)
- **Training**: **75.38 s → 3.14–3.60 s (~20.9× faster)**; process-tree peak RSS **42.4 GB → ~890 MB (1/48)**; identical compression to `0.6.3` under identical settings (**4.410 B/Tok** mixed).
- **Tokenization**: Single-thread ZH **3.9 → 57.1–60.3 MB/s (~14.6× faster)**, **79.5 MB/s** on long ZH docs; 32-thread zero-copy NumPy API `encode_batch_flat` reaches **610–657 MB/s**.

### Added Features
- **Model storage & serialization**: Compact `.bpk` binary format (`BPC20002`) with zero-copy `mmap` loading in ~1.55 ms (50k vocab); native `pickle` support; `save_pretrained` / `from_pretrained`.
- **Special tokens**: Orthogonal `atomic × special` flags (`AddedToken` with `lstrip`/`rstrip`), `allowed_special` / `disallowed_special` / `split_special_tokens` matching and injection defense, ID collision guards with atomic rollback, and training-time `special_tokens` ID reservation.
- **Downstream pipelines**: `TemplateProcessor` for single/pair sequences, `FIMProcessor` (PSM/SPM), Jinja2 / Callable chat templates with native `{% generation %}` SFT assistant masks (`assistant_masks`).
- **Structured outputs**: Char-level and byte-level offset mapping (NFC-aligned), left/right truncation and sliding-window overflow (`stride`), padding with `pad_to_multiple_of`, `attention_mask` / `token_type_ids`, NumPy / PyTorch tensors, multithreaded `encode_batch` / `tokenize_batch`, and zero-copy `encode_batch_flat`.
- **Streaming decoding**: `IncrementalDecoder` / `decode_stream` buffering incomplete UTF-8 tails for autoregressive LLM generation.
- **Ecosystem export**: Lossless export to HuggingFace `tokenizer.json` (`to_hf_tokenizer` / `convert_to_hf`), `PreTrainedTokenizerFast` (`to_transformers`), and SentencePiece (`convert_to_sentencepiece`).

### Benchmarks, Tests & Documentation
- Added a one-command reproducible benchmark script (`docs/run_benchmark.py`) on HuggingFace Chinese/English Wikipedia and GitHub Python.
- Established 10 test suites (51-group parameter matrix, 13,000 fuzz iterations, perfect-sampling statistical exactness, SHA256 regression anchors) plus ASan + UBSan / LSan / TSan stress runners.
- Bilingual Chinese & English documentation across `README`, `guide`, `algorithm`, `implementation`, `benchmarks`, and `tests/README`; `cibuildwheel` cross-platform wheel CI with PyPI OIDC publishing.

</details>
