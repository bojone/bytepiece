[Home](../README_en.md) · [Guide](guide_en.md) · [Algorithm](algorithm_en.md) · [Implementation](implementation_en.md) · [Benchmarks](benchmarks_en.md) · [Models](../models/README_en.md) · **Changelog** · [Tests](../tests/README_en.md) &nbsp;|&nbsp; [中文](CHANGELOG.md)

# Changelog

## [1.0.3] - In Development

The changes below are on `main` and have not been released yet. Published benchmark tables remain anchored to [1.0.2](https://github.com/bojone/bytepiece/tree/v1.0.2).

### Training memory and platform compatibility

- **Pair-table allocation.** Switched `MergeRanking::Pairs` to the existing `BigVec` allocator to reclaim large Grow sorting buffers retained in per-thread allocators, lowering higher-order training peak memory with bit-identical exported models.
- **Training scan and order-1 LOO speedups.** Added branchless Viterbi forward transitions and packed 8-byte traceback records (`TrackLen`) for training scans in `bytepiece/_core.cpp`, per-worker dense `V×V` pair-count slabs for small-vocabulary early Grow rounds, generation-stamped per-document deduplication in `unigram_loo`, and portable `-fno-math-errno -fno-trapping-math` flags on non-Windows builds, speeding up 900 MB Grow and order-1 training by ~13%–15% with byte-identical `.bpk` models.
- **Packed branchless Viterbi, lock-free shard staging, and off-GIL prep pipeline.** Switched training Viterbi forward scans in `bytepiece/_core.cpp` to explicit branchless bitmask selection, 32-bit packed `(node<<8)|len` traceback records, and flat per-window score arrays; replaced locked hash pair-table flushes with lock-free per-worker shard staging and shard-exclusive parallel merging fused with `WordStats`-precomputed, exact upper-bound-pruned `MergeRanking` (with tail-verified fallback); and moved conservative UCD-15.0 NFC checks and PEP-393 UTF-8 encoding onto worker threads off the GIL. On 16-core 900 MB workloads this further speeds up order-1 training by **15.1%** (`1.177×`) and higher-order training by **2.5%–3.8%** with byte-identical `.bpk` models.
- **Integer width handling.** Parsed integer arguments and thread counts as `int64_t` (`PyLong_AsLongLong`) before clamping, fixing Windows LLP64 width differences.

### Higher-order dependency contract

- **Version and symbol validation.** Tightened `Trainer._build_anygram_config` version parsing for `any-gram>=0.2.0`, rejecting missing or non-release version strings and missing native callback symbols; added C++ `static_assert` signature checks and probe/pruning fault-propagation tests.

### Packaging, tests and documentation checks

- **Tiered CI.** Split workflows across pull-request sdist tests, three-platform CPython 3.12 wheel checks on `main`, full five-platform 42-wheel matrices plus Linux Python 3.8 source-install tests on manual runs and version tags, and tag-only PyPI publishing.
- **Benchmark verification.** Clarified historical split-scoring timings versus the combined `ag_bp_splits_v1` callback in the benchmark docs; extended `tests/test_docs.py` to check bilingual table parity, CSV recomputation, cross-table model digests and pruning-chart labels.

## [1.0.2] - 2026-12-31

### Upgrading from 1.0.1

`Trainer` adds a boolean option, `cache=True`. **Only higher-order Prune uses the document-prefix cache by default.** Set `order` to an integer from `2` through `2**31 - 1` for a finite higher order, or to `'inf'` for unbounded order.

**Error handling in higher-order training.** If any-gram fitting or scoring fails, `train()` stops and raises a `RuntimeError` identifying the growth probe or pruning stage. Previously, a scoring failure during pruning triggered a fallback to unigram pruning.

| Goal | What to do |
| :--- | :--- |
| Keep the default unigram pruning | Keep `order=1`. The built-in scorer ignores `cache` and runs without any-gram. |
| Use the new higher-order defaults | Run `pip install -U "bytepiece[high-order]"` to install `any-gram>=0.2.0`. Your existing higher-order configuration will use the cache. |
| Score with the new base model alone | Set `cache=False`. For example, with any-gram 0.2.0, `Trainer(order='inf', cache=False)` uses the 0.2.0 base model at unbounded order. |
| Reproduce the 1.0.1 baseline | Pin both `bytepiece==1.0.1` and `any-gram==0.1.3`. |

### Higher-order pruning with a document-prefix cache

- **Grow: which adjacent pieces should merge?** Grow ranks merges by unigram gain at every order. With `min_compression` alone, the stopping probe compares leave-one-document-out losses across rounds once training reaches the target B/Tok. At higher orders, the probe uses the base model at the requested order without the document-prefix cache.
- **Prune: which pieces should be removed?** Higher-order Prune scores deletions for up to two rounds. Leave-one-document-out scoring excludes the current document from the base model's global counts. The cache adds frequencies and suffix matches from the prefix already read. It updates after each prediction and resets at document boundaries.
- **Using the model.** The result is a standard BytePiece Unigram vocabulary. Use the existing tokenization, sampling and export APIs. See the [guide](guide_en.md) for training examples.

### Training and encoding

- **Compression budget.** Unigram pruning uses the actual token count, excluding the smoothing counts for unseen bytes. Each token covers at least one byte, so `min_compression=1` places no limit on pruning.
- **Offsets and response masks.** Source offsets now account for long sequences of combining marks. Response masks use character spans in the original text, ignore empty response spans and can be returned alongside byte offsets. Custom post-processors receive the full sequence before truncation. For offsets or response masks, use `TemplateProcessor` or omit post-processing.
- **Parallel errors.** If thread creation fails or a worker throws an exception during training, pruning or batch encoding, BytePiece joins the running threads before reporting the error to Python.

### Higher-order evaluation

The [evaluation script](../benchmarks/eval_high_order.py) reports BPB with and without the cache on the same tokenization of the held-out set. To compare pruning methods, keep the evaluator version, order and cache setting fixed. See the [benchmarks](benchmarks_en.md#21-higher-order-pruning).

- Split statistics appear only with `--audit`. Candidates are ordinary multibyte pieces observed when the tokenizer re-encodes the training set. Each must have a valid split into other ordinary pieces. Both modes estimate the change in leave-one-document-out cost at unbounded order. A negative delta favors the split.
- `--dedup-eval` counts each distinct NFC-normalized document once across all evaluation files. Both the held-out metrics and the boundary stability samples requested with `--stability-docs` use these deduplicated documents.

## [1.0.1] - 2026-12-22

### Upgrading from 1.0.0

`isolate_digits` now takes a nonnegative integer or `'inf'` and rejects `True` and `False`. It applies only to ASCII digits `0`–`9`. Chunk boundaries determine whether digits can merge with other text. The length cap determines how many digits a piece can contain.

| `isolate_digits` | Training chunks | Maximum length of a digit piece |
| :--- | :--- | :--- |
| `0` (default) | Treat digits like other text | `max_piece_length` |
| `1` | Give each digit its own chunk | 1 digit |
| `k >= 2` | Separate digit runs from other text | `min(max_piece_length, isolate_digits)` digits |
| `'inf'` | Separate digit runs from other text | `max_piece_length` |

- `max_piece_length` accepts a positive integer or `'inf'` and defaults to `36`. To remove the limit, replace `None` or `math.inf` with `'inf'`. Other floats are also rejected.
- When you reuse a `Trainer`, every `train()` call rereads and validates `max_piece_length`, `isolate_digits` and `order`.

### Features, Fixes & Performance

- `split_training_chunks` splits on runs of ASCII digits. When merging within a run, Grow checks both the digit limit and the byte limit.
- With `min_compression` alone, the unigram Grow stopping probe now subtracts the current document's token count from the denominator of the leave-one-document-out probability.
- Fixed `attention_mask` for unpadded batches. If several rows fail during multithreaded batch encoding, the error identifies the row with the lowest input index.
- Batch encoding caches the hardware thread count, writes flat offsets directly and chooses the number of copy threads by output size in bytes. `decode_batch` reuses its string buffer and shares decoding logic across Python sequences and integer buffers.

<details>
<summary>Core refactoring, tests and documentation</summary>

### Architecture Refactoring

`bytepiece/_core.cpp` now separates the C++17 algorithms from the Python bindings. Its nine chapters follow dependency order: foundations, segmentation, tokenizer model, corpus traversal, vocabulary growth, constrained pruning, leave-one-out scoring, training schedule and CPython bindings.

- **Segmentation and storage.** `Viterbi`, perfect sampling (`SamplePath`) and `alt_viterbi_split` share `forward_scores` and `traceback`. To split an `n`-byte piece, the last routine caps edge length at `n - 1`. Writing and zero-copy loading of `.bpk` files share `BinLayout`.
- **Traversal and merging.** `CorpusReader::scan` handles RAM slabs, `pread` spill files and streams. `PairRun` counts non-overlapping occurrences the same way for byte pairs in round 0 and piece pairs later. Dense and sharded tables share `MergeRanking::score`.
- **Pruning and scheduling.** Both pruning paths use `DeletionCost`, `PruneTarget`, `PruneRanking` and `solve_prune` to represent costs, allocate budgets and check nested splits. `TrainingTier` and `TrainingPlan` schedule multi-size exports and compression probes.

The Python changes span `pipeline.py`, `tokenizer.py`, `trainer.py` and `converters.py`:

- `_Options`, `_Encoded` and `_Pipeline` give single texts, pairs and batches a common path for offset alignment, templates, sliding-window truncation, padding, masks and tensor packing. `Tokenizer` exposes the model API and dispatches to native fast paths.
- `_assign_ids`, `_number_pieces` and `_available_ids` assign IDs to built-in tokens, registered tokens and ordinary pieces. `_int_or_inf` validates the three integer-or-`'inf'` options. The SentencePiece, Hugging Face and Transformers exporters use `_iter_pieces` to read pieces in the same order.

**Tests and documentation**

- Native C++ reference tests in `tests/test_core.cpp` check tie-breaking, traceback direction, unigram leave-one-out denominators and per-piece terms, deletion loss with repeated subpieces, and multi-size scheduling. They also enumerate pruning choices on small vocabularies.
- Evaluation scripts moved to `benchmarks/`. Both implementation guides (`implementation.md`, `implementation_en.md`) follow the new chapters, and `test_docs.py` checks them against the source outline.

</details>

## [1.0.0] - 2026-12-17

`Trainer` introduced leave-one-document-out scoring to select pieces for deletion. `order` sets the prediction order used in pruning. In addition to capping vocabulary size, you can set a minimum number of bytes per token (B/Tok) on the training set.

| Goal | Configuration |
| :--- | :--- |
| First-order pruning with a vocabulary cap | `Trainer(max_vocab_size=64000)` |
| Higher-order pruning with a vocabulary cap | `Trainer(max_vocab_size=64000, order='inf')` |
| Compression floor only | `Trainer(min_compression=4.0, order='inf')` |

### Upgrading from 0.9.x

- Load existing models directly. For retraining, `order` now selects the language model order for pruning. The old BNLM option had a different meaning. Higher-order training in 1.0.0 requires `any-gram>=0.1.3` and checks the version and C API at startup.
- Remove `batch_size` from calls to `Trainer.train()`. The new signature is `train(texts, workers=1, verbose=True)`. The trainer batches automatically using `kBatchDocs = 1000` and `kBatchBytes = 4 MiB`.
- Replace `Tokenizer(..., prune=True)` with `Tokenizer(..., drop_dead=True)`.

[Guide](guide_en.md) · [Training algorithm](algorithm_en.md#3-grow-and-prune) · [Results](benchmarks_en.md#21-higher-order-pruning)

<details>
<summary>Algorithm, training budgets and held-out results</summary>

**How much does deleting a piece change prediction cost?** `Trainer(order=..., min_compression=...)` estimates that change from leave-one-document-out statistics on the training set. Evaluation compares bits per byte (BPB) on a separate held-out set. Lower BPB means lower prediction cost. Higher B/Tok means fewer tokens for the same text.

- **Unigram.** The built-in scorer computes the in-sample change after redistributing counts to subpieces and renormalizing globally. It then approximates the leave-one-out effect. For a snapshot count $`f_0`$ and a contribution $`\Phi_{\text{LOO}}(w)`$ accumulated by document, the correction is $`\delta\Phi(w)=\min(0,\Phi_{\text{LOO}}(w)-f_0\ln f_0)`$. Pieces concentrated in one document become more likely to be pruned.
- **Higher orders.** Grow still uses unigram merge gains. Prune uses any-gram to estimate the change in cost if every occurrence of a piece is replaced by its alternative split. It divides the deletion quota and token budget among the remaining rounds, with up to two rounds of scoring.
- **Output.** Multi-size exports share Grow. In tests for this release, each exported model matched a standalone run bit for bit. The resulting BytePiece Unigram models use the existing file format, inference algorithm and perfect sampler.

**How do the budgets control vocabulary and sequence length?** Let $`B`$ be the training bytes, $`T`$ the resulting number of tokens and $`K`$ the piece budget after reserving IDs. Training aims to reduce prediction cost at the chosen order within the specified budgets.

- `max_vocab_size` imposes $`|V|\le K`$. `min_compression=C` targets $`B/T\ge C`$. If the two conflict, the trainer prioritizes the vocabulary cap and then tries to raise compression.
- With `min_compression` alone, Grow starts comparing leave-one-document-out losses once it reaches the target. At the first increase, it sets an export threshold allowing about two more rounds at full growth, capped at $`2^{20}-1`$ ordinary pieces. Pruning determines the final vocabulary size.
- All orders use `solve_prune` to price extra tokens through a one-dimensional dual search. `eval_nested_inc` masks the proposed deletions together in a trie and checks the extra tokens needed for nested splits. Measure actual B/Tok by re-encoding whole documents. See [Algorithm](algorithm_en.md) §§3.3–3.5.

**Held-out results for 1.0.0.** The higher-order experiments used any-gram 0.1.3. The suffix on BPB indicates the evaluation order.

- Unigram pruning yielded higher B/Tok and lower BPB than 0.9.4 on the 96, 300 and 900 MB runs. In a separate comparison of pruning orders on 900 MB with a 64k cap, it reached 4.985 B/Tok and 2.7346 BPB-1.
- Relative to `order=1`, pruning at unbounded order reduced mixed BPB-∞ by 5.04% on 300 MB (32k cap) and 5.81% on 900 MB (64k cap). On 900 MB, BPB-∞ was 1.6082 overall and 1.1950 on code (down 7.43%). In the same comparison, `order=6` yielded 1.6423 mixed BPB-6.
- On 300 MB with only a training compression floor of `C=4.0`, `order=1`, `order=3` and `order='inf'` gave the lowest BPB-1, BPB-3 and BPB-∞ in this comparison, respectively. Pruning at unbounded order also gave slightly lower BPB-6 than `order=6`.
- On 900 MB with `min_compression=4.0, order='inf'` and no vocabulary cap, the vocabulary had 35,467 entries. B/Tok was 4.048 on the training set and 3.878 on the held-out set. Held-out BPB-6 was 1.6472 and BPB-∞ was 1.6257. Both were lower than for the third-party 64k vocabularies and the roughly 200k `tiktoken` vocabulary in this comparison.

</details>

<details>
<summary>Fixes, performance and tests</summary>

**Correctness**

- Fixed positional argument offsets in `CoreTokenizer.decode` and `decode_batch`. `unigram_decode` skips unreachable states and handles traceback in nonfinal windows when pieces are very long.
- `encode_stream` merges streamed batches in increasing `batch_idx` order, so results are independent of thread completion order. Iterator exceptions and `pread` errors on temporary files propagate to the caller.
- `_core.train` validates `anygram_config`. `Tokenizer` rejects `bool` as an integer count. The fallback in `tests/test_regression.py` no longer passes the obsolete `min_count` argument when cached data is unavailable.

**Performance.** The following changes preserved bit-for-bit output in the comparison tests.

- Aligning `PackedPairMap` and the 256 shard lock structures to 64-byte cache lines reduced false sharing. Thread-local tables grew to 2 MiB. Grow ran 6%–14.6% faster in unigram and higher-order training.
- `decode` and `decode_batch` can read contiguous one-dimensional integer buffers without copying, including NumPy `int32`, `int64`, `uint32`, `uint64`, `array.array` and `memoryview`. Throughput for `int32` rose from 19.7 to 82.0 million tokens/s (4.2×), with single-threaded batch decoding at 271.1 MB/s.
- When `return_offsets=True` is the only option, C++ computes character offsets directly if NFC leaves the text intact. Otherwise it uses the original alignment path. Throughput for `encode_batch(return_offsets=True)` on 32 threads rose from 15.2 to 40.8 MB/s (2.7×).
- `BigAlloc` allocates large arrays via `mmap` or `VirtualAlloc` and returns freed pages to the kernel to reduce `malloc` retention. It supports transparent huge pages on Linux. Peak memory fell 5%–20% at typical sizes: from 2.30 to 1.96 GB on 900 MB with 64k and `order=1`, and from 0.75 to 0.62 GB on 96 MB with 50k.
- `DoubleArrayTrie::build` uses a separate cursor, `multi_free`, for nodes with multiple children. Fewer repeated scans in dense regions cut build time for 500k pieces from 48.3 s to 0.98 s (about 49× faster).
- `encode_stream` reduces counts and $`\Phi_{\text{LOO}}`$ across shards in parallel. With only a compression target, `solve_prune` first selects pieces whose deletion is expected to help, then bisects the Lagrange multiplier.
- On Python 3.9 and later, `Utf8Text::init` uses `PyObject_Vectorcall`, improving inference throughput on non-ASCII text by about 3%–4.6%.

**Interfaces and tests**

- The training procedure took the name Grow-and-Prune. The two pruning entry points are `unigram_prune` and `anygram_prune`, with logs in the form `[Prune (K=..., C>=...)]`.
- The option in `Tokenizer(..., prune=...)` was renamed `drop_dead`, and `_prune_counts` was folded into `_build_items`. External vocabulary pruning moved to `_core.unigram_prune(pieces, max_vocab_sizes=None, ...)`.
- `encode_stream` merges and releases `FlatBatch` buffers across RAM, `pread` and streaming modes. `release_grow_state` frees Grow's memory early. Shared code moved into `run_threads`, `for_each_spill_batch`, `build_vocab_trie` and `finish_export`.
- Adding `tests/test_high_order.py` brought coverage to 12 suites and 69 parameter combinations, included in ASan + UBSan, LSan and TSan stress runs. The bilingual docs cover higher-order scoring, implementation, usage and benchmarks at three training sizes.

</details>

## [0.9.4] - 2026-12-14

Training switched from BNLM to bottom-up Grow-and-Prune. To upgrade, remove `order`, `min_count`, `direction` and `boundary_calibration` from `Trainer`. `Tokenizer` can still load existing `.bpk` and `.json` models.

<details>
<summary>Full release notes</summary>

### Algorithm and training engine

1. **Grow.** Start with all 256 single bytes. Round 0 counts byte pairs directly in a dense `256×256` table. Each later round streams the corpus once, counts adjacent pieces in the Viterbi segmentation and ranks them by unigram merge gain $`\Delta\mathrm{NLL}_{\text{merge}}(u,v)`$. Each round targets 1.5 times the current vocabulary size.
2. **Prune.** For a budget of $`K`$ ordinary pieces, `cpp_prune` selects pieces by the increase in negative log-likelihood (NLL) on deletion when $`|V|\ge 1.5K`$ is first reached. This retired BNLM's 6-gram hash table, pre-segmentation, boundary calibration and bidirectional fusion. See [Algorithm](algorithm_en.md) §3 for the current procedure.
3. **Multi-size export.** For targets such as `[200k, 150k, 100k, 50k]`, each size branches off for pruning at its own $`1.5K_i`$ threshold, reusing that round's full-corpus Viterbi counts. In this release, the exports required no extra corpus scans and matched standalone runs bit for bit.

**Mixed-corpus results.** Compared with the 0.9.3 defaults, all three runs took less time and memory and yielded lower BPB and higher B/Tok.

| Training set | Vocabulary cap | Training time (32 threads) | Peak memory | B/Tok | BPB |
| :--- | ---: | ---: | ---: | ---: | ---: |
| 96 MB | 50k | 3.12 s | 0.61 GB | 4.864 | 2.7277 |
| 300 MB | 50k | 6.86 s | 1.07 GB | 4.925 | 2.7074 |
| 900 MB | 100k | 24.27 s | 2.46 GB | 5.550 | 2.5407 |

The 900 MB run took 18.65 s on 64 threads. Tuned SP-BPE-Raw scored 4.904 and 5.544 B/Tok on the 300 MB and 900 MB runs, respectively.

On 10 GB, exporting four sizes in one run took 213.9 s and peaked at 6.19 GB, 81.6% below 0.9.2. Results on the mixed held-out set:

| Vocabulary cap | 200k | 150k | 100k | 50k |
| :--- | ---: | ---: | ---: | ---: |
| B/Tok | 6.191 | 5.898 | 5.540 | 4.927 |
| BPB | 2.4268 | 2.4778 | 2.5554 | 2.7223 |

**Implementation details**

- With `ensure_unicode=True`, six states govern UTF-8 prefix merges. Characters of 2–4 bytes can form over several rounds. Incomplete prefixes cannot merge into the next character. Before export, unfinished multibyte pieces return their counts to their constituent bytes. Each exported multibyte piece decodes as UTF-8.
- The trainer stores up to 4 GiB of corpus data in fixed 16 MiB slabs to avoid capacity doubling in `std::vector`. It spills larger corpora to a temporary file, removes the directory entry with `unlink` and reads sequentially with `pread` to reduce the impact of resident `mmap` file pages on peak memory (`VmHWM`).
- Training uses windows of up to 16 MiB and collects counts directly during Viterbi traceback. `PackedPairMap` takes 8 bytes per entry. A pigeonhole bound filters candidates within 256 shards. Tests across thread counts and storage modes (RAM, `pread`, streaming) gave bit-identical results.
- For inputs of $`n\le 65536`$ bytes, `unigram_decode` stores `best_node` for constant-time lookup at each traceback step. Throughput rose 6%–9% on one and 32 threads. Longer inputs use a 1-byte `best_len` to save memory.

### API Simplification (Breaking Changes)

In 0.9.4, `Trainer.__init__` retained five options: `max_vocab_size`, `max_piece_length=36`, `isolate_digits=False`, `ensure_unicode=True` and `special_tokens=None`. The internal `_core.auto_min_count` function was removed with BNLM. Tokenization and serialization APIs remained backward compatible.

</details>

## [0.9.3] - 2026-12-07

BNLM added bidirectional pre-segmentation. JSON and `.bpk` can store raw integer counts. When constructing a `Tokenizer` from an in-memory vocabulary, replace `[(piece, count)]` lists with dictionaries.

<details>
<summary>Full release notes</summary>

### Algorithm & Training

`Trainer(direction=...)` selects a scan direction or a way to combine the two directions. Let $`C_L`$ and $`C_R`$ be the left-to-right and right-to-left counts for the same piece.

| `direction` | Calculation |
| :--- | :--- |
| `'l2r'` (L2R, default) | Scan left to right, dividing by prefix counts. Results match 0.9.2 bit for bit. |
| `'r2l'` (R2L) | Scan right to left, dividing by suffix counts. |
| `'bi-am'` (BI-AM) | Arithmetic fusion $`C_L+C_R`$ retains counts from both directions. |
| `'bi-gm'` (BI-GM) | Geometric fusion with Laplace smoothing: $`\lfloor\sqrt{(C_L+1)(C_R+1)}-1\rfloor`$. |

Both directions share a substring count table and the `min_count='auto'` rule. Each runs classic or calibrated pre-segmentation independently, prunes to four times the largest budget and removes redundant pieces. Only then are counts combined for fine pruning by $`\Delta\mathrm{NLL}`$. Bidirectional training takes 5 passes with calibration and 3 without.

**Results relative to L2R.** The training sizes were 96, 300 and 900 MB, in that order. See [Benchmarks](benchmarks_en.md) §6.3.

- BI-AM reduced mixed BPB by 0.58%, 0.52% and 0.32%, giving the lowest mixed BPB of the four modes. Chinese, English and code BPB were each lower than L2R at all three sizes.
- BI-GM satisfies $`f(C,C)=C`$ for equal counts and grows sublinearly for evidence from one direction alone. On Chinese, B/Tok rose 1.14%–1.62% and BPB fell 1.44%–2.14% across the three sizes. Mixed BPB was also lower than L2R at 96 and 300 MB.
- Bidirectional training took about 1.8–1.9 times as long as a single direction. Deferring fusion avoided keeping both raw candidate pools in memory. On 900 MB, peak memory fell from 5,095 MiB with direct merging to 2,920 MiB. On 300 MB, it was below L2R. All modes use the same model structure, inference and sampling procedures.

**Memory and progress logs**

- `ShardedTable::extract()` preallocates the output and frees arrays and string arenas one shard at a time. For a single direction on 900 MB, peak memory fell from 2,774 to 2,659 MiB with bit-identical output.
- Removing the Python `_Corpus` wrapper and `tqdm` left `numpy` as the only runtime dependency. `verbose` passes directly to `_core.train`. Set `verbose=False` to silence the logs.
- The C++ `Progress` helper covers N-gram counting and pruning, pre-segmentation, boundary calibration, `Coarse Prune` and `Fine Prune`. Each stage's `done` line reports elapsed time. Scans also report document counts, MB and MB/s, and pruning reports retained piece counts. Longer stages print an update every 30 seconds.

### Format & Serialization

- In-memory vocabularies for `Tokenizer(pieces)` and `Tokenizer(pieces, prune=True)` must be `{piece: count}` or JSON entry dictionaries. Counts are added when `str` and `bytes` keys map to the same bytes. Paths, file objects and binary buffers are still supported.
- The third field written by `Tokenizer.save('x.json')` again holds integer counts from training or pruning, as in `.model` files from 0.6.3–0.9.1. For floating-point weights or older `.bpk` files without counts, it holds normalized probabilities. Both forms of `.model` and `.json` are readable.
- `.bpk` advanced to `version 3`, adding a `uint64_t` count table after the log scores, about 0.64 MB for an 80k vocabulary. The loader accepts `version 2`. `Tokenizer.piece_count(piece)` returns the raw count or `0` if unavailable.
- For integer counts, loaders compute scores with `math.log(c) - math.log(sum(c))` to avoid `exp → log` round-trip error. Exporting from training, `.bpk`, `pickle` or JSON produces identical JSON. Round trips between JSON and `.bpk` preserve pieces, IDs, counts and bit-identical log scores.

</details>

## [0.9.2] - 2026-12-07

`Trainer(min_count='auto')` became the default. `min_count` applies only to BNLM N-gram counts. Candidate piece pruning dropped the separate count cutoff.

<details>
<summary>Full release notes</summary>

### Algorithm & Training

After the first counting pass, the trainer uses corpus size $`N_0`$ and target vocabulary size $`K`$ to set $`m=\mathrm{round}\big(\max(2,\sqrt{N_0/K})\big)`$. The threshold falls back to 2 on small corpora and requires no extra scan.

This empirical rule draws on the signal-to-noise trade-off in candidate generation, the number of surviving N-grams $`D(N_0,m)\propto N_0^a/m^b`$ and Heaps' law $`K\propto D^c`$. See the [derivation](https://kexue.fm/archives/12042) and [Benchmarks](benchmarks_en.md) §6.3 for the ablations.

Coarse pruning halves the candidate pool by frequency and redistributes counts each round. Once the pool is down to $`4K_{\max}`$ or fewer pieces, it goes straight to redundancy removal and fine pruning by deletion $`\Delta\mathrm{NLL}`$. `_core.prune` dropped its `min_count` argument. Regression tests switched from the private WuDao 10k set to public corpus slices.

**Threshold comparison.** The experiments covered corpora of 96 MB–3.65 GB, 50k/100k/200k vocabularies and single domains in Chinese, English, Japanese, Russian, math and code. A separate 10 GB run exported four sizes from 50k to 200k for evaluation on a held-out set.

- Compared with the old default `min_count=2`, the BPB reductions reported for this release ranged from 0.49% to 2.61%.
- Across 14 runs, BPB with the automatic threshold averaged 0.040% above the lowest BPB measured for each task.

**Resource use relative to 0.9.1.** These are the open mixed-corpus measurements recorded for this release.

| Training set | Training time | Time reduction | Peak memory reduction | Mixed B/Tok |
| :--- | ---: | ---: | ---: | ---: |
| 96 MB | 5.65 s | 33% | 11% | 4.661 |
| 300 MB | 12.72 s | 35% | 24% | 4.659 |
| 900 MB | 39.99 s | 28% | 15% | 5.276 |

</details>

## [0.9.1] - 2026-12-05

Pruning began halving the candidate pool each round, first by count and then by deletion cost. Retraining can yield a different vocabulary from 0.9.0. The models use the same file format, decoding and sampling algorithms.

<details>
<summary>Full release notes</summary>

### Algorithm & Training

The following procedure replaced a single `min_count` cutoff followed by 4 geometric pruning rounds. With boundary calibration enabled, it applies to both the initial vocabulary $`V_0`$ and the final candidate pool.

1. Start with pieces seen at least twice and redistribute the counts of discarded pieces to their replacements. Let $`n`$ be the current number of candidates and $`K_{\max}`$ the largest target budget.
2. While $`n\gt\max(256,4K_{\max})`$, keep the top half by current count and redistribute counts. The cutoff adjusts to the pool. Redundant pieces receive no redistributed counts, so intermediate rounds can skip redundancy removal.
3. At the start of fine pruning, apply `min_count` and remove all redundant pieces once. Then halve by individual deletion cost $`\Delta\mathrm{NLL}(w)`$, redistributing counts and removing redundant pieces each round until the target size $`K`$ is reached.

**Open mixed corpora.** Arrows show 0.9.0 → 0.9.1. The last two columns compare the two releases with boundary calibration disabled in both.

| Training set (vocabulary) | Calibrated BPB | BPB change | No calibration: B/Tok change | No calibration: BPB change |
| :--- | :--- | ---: | ---: | ---: |
| 96 MB (50k) | 2.7987 → 2.7493 | −1.77% | +4.70% | −5.95% |
| 300 MB (50k) | 2.7657 → 2.7270 | −1.40% | +3.02% | −4.67% |
| 900 MB (100k) | 2.6254 → 2.5634 | −2.36% | +6.61% | −6.96% |

- With calibration, B/Tok rose to 5.276 (+0.48%) on 900 MB. Equally weighted B/Tok fell about 0.35%–0.69% on 96 and 300 MB. On 96 MB, a single calibration for `[200k, 100k, 50k]` gave the 50k model 4.6815 B/Tok and 2.7486 BPB, better on both metrics than standalone 50k training.
- Across 300 MB non-Wikipedia corpora in Chinese, English, Japanese, Russian and math, BPB fell 1.02%–6.55%. B/Tok also rose in four domains. On 10 GB, all four exports `[50k, 100k, 150k, 200k]` had higher B/Tok and 0.56%–1.90% lower BPB.
- Without calibration, 0.9.0 used the classic two-pass procedure from 0.8.3. On all three runs above, two-pass 0.9.1 also gave lower BPB than calibrated three-pass 0.9.0. Single-domain gains reached 24.4% higher B/Tok and 13.0% lower BPB. See [Benchmarks](benchmarks_en.md) §6.3.

### Optimizations & Hardening

- **Batch inputs.** `Utf8Text` holds a strong reference to the buffer owner so temporary ASCII strings or `bytes` yielded by generators survive until processing. Ordinary batches, flat output and sampling avoid copying the text.
- **Small vocabularies.** Even if `max_vocab_size` is below `259 + reserved special tokens`, the trainer keeps all 256 single bytes. This prevents the loss of high byte values needed to encode UTF-8 text.
- **Pruning.** The new procedure adds count redistribution rounds but builds `DoubleArrayTrie` only once per pruning run. Deletion disables terminals and remaps IDs. Count changes refresh scores in place in $`O(|V|)`$. Redundancy checks and deletion costs share the trie. Total time depends on corpus and budget.
- **Sorting and accumulation.** After `nth_element` partitions the candidates, only the retained half needs `sort`. Dense accumulation is used only when `items.size() >= vocab.size() * n_threads`, avoiding large buffer clears for sparse updates.
- **Chat templates.** Up to 32 compiled Jinja2 templates are cached by content. Messages, dynamic arguments and rendered results are processed per call, using the existing sandbox, assistant mask and serialization rules.

</details>

## [0.9.0] - 2026-12-04

BNLM enabled word-boundary calibration by default. `Trainer.train()` returns a tokenizer directly. Save models with `Tokenizer.save()`.

<details>
<summary>Full release notes</summary>

### API Simplification (Breaking Changes)

- Training returns a `Tokenizer` for one size or a `list[Tokenizer]` for multiple sizes. The results are also stored in `trainer.tokenizers`. The intermediate count dictionary `trainer.pieces` and the methods `Trainer.to_tokenizer()`, `Trainer.save()` and `Trainer.dump()` were removed.
- `Tokenizer.save_binary()` became `Tokenizer.save()`. The extension or `format=` selects the format. A `.bpk` file includes a prebuilt trie and all registered tokens, supports bit-exact recovery and loads in milliseconds with `mmap`.
- `.json` or `format='json'` exports readable `{base64_piece: [id, text, probability]}` entries. Files inside the pretrained archives under `models/` switched to the `.json` extension. The loader recognizes legacy `.model` files by content.
- To import an external `{word: count}` dictionary, use `Tokenizer(..., prune=True)` to remove redundant pieces and supply all 256 single bytes. This replaced the module-level `convert_to_bytepiece()`.
- The C++ `CoreTokenizer.from_bytes` method shadowed by Python was removed. Continue using `Tokenizer.from_bytes()`.

### Algorithm & Training

Classic BNLM assigned legal transitions $`T_{u,v}=0`$ and scored word starts using the global byte distribution $`\log p(c_i)`$. It could join phrases across word boundaries and leave vocabulary slots unused on some single-domain corpora. `boundary_calibration=True` draws on the end-of-word model in Goldwater et al. (2006), Eq. (4), and hierarchical backoff:

1. Run classic two-pass BNLM and prune to an initial Unigram vocabulary $`V_0`$ at the largest target size. Use it to estimate a beginning-of-word (BOW) distribution with a Dirichlet prior and end-of-word (EOW) probabilities $`q(h)`$ with hierarchical suffix backoff. This needs no extra corpus scan and avoids calibrating directly on raw first-round fragments.
2. Re-segment on a third pass. Keep the $`n`$-state Viterbi recurrence, set the initial emission $`E(i,0)`$ to $`\log p_{\text{bow}}(c_i)`$ and score cuts and continuations with $`\log q(h_u)`$ and $`\log(1-q(h_u))`$, respectively.
3. Export a standard Unigram vocabulary using the existing inference algorithm, file format and perfect sampler. `boundary_calibration=False` reproduces the C++ vocabulary and counts from 0.8.3.

**Open held-out sets, 0.8.3 → 0.9.0.**

| Training set (vocabulary) | Mixed BPB | BPB change | Mixed B/Tok |
| :--- | :--- | ---: | :--- |
| 96 MB (50k) | 2.9629 → 2.7987 | −5.54% | 4.365 → 4.627 (+6.0%) |
| 300 MB (50k) | 2.8943 → 2.7657 | −4.44% | — |
| 900 MB (100k) | 2.7904 → 2.6254 | −5.91% | 4.923 → 5.251 (+6.67%) |

- On 32 MB non-Wikipedia corpora in Chinese, English, Japanese, Russian, math and competitive programming, BPB fell 7%–17% and B/Tok rose 11%–26%. The competitive programming corpus filled all 50k slots, with B/Tok up from 5.21 to 6.55.
- On 10 GB, BPB fell 2.29%, 3.91%, 4.79% and 5.58% for 50k, 100k, 150k and 200k, respectively. The 200k model reached 2.4954 BPB and B/Tok rose from 5.558 to 5.837.
- Training on 96 MB took 6.66 s and peaked at 910 MB. Multi-size training calibrates once at the largest size. On 96 and 300 MB, the resulting 50k models had 0.15%–0.22% higher BPB than standalone runs.

**SentencePiece (SP) comparison.** `docs/run_benchmark.py` began comparing two sets of options side by side:

| Split settings | Unigram | BPE | BPE Raw |
| :--- | :--- | :--- | :--- |
| Default | `sp_unigram_default` | `sp_bpe_default` | `sp_bpe_raw_default` |
| Tuned for compression | `sp_unigram` | `sp_bpe` | `sp_bpe_raw` |

The tuned options were `split_by_unicode_script=False, split_by_number=False, allow_whitespace_only_pieces=True, max_sentencepiece_length=36, treat_whitespace_as_suffix=True`.

- Tuning raised mixed B/Tok by 31% for SP-BPE and 36% for SP-Unigram. On 96 MB, tuned SP-BPE-Raw scored 4.892 B/Tok and BytePiece scored 4.627. SP-Unigram had lower BPB on small single-domain corpora.
- BytePiece had the lowest BPB in this comparison on the three mixed corpora above. Its training throughput was 12.4–21.9 times that of tuned SP-Unigram, with 1.5–6.8 GB less peak memory.

### Optimizations & Hardening

- **Normalization.** When loading counts or JSON, `Tokenizer` sums integer counts exactly. It replaced `np.log` with `math.log`, which uses the same `libm` as C++ `std::log`. A rounding difference of one unit in the last place (ULP) between NumPy 1.x and 2.x could previously change the outcome of a tie.
- **Loading consistency.** On the same platform, models used directly after training or loaded from JSON or `.bpk` gave bit-identical scores and segmentations. Scores differed from the 0.8.x `np.log` path by at most 1 ULP.
- **Calibration.** `calibrate_boundaries` builds `eow_len[1..n]` in ascending order and reads only completed lower-order tables for suffix smoothing, avoiding cross-shard races. `log(q)` and `log1p(-q)` are packed as two `float` values in a `uint64_t`. The calibration vocabulary keeps all 256 single bytes.
- **Dynamic programming.** Classic and calibrated modes share the recurrence loop. `NEG_INF` states skip hash lookups, and `FlatU64Map::find` checks for empty tables.
- **Memory and progress.** One stateless `_core.train` replaced the three methods of the stateful `CoreTrainer`. C++ scopes release the unpruned candidate pool before re-segmentation and the N-gram tables before final pruning. Python's `_Corpus` labels the progress bar by pass.
- **Benchmarks.** `docs/run_benchmark.py` added `--no-boundary-calibration`. If `/proc` or `psutil` is unavailable, `TreeRssMonitor` uses `resource.getrusage` for peak memory. After numerical underflow, SP-Unigram retries with chunks of at most 32 lines and 2 KB, split at UTF-8 boundaries to bound lattice size for long tables and code lines.
- **Tests.** `test_regression.py` tracks SHA256 anchors for classic two-pass (0.8.3) and calibrated three-pass runs. `test_audit_round2.py` compares both BNLM modes bit for bit against a Python reference, including windows over 8 KB. `test_all_params.py` and the C++ LeakSanitizer stress tests cover calibration.
- **Documentation.** Both languages gained derivations and open-corpus measurements in `algorithm`, `implementation`, `guide`, `benchmarks` and `README`.

</details>

## [0.8.3] - 2026-11-30

When the vocabulary exceeded its cap, the trainer began favoring pieces that would be costly to split. Evaluation began reporting B/Tok and BPB together.

<details>
<summary>Full release notes</summary>

### Algorithm & Training

If the vocabulary still exceeds `max_vocab_size` after removing redundant pieces, the trainer now ranks pieces by deletion cost instead of raw count:

1. Disable one candidate's whole-piece edge at a time and find its best alternative split.
2. Hold other boundaries fixed. Redistribute counts to subpieces and renormalize globally to compute the increase in negative log-likelihood $`\Delta\mathrm{NLL}(w)`$ from deleting the piece.
3. Keep pieces with the largest increases. Reduce the pool geometrically over 4 rounds, redistributing counts and removing newly redundant pieces each round.

**Comparison with 0.8.2.** Some slots shifted from cheap-to-split symbol pairs such as `'= '` to longer pieces with costlier splits. Both BPB and B/Tok fell on the mixed held-out set: prediction cost decreased and sequences grew slightly longer. The runs filled all 50,000 or 100,000 slots.

| Training set (vocabulary) | Mixed BPB | BPB change | Mixed B/Tok | Training time recorded for this release |
| :--- | :--- | ---: | :--- | ---: |
| 96 MB (50k) | 2.9798 → 2.9629 | −0.57% | 4.467 → 4.365 | 3.14 s |
| 300 MB (50k) | 2.9311 → 2.8943 | −1.26% | — | 7.82 s |
| 900 MB (100k) | 2.8069 → 2.7904 | −0.59% | 5.019 → 4.923 | 22.65 s |

Peak memory on 96 MB was 957 MB. On 10 GB, BPB fell 2.21%, 1.48%, 1.13% and 0.91% for 50k, 100k, 150k and 200k, respectively. The 50k model reached 2.8103 BPB. BPB fell in all three domains: Chinese, English and code.

### Optimizations & Simplifications

- `retokenize_counts` and `deletion_costs` share `build_unigram_trie`. The small dynamic programs share one trie traversal loop and use smaller traceback buffers. Pruning now makes progress at `target+1` candidates.
- Removing duplicate trie construction from `TokenizerCore::init` sped up loading 200k JSON models by about 14%. A transparent comparator in `std::map` allows `string_view` lookups of special tokens without heap allocation. The C++ `get_special_tokens` method shadowed by Python was removed.
- `LEGACY_SHA256` in `test_regression.py` was restored to `477be14c...` for the `np.log` JSON loader. During 0.8.2 development the `std::log` hash had been recorded by mistake. The two paths differed only on a 1 ULP tie for `ppp`.
- `test_special_fix.py` dropped a print-only `tiktoken` comparison. `test_audit_round2.py` added a pure Python reference for deletion costs, checking repeated subpieces, `target+1`, pieces over 255 bytes and multi-size exports bit for bit.

### Evaluation & Documentation

`docs/run_benchmark.py` reports bytes per token (B/Tok, higher is better) and bits per byte (BPB, labeled `Bit/B`, lower is better) on a held-out set. For $`L`$ bytes segmented into tokens $`w_i`$, unigram BPB is $`-\frac{1}{L}\sum_i\log_2 p(w_i)`$. Randomized sampling and `tiktoken`, whose training corpus was unavailable, report only B/Tok.

- **Unigram.** Read the model's log probabilities, exclude special tokens with sentinel score `0.0` and SP `<0xXX>` placeholders, then subtract $`\ln Z`$ to renormalize after pruning in SP and Hugging Face. Charge `<unk>` at SP's internal per-character cost.
- **BPE.** For `sp_bpe`, `sp_bpe_raw` and `hf_bpe`, scan the training set outside the training timer and fit a unigram distribution from token counts. Assign unseen tokens a log probability of `min_logprob - 10` and report fit diagnostics.

The bilingual `benchmarks` and `README` discuss the two metrics for BPE and Unigram, the ranking reversal on English, vocabulary sizes from 50k to 200k on 10 GB, SP results preserving `\n` on 900 MB, and sensitivity to `<unk>` and normalization. The `algorithm` docs explain byte coverage and normalization of piece probabilities.

</details>

## [0.8.2] - 2026-11-29

Newlines (`\n`) participate in counting and segmentation like other bytes. Structures such as `:\n    ` and `\n    if ` can form pieces across lines, reducing line-end fragments and unwanted indentation merges. Inference switched to whole-segment decoding.

<details>
<summary>Full release notes</summary>

### Algorithm & Compression

- **Training.** BNLM starts with an 8 KB window, traces all `ord` states back together and commits only a prefix where the paths have converged at a common piece boundary. If they have yet to converge, it doubles the window and retries. This preserves the unwindowed segmentation, with `routes` taking about 48 KB per thread for a standard window.
- **Inference.** A 512 B ring buffer holds scores. Traceback uses 1 byte per position for lengths, switching to 4-byte nodes when `max_len > 255`. The decoder finds the Viterbi path or samples from the Boltzmann distribution over an entire segment. Segments over 1 GiB use windows to avoid `int32_t` overflow. Legacy vocabulary tests matched 0.6.3 bit for bit.
- **Memory.** For long inputs without newlines, dynamic programming workspace fell from 12 bytes per input byte in 0.8.1 to 1 byte. A 64 MB string needed 64 MB instead of 768 MB, with single-thread throughput of 126.4 MB/s.

**Open mixed corpus, 0.8.1 → 0.8.2.** Training used a 1:1:1 mix of Chinese, English and code on 32 threads.

| Training set (vocabulary) | Mixed B/Tok | Code B/Tok | Training time |
| :--- | :--- | :--- | ---: |
| 96 MB (50k) | 4.417 → 4.467 (+1.13%) | 4.731 → 4.820 (+1.9%) | 3.77 s |
| 300 MB (50k) | 4.532 → 4.618 (+1.9%) | 4.980 → 5.148 (+3.4%) | About 10 s → 8.20 s |
| 900 MB (100k) | 5.019 | — | 24.36 s |

Peak memory on 96 MB was 930 MB. With about 50% background load on the host, single-thread deterministic throughput was 53.6, 26.5 and 33.8 MB/s for Chinese, English and code. Chinese reached about 60 MB/s on an idle host. Sampling (`alpha=0.2`) reached 28.8, 9.6 and 8.9 MB/s, respectively, with reproducible results across thread counts in tests.

### Optimizations and simplifications

- `ShardedNGramModel::lookup` and `bnlm_count_chunk` share `MISSING_NGRAM_PENALTY`. Every missing N-gram scores `-1000.0`. With `ensure_unicode=False`, restarting from a single byte scored higher than continuing through a missing entry on the test corpora. Training matched 0.8.1 bit for bit.
- A 4 MB batch threshold, `kBatchBytes`, bounds queue memory for long documents. The unused `normalize` helper was removed. `to_hf_tokenizer` dropped `\n+` pre-segmentation and retained only `ByteLevel` with regex matching disabled.

</details>

## [0.8.1] - 2026-11-28

Fixed a case where one rare UTF-8 character could force single-byte segmentation for the rest of the line with `ensure_unicode=True`.

<details>
<summary>Full release notes</summary>

### Fixed (Algorithm)

- **Cause.** If N-grams inside a multibyte character were pruned because their counts were `< min_count`, BNLM could no longer extend the current path. A continuation byte could not start a piece either. All dynamic programming states at that position became $`-\infty`$. This affected about 88.6% of documents on WuDao 10k with `min_count=32`.
- **Fix.** Missing lookups receive a finite penalty of `-1000.0`. Illegal jumps, missing required context at the start and forbidden starts on continuation bytes still score $`-\infty`$. State 0 is allowed at chunk starts to handle raw `bytes` beginning with an isolated continuation byte.
- **Result.** Rare characters can reach pruning intact and be filtered by `min_count`. All multibyte pieces in the tests were valid UTF-8. Training with `ensure_unicode=False` matched 0.6.3 and 0.8.0 bit for bit. Older models produced identical encodings.

### Performance & Compression

The comparison below uses the same corpora and settings with `ensure_unicode=True` in 0.8.0 → 0.8.1. All runs targeted 50k entries.

| Training set | Count threshold | Chinese B/Tok | Mixed B/Tok |
| :--- | :--- | :--- | :--- |
| WuDao 10k (about 20 MB) | `min_count=32` | 4.126 → 4.753 (+15.2%) | — |
| Open 96 MB mix | `min_count=16` | 4.330 → 4.360 | 4.410 → 4.417 |
| Open 300 MB mix | `min_count=16` | 4.255 → 4.285 | 4.523 → 4.532 |

**WuDao correction.** The effective vocabulary grew from 14,103 to 27,404 entries. The table uses a held-out set of 5,000 documents after skipping the first 10,000 (indices `[10000, 15000)`). The old figures `4.193 → 4.869` were for the first 5,000 training documents: `zip(range(10000, 15000), f)` changed the numbering but still read from the first line.

**Perfect sampling.** Each candidate edge now takes 1 `exp` call and a multiply-add in place of 2 `exp` calls and a division. Single-thread throughput rose 13%–25% to 29.8, 10.2 and 9.7 MB/s for Chinese, English and code, respectively, or 4.4–6.0 times the throughput of full-lattice sampling in SP 0.2.3.

### Documentation & Examples

- The `README` and bilingual guides (`docs/guide.md`, `guide_en.md`) use 4 distinct sentences to demonstrate `['今天', '天气', '不错']`. This replaced the `* 50` repeated-sentence example and explained why BNLM benefits from varied contexts.
- Both languages gained before-and-after results and comparisons with `ensure_unicode` enabled and disabled in `algorithm`, `implementation` and `benchmarks`.

### Build & Release

- CI standardized on `MACOSX_DEPLOYMENT_TARGET=11.0` and removed the hardcoded `-mmacosx-version-min=10.14` from `setup.py`, fixing `delocate-wheel` failures on macOS 15 Intel runners.
- Windows wheels target `AMD64`. Experimental `win_arm64` cross-compilation was dropped after `delvewheel repair` failures.
- Pushing a `v*` tag triggers PyPI publishing. `skip-existing: true` skips files already published.

</details>

## [0.8.0] - 2026-11-28

Training and tokenization moved to a built-in C++17 engine, removing `pyahocorasick` and `Cython`. This release supported Python 3.8–3.14, required `numpy` and `tqdm` at runtime and used a C++17 compiler for source builds.

<details>
<summary>Full release notes</summary>

### Core Engine & Dependencies

- **Tokenization.** An XOR-addressed double-array trie replaced the Aho–Corasick automaton. The engine uses a direct root lookup table, a separate `fwd_score` array and separate scans for the main input and tail. Traceback emits token IDs directly. Deterministic Viterbi and perfect sampling share a compile-time template. Sampling uses `SplitMix64` and reservoir sampling.
- **Training.** With the GIL released, a single producer and multiple consumers exchange batches through a bounded queue. Byte N-grams of orders 1–7 fit into `uint64_t` keys in an open-addressed hash table. Thread-local buffers feed 256 shards. BNLM updates states in registers, and pruning re-segments in parallel with a double-array trie. Training results matched across thread counts.

### Performance vs. `0.6.3` (96 MB open mix, 50k vocab, 32-way parallelism)

- Training time fell from 75.38 s to 3.14–3.60 s (about 20.9× faster). Process-tree peak memory fell from 42.4 GB to about 890 MB (roughly 1/48 of the original). Both releases reached 4.410 mixed B/Tok with the same settings.
- Single-thread Chinese throughput rose from 3.9 to 57.1–60.3 MB/s (about 14.6× faster), reaching 79.5 MB/s on long Chinese documents. The zero-copy NumPy API `encode_batch_flat` reached 610–657 MB/s across Chinese, English and code on 32 threads.

### Added Features

- **Storage.** The `.bpk` binary format (`BPC20002`) uses zero-copy `mmap` loading by default, taking about 1.55 ms for a 50k vocabulary. Added `pickle`, `save_pretrained` and `from_pretrained` support.
- **Special tokens.** `atomic` controls whole-token matching and `special` marks special tokens independently. `AddedToken` supports `lstrip` and `rstrip`. Training can reserve fixed IDs with `special_tokens`. An ID conflict rolls back the whole registration batch.
- **Matching policy.** `allowed_special`, `disallowed_special` and `split_special_tokens` control which special tokens to match, reject or split so callers can guard against control-token injection.
- **Downstream pipelines.** `TemplateProcessor` supports single texts and pairs. `FIMProcessor` supports PSM and SPM orderings. Chat templates can use Jinja2 or callables. The `{% generation %}` tag marks assistant spans for supervised fine-tuning and produces `assistant_masks`.
- **Structured output.** Added NFC-aligned character and byte offsets, left and right truncation, sliding windows with `stride`, padding with `pad_to_multiple_of`, `attention_mask` and `token_type_ids`. Outputs include NumPy arrays and PyTorch tensors. Batch APIs include multithreaded `encode_batch` and `tokenize_batch` and zero-copy `encode_batch_flat`.
- **Streaming decoding.** `IncrementalDecoder` and `decode_stream` buffer incomplete UTF-8 sequences at the end of each step during token-by-token generation.
- **Export.** `to_hf_tokenizer` and `convert_to_hf` support Hugging Face `tokenizer.json`, `to_transformers` produces a `PreTrainedTokenizerFast`, and `convert_to_sentencepiece` exports a SentencePiece model.

### Benchmarks, Tests & Documentation

- Added `docs/run_benchmark.py` for reproducible benchmarks using Chinese and English Wikipedia and GitHub Python corpora on Hugging Face.
- Added 10 test suites covering 51 parameter combinations, 13,000 fuzz iterations, statistical tests of perfect sampling and SHA256 regression anchors. Stress scripts cover ASan + UBSan, LSan and TSan.
- `README`, `guide`, `algorithm`, `implementation`, `benchmarks` and `tests/README` became available in Chinese and English. CI builds cross-platform wheels with `cibuildwheel` and publishes to PyPI via OIDC.

</details>
