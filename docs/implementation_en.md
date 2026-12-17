[Home](../README_en.md) · [User Guide](guide_en.md) · [Algorithm](algorithm_en.md) · **Implementation** · [Benchmarks](benchmarks_en.md) · [Changelog](CHANGELOG_en.md) &nbsp;|&nbsp; [中文](implementation.md) / **English**

# BytePiece: Implementation Walkthrough

This document walks through BytePiece's engineering implementation alongside the source code, explaining its core data structures and optimizations. For the mathematical derivations, see [algorithm_en.md](algorithm_en.md).

## Repository Layout

```text
bytepiece/
├── bytepiece/
│   ├── __init__.py        # Public exports
│   ├── trainer.py         # Trainer wrapper (C++ train call, reserved-ID merge, returns Tokenizer)
│   ├── tokenizer.py       # Tokenizer (encode/batch pipeline, offset alignment, truncation/padding, special tokens, mmap)
│   ├── pipeline.py        # Sequence & pipeline utilities (_Encoded, AddedToken, TemplateProcessor, FIM, IncrementalDecoder)
│   ├── converters.py      # Ecosystem export (SentencePiece, HuggingFace tokenizers, Transformers)
│   └── _core.cpp          # C++17 core engine (Double-Array Trie, 8B packed pair maps, Grow-and-Prune training, binary mmap)
├── setup.py               # C++ extension build (requires only a C++17 compiler)
└── pyproject.toml         # PEP 517 build configuration
```

The only runtime dependency is `numpy`. All compute-intensive paths (including the training stage logger `Progress`) live in `_core.cpp`; the Python layer handles argument validation, scheduling, and peripheral pipeline features.

---

## 1. Tokenization Engine

### 1. Double-Array Trie (`DoubleArrayTrie`, `_core.cpp`)

Unigram Viterbi decoding requires enumerating all vocabulary prefix matches at every byte offset. The engine uses an XOR-addressed **Double-Array Trie**:

- **Core arrays**:
  - `base[node]`: child-addressing offset for `node`;
  - `check[next]`: parent node index of `next` (`-1` for unused slots);
  - `val[node]`: `TrieVal { double score; int32_t id; uint32_t len; }` (16 bytes), with `id = -1` for non-terminal nodes.
- **Single-step transition (`trie.step<Checked>(node, byte)`)**: `next = base[node] ^ byte`; the transition is valid iff `check[next] == node`. Because XOR only flips the low 8 bits, `next <= (max_base | 0xFF)` always holds. Self-built Tries guarantee `(max_base | 0xFF) < size` during construction. When loading an `mmap` model, `build_accelerators()` scans the maximum non-negative `base` to check the same invariant: if satisfied, decoding takes the `Checked=false` fast path with zero bounds checks; otherwise (e.g., adversarial or corrupted models) it falls back to the `Checked=true` safe path, combining speed with memory safety.
- **Compact construction (`build`)**: Takes an unordered `(piece, TrieVal)` list, sorts and deduplicates by `(piece, id)`, then runs an explicit-stack DFS. Offset allocation uses **two cursors**: single-child nodes search from the global lowest free slot `first_free` (`pos` and `pos ^ delta` stay within the same 256-slot block, backfilling earlier holes), while multi-child nodes start from an independent `multi_free` cursor that advances after $`\ge 16`$ failed probes—eliminating quadratic probing in dense large-vocabulary regions (500k-piece Trie build drops from 48.3 s to 0.98 s, 49×, with only +0.03% `.bpk` size). Trailing empty slots are trimmed to `keep = (max_base | 0xFF) + 1`. On 80k and 240k vocabularies this reduces Trie slot counts by ~50% and ~37% respectively, shrinking `.bpk` files by ~30% and lowering memory during training-time re-tokenization. Training-time pruning directly reuses `DoubleArrayTrie`: each pruning run calls `build()` once to construct the topology and records a local `id_node` map from piece IDs to Trie nodes. Subsequent vocabularies are subsets: pruning disables old terminals, remaps surviving IDs, and updates `max_len` and root caches without rearranging `base/check`, while count changes refresh `fwd_score` and root scores in $`O(|V|)`$. Retained inactive branches cannot emit matches; decoding agrees with a freshly rebuilt Trie for the same vocabulary.
- **L1 root table & forward score array**: `alignas(32) RootEntry root[256]` (32-byte power-of-two alignment, addressable by a bit shift) caches `score / node / id / base / has_long` for each first byte. `fwd_score[size]` (8-byte `double`, `NEG_INF` for non-terminals) replaces 16-byte `TrieVal` reads during forward scanning, halving lookup bandwidth. Both are built once in `init_root()` and read lock-free during encoding.
- **Dual storage modes**: `base_vec/check_vec/val_vec` own memory for dynamically built Tries, while `set_view()` binds pointers directly to a binary buffer or `mmap` region for zero-copy loading.

### 2. Forward Viterbi & Perfect Sampling (`unigram_decode<Sample>`, `_core.cpp`)

#### 2.1 Why Forward DP by Start Position?

Compared with enumerating suffix matches by end position, scanning forward from each start position $`s = 0 \dots n - 1`$ along the Trie provides several advantages:

- Every candidate edge $`(s, e)`$ is visited exactly once, operating purely on C++ arrays with zero Python object allocations.
- **Main/tail split scan**: Start positions are split at `safe_end = max(0, n - max_len + 1)`. In the main region, `s + max_len <= n` always holds, so `limit = text + s + max_len` is used directly—eliminating per-byte `std::min` clamps and `s + 1 >= n` branches. The tail region (at most `max_len - 1` bytes) uses `text + n` as the limit.
- **First-hop peeling & short-circuiting**: Single-byte tokens are relaxed directly from `root[text[s]]`; if `!has_long`, the Trie is skipped entirely. Otherwise, the second-byte slot is computed from `root`'s embedded `base`, saving one `base[node]` load, and deeper nodes advance via `base/check + fwd_score`.
- **Deterministic tie-breaking**: For a fixed end position $`e`$, start positions $`s`$ are visited in increasing order—meaning token lengths are visited from longest to shortest. Combined with strict `if (sc > scores[e])` updates, ties deterministically keep the longest token.
- **Compile-time dual mode**: Deterministic Viterbi and perfect sampling share one template `unigram_decode<Sample>`, using `if constexpr` to eliminate branches at compile time.
- **Python boundary caches**: `get_py_id` lazily caches `PyLong` objects per token ID (using `Py_INCREF` for Python 3.8+ compatibility), and single-text encoding reuses `thread_local` `Ids/Offsets/Segmentation` buffers to avoid repeated heap allocations.

#### 2.2 Ring-Buffer Scores & Adaptive Backpointers

Exploiting the bounded horizon ($`e \le s + M`$), the `Segmentation` scratchpad compresses forward DP scores into a **ring buffer `ring`** of size $`M + 1`$ (power-of-two aligned; 64 `double`s = 512 bytes for typical models, L1-resident). Each step reads `ring[s & mask]` and immediately resets it to `NEG_INF` for reuse, eliminating full-length score allocation and clearing. Backpointers adapt to input length and `max_len`:
- **Standard inputs ($`n \le 65536`$, or $`M > 255`$)**: the forward pass records 4-byte `best_node[e]` (Trie node index), so backtracking fetches `(id, len)` from `trie.val[node]` in O(1) without re-walking the Trie;
- **Very long single texts ($`n > 65536`$ and $`M \le 255`$)**: switches to 1-byte `best_len[e]` (shrinking backpointer memory 4×, e.g. 256 MB → 64 MB on a 64 MB string), recovering `s = e - best_len[e]` and re-walking the guaranteed-valid Trie path over `text[s:e]` for the token ID.

Reverse-order token IDs are appended directly to the output vector and reversed in place via `std::reverse` (pure pointer swaps, no intermediate arrays or second copy):

```cpp
size_t old_size = out.size();
for (int32_t e = end_pos; e > 0;) {
    int32_t node = best_node[e];   // O(1) on the standard path; long texts read best_len[e] + walk Trie
    int32_t s = e - trie.val[node].len;
    out.push_back(trie.val[node].id);
    if constexpr (WithOffsets) offsets->emplace_back(base + s, base + e);
    e = s;
}
std::reverse(out.begin() + old_size, out.end());
```

This avoids intermediate byte-slice copies and dictionary lookups, keeping the entire pass on contiguous arrays. `tokenize()` returns cached `PyBytes` objects by ID (`get_py_piece`), avoiding repeated bytes creation.

#### 2.3 Perfect Sampling & RNG

When `alpha >= 0`, `unigram_decode<true>` maintains the log-partition via `logsumexp` and performs reservoir sampling with probability $`\exp(x - \mathrm{lse})`$. Randomness comes from `SplitMix64` (`_core.cpp`): seeded from a high-resolution clock when unset, or reproducible after `set_seed(k)`. Batch encoding derives an independent sub-seed per document index (`derive_seed`), making sampling results independent of thread scheduling.

![Full-Segment Deterministic Viterbi and Linear-Time Perfect Sampling](assets/viterbi_sampling_en.svg)

### 3. Text Preprocessing & Special Tokens (`TokenizerCore::encode_text`, `_core.cpp`)

- **NFC fast path (RAII `Utf8Text`)**: Pure-ASCII inputs bypass NFC and read CPython's internal buffer directly. Non-ASCII inputs invoke a cached `unicodedata.normalize` C function via `PyObject_Vectorcall` (zero tuple allocation on Python 3.9+) and reuse `PyUnicode`'s cached UTF-8 representation. `Utf8Text` always holds a strong reference to the buffer owner, keeping temporary ASCII / bytes from generators alive until batch decoding finishes; destruction releases the reference without copying text.
- **Full-segment decoding with a 1 GB safety cap (`segment_range`)**: Newlines are treated as ordinary bytes, and each plain-text segment between special tokens is decoded in a single `decode_chunk` call (full-length exact for both Viterbi and perfect sampling). Only segments exceeding 1 GB (`kMaxSegmentBytes`) are split by backtracking `max_len` along the optimal path, preventing `int32_t` index overflow and bounding backpointer memory on extreme inputs.
- **Orthogonal two-flag added tokens (`set_added_tokens` / `find_special`)**: Unlike SentencePiece's single enum or HuggingFace's dual APIs, BytePiece decomposes added tokens into two orthogonal switches—`atomic` (match atomically in raw text) and `special` (skip during decoding):
  - `atomic=True, special=True`: Chat/FIM control tokens (matched atomically, skipped on decode);
  - `atomic=True, special=False`: Domain atomic words (matched atomically, kept on decode);
  - `atomic=False, special=True`: Pure structural control tokens (never inserted into the matching Trie—zero overhead and immune to text injection; inserted programmatically by ID only).
  Only `atomic=True` tokens enter `special_trie` and mark `special_first_byte[256]`, so registering no atomic tokens incurs zero overhead. When all atomic tokens share the same first byte (e.g., `<s>` and `<|im_start|>` both start with `<`, giving `special_first_count == 1`), the pre-scanner jumps directly between candidate positions using the C standard library's SIMD-optimized `memchr`, eliminating per-byte call overhead. Registration validates ID collisions upfront in C++ (forbidding overwriting normal pieces, clobbering non-identical built-in IDs `0/1/2`, or sharing an ID across distinct tokens) and leaves state untouched on failure. `allowed_special` / `disallowed_special` masks index into `added_str2idx` by token name; a blocklist hit reports the exact token ID and byte offset via `EncodeError`, and batch encoding records the smallest failing batch index so errors point directly to the offending input line.
- **Batch scheduling & decode fast path**: `encode_batch` / `encode_batch_flat` reuse `thread_local` vector capacity and capture raw pointers by value before spawning workers (preventing `thread_local` lookups from resolving to the child thread's own instance). Worker count adapts to total input bytes via `min(want_threads, total_bytes / 16384 + 1)`, avoiding idle-thread overhead on small batches. `decode` / `decode_batch` take a zero-copy `decode_typed<T>` fast path via `PyObject_GetBuffer` for contiguous 1D native integer buffers (NumPy `int32`/`int64`/`uint32`/`uint64`, `array.array`, `memoryview`; 4.2× faster on `int32`); other inputs use `PySequence_Fast` to read list/tuple backing arrays directly (while still accepting arbitrary iterables) and preallocate with `reserve`, avoiding per-token iterator and temporary `PyLong` overhead.

### 4. Binary Format, Lazy Construction & mmap

- **Binary layout (`BinHeader` / `BinReader`)**: Magic `BPC20002` + a fixed 64-byte header, followed by 8-byte-aligned piece length tables, `is_str` flags, a `float64` log-score array, a `uint64_t` raw-count array (`0` when unavailable), a string blob, added-token metadata (`BinSpecMeta` stores `kFlagAtomic / kFlagSpecial` flags, defaulting `flags=0` to both enabled for backward compatibility), and a full memory image of the Double-Array Trie. The layout with the count array uses `version = 3`; the loader also accepts legacy `version = 2` files (defaulting counts to `0`), keeping `JSON ↔ BPK` conversion strictly lossless.
- **Millisecond loading (`load_binary`)**: After `mmap`-ing the file, Trie pointers reference the mapped pages directly (page alignment guarantees safe access to all 8-byte-aligned sections). The vocabulary records only lightweight `PieceSlot { const char* ptr; uint32_t len; bool is_str; }` entries; `PyBytes`/`PyUnicode` objects (`get_py_piece`) and the reverse hash map (`ensure_piece2id`) are **built lazily**, so loading a 240k vocabulary for `encode` takes ~1 ms.
- **Pickle support (`__reduce__` / `__setstate__` in `tokenizer.py`)**: `Tokenizer.__init__` natively accepts a binary buffer, so `to_bytes()` serves directly as the cross-process serialization payload with no Trie rebuilding.

---

## 2. Training Engine

The training entry point is `Trainer.train()` in `bytepiece/trainer.py`. On the C++ side, the entire training pipeline collapses into a **single stateless function `_core.train(texts, max_vocab_sizes, ...)`** (`py_train` in `_core.cpp`), symmetric with `_core.unigram_prune` (used by `Tokenizer(..., drop_dead=True)`). Python only validates arguments, merges returned `(piece, count)` lists with reserved special token IDs via `_assign_ids`, and constructs the returned `Tokenizer` (or `list[Tokenizer]` for multi-size export) directly—with zero intermediate JSON or base64 serialization. When `verbose=True` (default), the C++ RAII helper `Progress` prints compact stage timings (`Round 0`, `Merge R1..R15`, `Final Sync`, `Prune (K=..., C>=...)`) to `stderr` (throttled to every 30 s on long stages); `verbose=False` is completely silent with zero timing overhead.

All stage lifetimes and temporary buffers are managed strictly by C++ RAII scopes. The pipeline has four stages:

![BytePiece 1.0.0 Unified Any-Order Grow-and-Prune Architecture](assets/architecture_en.svg)

### 1. Grow Phase (Round 0): Single-Pass Ingestion, Dual-Tier Cache & Dense Byte-Pair Counting

- **Single-producer, multi-consumer pipeline**: The main thread (holding the GIL) iterates over Python texts and applies NFC normalization; when `isolate_digits=True`, `split_training_chunks` splits decimal digits via `Py_UNICODE_ISDECIMAL` (in which case subsequent LOO statistics use non-digit chunks as boundaries). Batches flush into a bounded `BatchQueue` every 1,000 chunks or 4 MiB while GIL-free worker threads process them concurrently.
- **Zero-Viterbi, zero-hash initial round**: Round 0 operates on the 256 raw bytes, requiring neither Viterbi nor hash tables. Each worker counts all $`256 \times 256`$ adjacent byte pairs (with non-overlapping same-byte runs) into a 512 KiB L2-resident dense array `uint64_t[65536]` alongside `byte_cnt[256]`, then immediately selects the top 512 pieces by $`\Delta\mathrm{NLL}_{\text{merge}}`$.
- **Dual-tier zero-overhead corpus cache (`CorpusCache`: 16 MiB RAM slabs / anonymous `SpillFile` `pread` spill)**:
  - For corpora $`\le \text{cache\_mb}`$ (default 4,096 MiB), normalized bytes are stored in fixed **16 MiB RAM slabs** allocated via `BigAlloc` (`mmap` / `VirtualAlloc` + Linux Transparent Huge Pages, returning freed pages directly to the kernel with zero `malloc` arena retention), eliminating `std::vector` 2× reallocation spikes, and scheduled in descending length order (LPT) so all subsequent rounds run purely in C++ memory with zero GIL contention;
  - Above `cache_mb` (e.g., 10–30 GB corpora), POSIX builds spill automatically to an anonymous `SpillFile` (`mkstemp` + immediate `unlink`, leaving zero files even on crash, freeing each RAM slab right after writing it). Subsequent rounds read pre-grouped **~1 MiB contiguous byte batches** via `::pread` into small per-thread buffers—**avoiding repeated Python JSON/NFC passes while also eliminating the multi-GB `VmHWM` page-table bloat of `mmap(MAP_SHARED)`** (falling back cleanly to zero-disk `feed_texts_pipeline` on Windows or when `cache_mb=0`).

### 2. Grow Phase (Round 1+): Single-Pass Full-Document Exact Viterbi & 6-State UTF-8 Gating (`process_span`)

From Round 1 onward, the vocabulary grows along the fixed geometric schedule (`kGrowth = 1.5`, without clamping to intermediate targets; ~12–15 rounds for 32k–100k vocabs) until `V >= grow_target`, with each round running **strictly one decoding pass**:

- **Full-document exact decode & reverse-free backtracking**: Each chunk is decoded with a `kWin = 16 MiB` safety cap via `unigram_decode<false, false, false, false>` (`Checked=false` skips bounds checks; `Reverse=false` avoids `std::reverse`), matching inference's exact full-segment Viterbi on all realistic documents ($`\le 64`$ KiB uses O(1) `best_node` backtracking; longer docs switch automatically to 1-byte `best_len`), with `prev_tail` stitching pairs seamlessly on pathological >16 MiB single strings. Because `ids` is emitted in reverse, forward adjacent pairs are simply `(ids[j], ids[j - 1])`.
- **Simultaneous counting & zero-cost ghost cleanup**: The same loop updates per-thread dense token counts `thr_tok[tid][id]` and adjacent pair counts. Multi-byte ghost pieces with zero Viterbi count cannot appear in any pair, so they are dropped directly and recorded in `tried_set` without an extra re-decoding pass.
- **6-state UTF-8 merge gating (`utf8_piece_kind` / `utf8_merge_ok`)**: Each round packs piece byte length and the 3-bit UTF-8 state into one array `pmeta[id] = (plen << 3) | ukind` (`ukind`: `0=COMPLETE`, `1=CONT`, `2..4=NEED1..3`, `5=INVALID`). The inner loop checks `(ku == 0 && kv == 0) || (ku >= 2 && ku <= 4 && kv == 1)` in a single instruction, letting valid multi-byte characters close cleanly while blocking all cross-character partial-byte merges before they enter the hash table.

### 3. Grow Phase (Counting & Branching): 8-Byte Packed Sharded Hash Map & Lossless Parallel Scoring (`PackedPairMap` / `ShardedPackedPairs`)

- **8-byte single-word slots**: For $`V < 2^{20}`$, `(u << 20) | v` (high 40 bits) and a 24-bit saturating count (low 24 bits, spilling `0xFFFFFF` to a tiny `overflow` map) pack into a single `uint64_t`. Compared to conventional 16-byte `(key, count)` slots, pair-table memory is **cut in half** and cache-line density doubles.
- **Reused locals + 256-shard reduction**: Workers reuse cache-line-aligned `thr_loc[tid]` (`1 << 18` slots = 2 MiB/thread, cleared rather than reallocated across rounds), checking load every 128 inserts and flushing into 256 cache-line-aligned mutex-sharded tables (eliminating cross-thread false sharing).
- **Lossless pigeonhole cap & deterministic tie-breaking**: Local aggregation (`flush_local`) reuses per-thread 8-byte packed scratch buffers with thread-staggered shard lock ordering; after scanning, `parallel_for(256, n_workers)` scores $`\Delta\mathrm{NLL}_{\text{merge}}(u, v) > 0`$ pairs across all 256 shards in parallel while freeing each shard's hash table immediately; any shard exceeding `max(3 * need + 512, 4096)` entries truncates in-place via `std::nth_element` (guaranteed lossless by the pigeonhole principle), preventing memory spikes on huge corpora. Integer addition is commutative/associative and ties break by `(gain, cnt, str_u, str_v)`, ensuring **bit-identical results across 1/32/64 threads and across RAM / `pread` spill / streaming modes**.
- **In-flight milestone branching (bit-exact multi-tier == single-tier)**: Whenever a round's pre-scan size `V` first satisfies $`V \ge \lceil 1.5 K_i \rceil`$, that round has already computed the full-corpus Viterbi counts for free. Once the 256 pair shards are freed, a snapshot of the surviving pieces (with any unclosed UTF-8 transitional prefixes folded back to raw bytes) enters the Prune phase (`unigram_prune` for `order=1`, `anygram_prune` for higher orders) to export $`K_i`$, while the main trajectory keeps growing toward the largest tier. Because every tier hits the exact same growth milestone and counts as standalone training, **every exported tier is 100% bit-identical to training it alone at zero extra scan cost** (for both 1st-order and high-order modes).

### 4. Prune Phase: Final Sync & Symmetric Dual Pruners (`unigram_prune` / `anygram_prune`, `_core.cpp`)

After leaving the growth loop, if the latest round added new pieces, one count-only `Final Sync` pass refreshes Viterbi frequencies, releases growth-phase buffers eagerly via `release_grow_state`, and dispatches remaining targets to one of two symmetric pruners (across all orders, corpus caches are released via `release_caches` right after `export_from` finishes encoding and pruning):

- **1st-order document-level LOO pruner (`unigram_prune`)**: Powers both `Trainer(order=1)` and external dead-piece cleanup (`Tokenizer(pieces, drop_dead=True)`, where `max_vocab_sizes=None` skips size truncation). Before pruning, `Trainer(order=1)` runs one pass via the shared three-tier `scan_corpus` scheduler that collects exact piece counts, `df1` ($`c_d = 1`$ document counts), and a `ShardedPackedPairs` histogram of $`(w, c_d)`$ ($`c_d \ge 2`$) sharded by low 8 bits of piece ID (256 disjoint shards writing directly into one `phi_acc` array with zero 2D reduction buffer) from the exact same segmentation to compute strictly self-consistent document-level LOO corrections $`\delta\Phi(w) = \min(0,\, \Phi_{\text{LOO}}(w) - f_0 \ln f_0)`$ (fixed-point `q1e6` accumulation ensures strict cross-thread bit-determinism with zero external dependencies and zero stale-count mismatch). Pruning reuses a single `DoubleArrayTrie` instance in place across rounds, alternating `drop_dead` and `deletion_costs` (`f * ln(f) + delta_phi` combining exact document-level LOO with global renormalization plus token increase $`\delta_i = (k_i - 1) c_i`$), dispatching to the unified KKT solver `solve_prune` + nested-split bound `eval_nested_inc` for vocab-capped, compression-capped, or dual-constrained pruning.
- **High-order LOO perturbation pruner (`anygram_prune`, `order >= 2` / `'inf'`)**: `_build_anygram_config()` in `trainer.py` fetches four C function pointers (`ag_fit_trainer`, `ag_score_delete_words`, `ag_score_loo`, `ag_free`) from `any-gram>=0.1.3` via `ctypes` and passes them into C++ (zero compile-time coupling, zero Python loop overhead; `order=1` never imports `any-gram`). Growth-phase buffers are released eagerly via `release_grow_state` to lower peak RSS before running a **unified 2-round equally split loop**: (1) `encode_stream` runs full-corpus document-level exact Viterbi encoding into contiguous `(tokens, lens)` across all three input tiers (RAM / `pread` / streaming) via parallel `FlatBatch` merging; (2) corpus frequencies refresh the same `DoubleArrayTrie` in place (retaining terminal node indices `word_node`), and `alt_viterbi_split` computes optimal 1st-order alternative splits in parallel for all multi-byte candidates ($`k \ge 2`$); (3) with the GIL released, `ag_fit_trainer` and `ag_score_delete_words(..., loo=1.0)` compute all left/right perturbation gains in one call, and `solve_prune` + `eval_nested_inc` solve the equally split remaining targets $`(D_r, B_r)`$ (`min_compression=None` is strictly equivalent to $`B_{\text{tok}} = +\infty`$, clearing all harmful $`\Delta_i < 0`$ pieces), followed by a frequency refresh, `unigram_prune` fixed-point dead-piece cleanup, and cache release.
- **Any-order LOO inflection detection & unified structural ceiling**: Round 0 sums `byte_cnt` for exact total bytes $`B`$, and each Grow round sums full-corpus Viterbi counts for exact live compression $`C_{\text{cur}} = B / T`$. For compression-only tiers (unbounded `max_vocab_size`), once $`C_{\text{cur}} \ge C`$ holds and `pair_table` is freed, every order probes document-level LOO $`\mathrm{NLL}_{n,\text{LOO}}`$ (`encode_stream` + $`\Phi_{\text{LOO}}`$ for `order=1`, `ag_score_loo` for higher orders), tracking `tier_prev_loo[i]` independently per tier for strict multi-tier == single-tier bit-parity; once LOO NLL first worsens, growth continues 2 more rounds ($`1.5^3`$ headroom past the optimum) before entering the unified 2-round KKT pruner (or exporting directly if merges saturate or reach the 8-byte packed pair map's $`2^{20} - 1`$ structural ceiling).

---

## 3. Python Pipeline Layer (`tokenizer.py` / `pipeline.py` / `converters.py`)

`Tokenizer` (`tokenizer.py`) subclasses `_core.CoreTokenizer`. With default arguments and no `post_processor`, `encode` / `encode_batch` dispatch straight to C++ with a single boolean check. When advanced features are enabled, `_Options.pop_from` extracts Python-side options; for right truncation, `_early_truncate_length` lets C++ stop early to avoid wasted work. Both single and batch paths then go through `_apply_pipeline` and `_Encoded` for assembly, truncation, and padding:

| Component | Location | Key Implementation Details |
| :--- | :--- | :--- |
| `_Options` / `_pack_output` | `tokenizer.py` | Dataclass absorbing 12 truncation/padding/tensor options; `_pack_output` formats tuple / dict / NumPy / PyTorch outputs |
| Offset mapping | `tokenizer.py` / `_core.cpp` | C++ records byte spans; for pure `return_offsets=True` on NFC-unchanged text, C++ `to_char_offsets` converts to char indices in place (2.7× faster at 32 threads); when NFC alters the text, C++ returns `NotImplemented` and Python falls back to `_align_nfc_chars`, while other cases use vectorized `_byte_offsets_to_char_offsets` |
| `AddedToken` / `add_tokens` / `add_special_tokens` | `pipeline.py` / `tokenizer.py` | Unified entry point: lists auto-assign IDs, dicts set explicit IDs; `atomic × special` orthogonally controls matching and decoding |
| `_Encoded` / `TemplateProcessor` | `pipeline.py` | `_Encoded` wraps `ids`, `type_ids`, `offsets` through the pipeline (supporting slicing and `padded`), generating `attention_mask` only at the output boundary; `TemplateProcessor` precompiles template steps for single/pair inputs |
| `FIMProcessor` / `IncrementalDecoder` | `pipeline.py` | PSM/SPM code infilling; streaming decode calls C++ `utf8_valid_prefix_len` (checking at most the last 3 bytes) to buffer incomplete UTF-8 tails |
| `apply_chat_template` | `tokenizer.py` | Jinja2 sandbox or Python callable rendering; string templates cache compilation by content (up to 32 entries), with fresh message/parameter contexts for every render, no output caching or pickle changes, and lazy Jinja2 imports; native AST extension `GenerationExtension` parses `{% generation %}` without regex rewriting or sentinel strings, producing `assistant_masks` in one pass from streamed char spans and `_Encoded.offsets` |
| `Trainer` reserved special tokens | `trainer.py` | `special_tokens` occupy fixed slots `3..3+K-1`, deducting `K` from the pruning budget so final vocab size never exceeds `max_vocab_size` and IDs stay stable across sizes; `train()` returns a ready-to-use `Tokenizer` directly |
| Ecosystem export | `converters.py` | `to_sentencepiece`; `to_hf_tokenizer` achieves lossless HF Unigram export via GPT-2 byte-to-Unicode mapping + regex-free `ByteLevel` (token-identical across full segments); `to_transformers` wraps `PreTrainedTokenizerFast` |
