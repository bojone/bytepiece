[[中文](implementation.md)|English]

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
│   └── _core.cpp          # C++17 core engine (Double-Array Trie, flat hash maps, BNLM, thread pipeline, binary mmap)
├── setup.py               # C++ extension build (requires only a C++17 compiler; no Cython / pyahocorasick)
└── pyproject.toml         # PEP 517 build configuration
```

The only runtime dependency is `numpy`. All compute-intensive paths (including the training stage logger `Progress`) live in `_core.cpp`; the Python layer handles argument validation, scheduling, and peripheral pipeline features.

---

## 1. Tokenization Engine

### 1. Double-Array Trie (`DoubleArrayTrie`, `_core.cpp`)

Unigram Viterbi decoding requires enumerating all vocabulary prefix matches at every byte offset. We use an XOR-addressed **Double-Array Trie** instead of the legacy Aho-Corasick automaton:

- **Core arrays**:
  - `base[node]`: child-addressing offset for `node`;
  - `check[next]`: parent node index of `next` (`-1` for unused slots);
  - `val[node]`: `TrieVal { double score; int32_t id; uint32_t len; }` (16 bytes), with `id = -1` for non-terminal nodes.
- **Single-step transition (`trie.step<Checked>(node, byte)`)**: `next = base[node] ^ byte`; the transition is valid iff `check[next] == node`. Because XOR only flips the low 8 bits, `next <= (max_base | 0xFF)` always holds. Self-built Tries guarantee `(max_base | 0xFF) < size` during construction. When loading an `mmap` model, `build_accelerators()` scans the maximum non-negative `base` to check the same invariant: if satisfied, decoding takes the `Checked=false` fast path with zero bounds checks; otherwise (e.g., adversarial or corrupted models) it falls back to the `Checked=true` safe path, combining speed with memory safety.
- **Compact construction (`build`)**: Takes an unordered `(piece, TrieVal)` list, sorts and deduplicates by `(piece, id)`, then runs an explicit-stack DFS. Offset allocation searches from the **global lowest free slot `first_free`** (`pos` and `pos ^ delta` stay within the same 256-slot block, backfilling earlier holes), and trailing empty slots are trimmed to `keep = (max_base | 0xFF) + 1`. On 80k and 240k vocabularies this reduces Trie slot counts by ~50% and ~37% respectively, shrinking `.bpk` files by ~30% and lowering memory during training-time re-tokenization. Training-time pruning directly reuses `DoubleArrayTrie`: each pruning run calls `build()` once to construct the topology and records a local `id_node` map from piece IDs to Trie nodes. Subsequent vocabularies are subsets: pruning disables old terminals, remaps surviving IDs, and updates `max_len` and root caches without rearranging `base/check`, while count changes refresh `fwd_score` and root scores in $`O(|V|)`$. Retained inactive branches cannot emit matches; decoding agrees with a freshly rebuilt Trie for the same vocabulary.
- **L1 root table & forward score array**: `alignas(32) RootEntry root[256]` (32-byte power-of-two alignment, addressable by a bit shift) caches `score / node / id / base / has_long` for each first byte. `fwd_score[size]` (8-byte `double`, `NEG_INF` for non-terminals) replaces 16-byte `TrieVal` reads during forward scanning, halving lookup bandwidth. Both are built once in `init_root()` and read lock-free during encoding.
- **Dual storage modes**: `base_vec/check_vec/val_vec` own memory for dynamically built Tries, while `set_view()` binds pointers directly to a binary buffer or `mmap` region for zero-copy loading.

### 2. Forward Viterbi & Perfect Sampling (`unigram_decode<Sample>`, `_core.cpp`)

#### 2.1 Why Forward DP by Start Position?

The legacy Aho-Corasick decoder scanned by end position $`e`$ and walked failure links to enumerate suffix matches, allocating a Python tuple and boxing a float on every hit. Scanning forward from each start position $`s = 0 \dots n-1`$ along the Trie instead gives:

- Every candidate edge $`(s, e)`$ is visited exactly once, operating purely on C++ arrays with zero Python object allocations.
- **Main/tail split scan**: Start positions are split at `safe_end = max(0, n - max_len + 1)`. In the main region, `s + max_len <= n` always holds, so `limit = text + s + max_len` is used directly—eliminating per-byte `std::min` clamps and `s + 1 >= n` branches. The tail region (at most `max_len - 1` bytes) uses `text + n` as the limit.
- **First-hop peeling & short-circuiting**: Single-byte tokens are relaxed directly from `root[text[s]]`; if `!has_long`, the Trie is skipped entirely. Otherwise, the second-byte slot is computed from `root`'s embedded `base`, saving one `base[node]` load, and deeper nodes advance via `base/check + fwd_score`.
- **Bit-exact tie-breaking**: For a fixed end position $`e`$, start positions $`s`$ are visited in increasing order—meaning token lengths are visited from longest to shortest. Combined with strict `if (sc > scores[e])` updates, ties keep the longest token, matching the legacy AC automaton bit-for-bit.
- **Compile-time dual mode**: Deterministic Viterbi and perfect sampling share one template `unigram_decode<Sample>`, using `if constexpr` to eliminate branches at compile time.
- **Python boundary caches**: `get_py_id` lazily caches `PyLong` objects per token ID (using `Py_INCREF` for Python 3.8+ compatibility), and single-text encoding reuses `thread_local` `Ids/Offsets/Segmentation` buffers to avoid repeated heap allocations.

#### 2.2 Ring-Buffer Scores & 1-Byte Backpointers

Exploiting the bounded horizon ($`e \le s + M`$), the `Segmentation` scratchpad compresses forward DP scores into a **ring buffer `ring`** of size $`M + 1`$ (power-of-two aligned; 64 `double`s = 512 bytes for typical models, L1-resident). Each step reads `ring[s & mask]` and immediately resets it to `NEG_INF` for reuse, eliminating full-length score allocation and clearing. Backpointers adapt to `max_len`:
- For $`M \le 255`$, only **1-byte `best_len[e]`** (winning piece length) is written during the forward pass, cutting write bandwidth by 4×. During backtracking, $`s = e - \text{best\_len}[e]`$ locates the start and walks the guaranteed-valid Trie path over `text[s:e]` to fetch the token ID (single bytes read `root` directly);
- For $`M > 255`$ (e.g., custom vocabularies with ultra-long pieces), it automatically falls back to 4-byte `best_node[e]` Trie node indices.

Reverse-order token IDs are appended directly to the output vector and reversed in place via `std::reverse` (pure pointer swaps, no intermediate arrays or second copy):

```cpp
size_t old_size = out.size();
for (int32_t e = end_pos; e > 0;) {
    int32_t s = e - best_len[e];          // 1-byte length jump (best_node if M > 255)
    // single byte: root[text[s]].id; multi-byte: walk Trie on text[s:e] for val[node].id
    out.push_back(id);
    if constexpr (WithOffsets) offsets->emplace_back(base + s, base + e);
    e = s;
}
std::reverse(out.begin() + old_size, out.end());
```

This eliminates the legacy `text = text[:s]` $`\mathcal{O}(l^2)`$ byte copying and Python dict lookups. `tokenize()` returns cached `PyBytes` objects by ID (`get_py_piece`), avoiding repeated bytes creation.

#### 2.3 Perfect Sampling & RNG

When `alpha >= 0`, `unigram_decode<true>` maintains the log-partition via `logsumexp` and performs reservoir sampling with probability $`\exp(x - \mathrm{lse})`$. Randomness comes from `SplitMix64` (`_core.cpp`): seeded from a high-resolution clock when unset, or reproducible after `set_seed(k)`. Batch encoding derives an independent sub-seed per document index (`derive_seed`), making sampling results independent of thread scheduling.

### 3. Text Preprocessing & Special Tokens (`TokenizerCore::encode_text`, `_core.cpp`)

- **NFC fast path (RAII `Utf8Text`)**: Pure-ASCII inputs bypass NFC and read CPython's internal buffer directly. Non-ASCII inputs call a cached `unicodedata.normalize` C function and reuse `PyUnicode`'s cached UTF-8 representation. `Utf8Text` always holds a strong reference to the buffer owner, keeping temporary ASCII / bytes from generators alive until batch decoding finishes; destruction releases the reference without copying text.
- **Full-segment decoding with a 1 GB safety cap (`segment_range`)**: Newlines are treated as ordinary bytes, and each plain-text segment between special tokens is decoded in a single `decode_chunk` call (full-length exact for both Viterbi and perfect sampling). Only segments exceeding 1 GB (`kMaxSegmentBytes`) are split by backtracking `max_len` along the optimal path, preventing `int32_t` index overflow and bounding backpointer memory on extreme inputs.
- **Orthogonal two-flag added tokens (`set_added_tokens` / `find_special`)**: Unlike SentencePiece's single enum or HuggingFace's dual APIs, BytePiece decomposes added tokens into two orthogonal switches—`atomic` (match atomically in raw text) and `special` (skip during decoding):
  - `atomic=True, special=True`: Chat/FIM control tokens (matched atomically, skipped on decode);
  - `atomic=True, special=False`: Domain atomic words (matched atomically, kept on decode);
  - `atomic=False, special=True`: Pure structural control tokens (never inserted into the matching Trie—zero overhead and immune to text injection; inserted programmatically by ID only).
  Only `atomic=True` tokens enter `special_trie` and mark `special_first_byte[256]`, so registering no atomic tokens incurs zero overhead. When all atomic tokens share the same first byte (e.g., `<s>` and `<|im_start|>` both start with `<`, giving `special_first_count == 1`), the pre-scanner jumps directly between candidate positions using the C standard library's SIMD-optimized `memchr`, eliminating per-byte call overhead. Registration validates ID collisions upfront in C++ (forbidding overwriting normal pieces, clobbering non-identical built-in IDs `0/1/2`, or sharing an ID across distinct tokens) and leaves state untouched on failure. `allowed_special` / `disallowed_special` masks index into `added_str2idx` by token name; a blocklist hit reports the exact token ID and byte offset via `EncodeError`, and batch encoding records the smallest failing batch index so errors point directly to the offending input line.
- **Batch scheduling & decode fast path**: `encode_batch` / `encode_batch_flat` reuse `thread_local` vector capacity and capture raw pointers by value before spawning workers (preventing `thread_local` lookups from resolving to the child thread's own instance). Worker count adapts to total input bytes via `min(want_threads, total_bytes / 16384 + 1)`, avoiding idle-thread overhead on small batches. `decode` uses `PySequence_Fast` to read list/tuple backing arrays directly (while still accepting arbitrary iterables) and preallocates with `reserve`, avoiding per-token iterator and temporary `PyLong` overhead.

### 4. Binary Format, Lazy Construction & mmap

- **Binary layout (`BinHeader` / `BinReader`)**: Magic `BPC20002` + a fixed 64-byte header, followed by 8-byte-aligned piece length tables, `is_str` flags, a `float64` log-score array, a `uint64_t` raw-count array (`0` when unavailable), a string blob, added-token metadata (`BinSpecMeta` reuses formerly reserved bytes for `kFlagAtomic / kFlagSpecial`, with `flags=0` defaulting to both enabled), and a full memory image of the Double-Array Trie. The layout with the count array uses `version = 3`; the loader also accepts legacy `version = 2` files (defaulting counts to `0`), keeping `JSON ↔ BPK` conversion strictly lossless.
- **Millisecond loading (`load_binary`)**: After `mmap`-ing the file, Trie pointers reference the mapped pages directly (page alignment guarantees safe access to all 8-byte-aligned sections). The vocabulary records only lightweight `PieceSlot { const char* ptr; uint32_t len; bool is_str; }` entries; `PyBytes`/`PyUnicode` objects (`get_py_piece`) and the reverse hash map (`ensure_piece2id`) are **built lazily**, so loading a 240k vocabulary for `encode` takes ~1 ms.
- **Pickle support (`__reduce__` / `__setstate__` in `tokenizer.py`)**: `Tokenizer.__init__` natively accepts a binary buffer, so `to_bytes()` serves directly as the cross-process serialization payload with no Trie rebuilding.

---

## 2. Training Engine

The training entry point is `Trainer.train()` in `bytepiece/trainer.py`. The entire C++ training pipeline is exposed as **a single stateless function `_core.train(texts, max_vocab_sizes, ...)`** (`py_train` in `_core.cpp`), symmetric to `_core.prune` (used by `Tokenizer(..., prune=True)` for external frequency dictionaries). Python only validates arguments and merges reserved special-token IDs via `_assign_ids` to build and return `Tokenizer` objects directly (`Tokenizer` for a single size, `list[Tokenizer]` for multiple sizes), with no intermediate JSON / base64 serialization. With `verbose=True` (default), the C++ RAII `Progress` helper emits lightweight stage logs to `stderr`: corpus passes check elapsed time once per batch flush, long-running stages (corpus scans or `Coarse Prune` / `Fine Prune`) log progress every 30s via a shared `ready()` throttle, and RAII destruction prints a `done` summary (docs/MB/MB/s for scans, surviving piece counts for pruning); `verbose=False` is completely silent with zero timing overhead.

All stage scheduling and memory lifetimes are managed by C++ lexical scopes (RAII), with no cross-call state or ordering constraints. `direction` takes `0='l2r'`, `1='r2l'`, `2='bi-am'`, or `3='bi-gm'`. The core collector `collect()` branches into two paths:
- **Unidirectional (L2R / R2L)**: Creates a local `ShardedPieceCounter` for a single `bnlm_pass` and destroys it when `counter.extract()` returns (`extract()` pre-reserves output and frees each shard's table and arena as it goes, capping peak RSS);
- **Bidirectional (BI-AM / BI-GM)**: Calls `coarse_pass(false)` then `coarse_pass(true)`—each direction runs `bnlm_pass`, immediately releases its raw counter arena, and calls `cpp_prune(..., &coarse)` to coarse-prune and deduplicate down to $`4K_{\max}`$, **never holding the raw union pool in memory**. `fuse_coarse_pools(fwd, bwd, geometric)` then merges the two converged pools in lexicographical order (`bi-am` sums counts; `bi-gm` applies $`\lfloor\sqrt{(C_L+1)(C_R+1)}-1\rfloor`$). Backward emission lookups map to the shared forward substring table via `reverse_ngram_key` (a `bswap64` shift plus the length header, skipping the redundant high-bit mask). (Coarse pruning is DRAM-bandwidth-bound, and fusing both directions into one scan or pruning both concurrently would keep both raw pools resident and nearly double peak RSS on large corpora, so directions are deliberately processed sequentially.)

Overall pipeline:
1. **Pass 1 (N-gram counting)**: Creates `ShardedNGramModel model(ord, direction)`, streams the corpus through `feed_texts_pipeline` into a shared substring table, then releases the GIL to run `model.prune`;
2. **Initial pre-segmentation & boundary calibration** (`boundary_calibration=True` by default): Calls `collect()` once, then releases the GIL to prune the shared intermediate vocabulary $`V_0`$ at `max(sizes)` (floored at 3 meta tokens + 256 single bytes) via `cpp_prune`. It then calls `model.calibrate_boundaries<false>(ref)` / `calibrate_boundaries<true>(ref)` on $`V_0`$ for each active direction and sets `has_boundaries = true`;
3. **Calibrated pre-segmentation & unified pruning**: Calls `collect()` again with boundary-weighted transitions. Leaving the outer scope destroys `model`; `run_prune` then releases the GIL to run multi-size unified halving pruning and returns the vocabularies.

Passing `boundary_calibration=False` skips Step 2 and runs a single `collect()` before pruning (two passes unidirectional, three passes bidirectional). The default `direction='l2r'` produces strictly bit-identical models to `0.9.2`.

### 1. Streaming Multithreaded Pipeline (`feed_texts_pipeline`, `_core.cpp`)

The legacy trainer used multiple processes and pickled giant Python dicts through Queues, causing memory to grow linearly with worker count. The new trainer uses a **single-producer, multi-consumer thread model**:

- **Main thread (holds the GIL)**: Reads texts from the Python iterator and normalizes to NFC. With `isolate_digits=False`, whole documents enter the batch directly; with `True`, `split_training_chunks` isolates Unicode decimal digits (`Py_UNICODE_ISDECIMAL`) on the UTF-8 byte stream. Batches are pushed into the bounded blocking queue `BatchQueue` once they reach `batch_size` items or 4 MB (`kBatchBytes`), preventing queue bloat on large-document corpora.
- **Worker threads (GIL released)**: Pop batches and compute in parallel. The main thread releases the GIL while waiting on the queue, fully overlapping Python I/O / JSON parsing with C++ computation, while the bounded queue keeps the entire corpus from accumulating in memory.

### 2. Compact N-gram Hash Tables (`FlatU64Map` & `ShardedNGramModel`, `_core.cpp`)

- **Key packing (`pack_ngram`)**: For orders $`1 \le n \le 7`$, the byte length occupies the top 8 bits and the bytes occupy the low $`8n`$ bits of a single `uint64_t`: `key = (len << 56) | payload`. Keys are never zero, allowing `0` to mark empty slots.
- **Open addressing**: The generic template `FlatMap<Entry>` implements linear probing and resizing (load factor 0.7), shared by both the N-gram table (`U64Entry`, a single 16-byte cache-line slot) and the candidate table (`StrEntry`), with hot paths fully inlined. The default `order=6` uses the template instantiation `count_ngrams_chunk<6>` to fully unroll the inner loop at compile time.
- **Thread-local buffers + 256-shard global table (`ShardedTable<Map>`)**: Each thread owns a fixed-size local table ($`2^{17}`$ slots), checks capacity once per 256 bytes, and uses branch-free `add_fast` in the hot loop. On flush, `ShardedTable<Map>::flush_local` groups entries by `Map::shard_of(entry)` and merges each shard under its lock (shared by both N-gram and candidate tables), taking at most 256 lock acquisitions per flush.
- **Adaptive count threshold (`auto_min_count`)**: With `Trainer(min_count='auto')` (passing `min_count=0` to `_core.train`), right after Pass 1 the engine derives the BNLM N-gram threshold directly from the already-accumulated `model.total_bytes` ($`N_0`$) and largest target piece count $`K_{\max}`$ via $`\mathrm{round}(\max(2, \sqrt{N_0 / K_{\max}}))`$ (derivation in [algorithm_en.md](algorithm_en.md) Section 3.3), with zero extra corpus scans.
- **In-place pruning & forward/backward conditional probabilities (`ShardedNGramModel::prune`)**: Entries below `min_count` are filtered in parallel and overwritten in place with `log(count)`. Then, for orders $`n \to 1`$ in descending order, forward emissions subtract the **prefix key** `pack_ngram(k >> 8, len - 1)` and backward emissions subtract the **suffix key** `pack_ngram(k & mask, len - 1)`—lock-free and free of read-write hazards. Unidirectional modes (`l2r` / `r2l`) store `double` log-probabilities; bidirectional modes (`bi-am` / `bi-gm`, i.e. `direction >= 2`) pack `{float(log_p_fwd), float(log_p_bwd)}` into the same `uint64_t` slot with **zero extra hash-table memory**.
- **Symmetric boundary calibration (`ShardedNGramModel::calibrate_boundaries<Backward>`)**: Estimated analytically over the shared vocabulary $`V_0`$ without rescanning the corpus. Boundary state is indexed by direction: `boundary[2][8]` (`0` = forward EOW, `1` = backward BOW), `prior[2][2]`, and `bow1[2][256]` (calibrated scan-initial byte log-scores):
  - **Dual parallel counters**: Each thread owns two $`2^{14}`$-slot local maps, `tot` (scan-prefix visit counts) and `end` (word-ending counts), flushed to global 256-shard tables at capacity thresholds or completion. Forward scans words left-to-right and backward scans right-to-left (`s[Backward ? slen - 1 - i : i]`), both rolling `w = (w << 8) | byte` into `pack_ngram(w, min(order, i + 1))`—so backward keys are naturally scan-order suffixes that **align directly with the backward DP context `(w >> 8, j + 1)` without reversing any strings**;
  - **Scan-initial byte distribution (`bow1`)**: Reads the unconditional unigram $`\ln p(b)`$ from `table` as the Dirichlet prior and writes `bow1[d][b] = log((N_first(b) + 256 * p(b)) / (n_tok + 256))` for the first byte in scan order (word-start forward, word-end backward). Once `has_boundaries` is set, `lookup<Backward>` returns `bow1[d][b]` for 1-grams without mutating `table`;
  - **Lock-free per-order recurrence & backoff**: Computes the fallback `prior[d]` from $`q_0 = \mathrm{clamp}(n_{\mathrm{tok}} / n_{\mathrm{byte}}, 10^{-4}, 0.9999)`$, then builds `boundary[d][len]` in ascending `len = 1..order`, reading only finalized `1..len-1` tables for `q_suf = -expm1(lookup_boundary<Backward>(..., len-1).cont)` and storing $`(N_{\mathrm{end}}(h) + q_{\mathrm{suf}}) / (N_{\mathrm{tot}}(h) + 1)`$. `pack_boundary` packs `log(q)` and `log1p(-q)` as two `float`s in one `uint64_t` slot; lookups probe `len` down to `1` before falling back to `prior[d]`.

### 3. Register-Level BNLM Viterbi (`bnlm_count_chunk`, `_core.cpp`)

Each row of the mathematical $`n \times n`$ transition matrix has only two non-$`-\infty`$ entries, so matrix operations reduce to a fixed-length register recurrence. Classic and calibrated modes **share the exact same inner loop**, differing only in the transition weights selected by `has_boundaries`:

```cpp
for (int j = 0; j < ord; ++j) {
    if (prev[j] == NEG_INF) continue;  // dead states skip hash lookups
    const auto [le, lc] = model.has_boundaries ? model.lookup_boundary<Backward>(ctx, j + 1) : BoundaryScore{0.0, 0.0};
    cont[j] = prev[j] + lc;            // continuation score (lc = 0 in classic mode)
    best_cut = max(best_cut, prev[j] + le);  // cut score (le = 0 in classic mode, i.e. T_{u,v} = 0)
}
curr[0] = best_cut + nodes[0];  // start a new token
for (int j = 1; j < ord; ++j)   // continue token; saturates via max(cont[j-1], cont[j]) at j == ord - 1
    curr[j] = cont[j - 1] + nodes[j];
```

Here `ctx = w >> 8` captures the `j + 1` bytes preceding position `i` in scan order, matching the calibration table keys exactly. The unigram emission `nodes[0]` uniformly calls `model.lookup<Backward>(pack_ngram(w, 1))`, returning `bow1` for that direction once calibrated. Both directions share the exact same `routes` backpointers and 8 KB coalescing-window logic:
- **Zero-copy backward view (`bnlm_count_chunk<true>`)**: Reads bytes right-to-left via `byte_at(idx) = text[n - 1 - idx]`; a scan span `[s, e)` maps directly to the contiguous original slice `text[n - pos - e .. n - pos - s)` with no string reversal;
- **Emission key reversal (`reverse_ngram_key`)**: Applies `bswap64` to the backward rolling key, shifts out the old length byte, and re-packs via `pack_ngram` to query the forward substring table—verified bit-identical to "forward-train on reversed bytes then reverse pieces" across all orders and calibration modes;
- **Backward `ensure_unicode`**: Forbidding cuts before UTF-8 continuation bytes in the original text is equivalent to forbidding new scan tokens when `byte_at(pos + i - 1)` (the adjacent byte to the right in the original text) is a continuation byte, keeping multi-byte pieces valid.

Context keys roll forward byte-by-byte via `w = (w << 8) | byte`. Introduced in v0.8.1 and unified in v0.8.2 via `MISSING_NGRAM_PENALTY`, `model.lookup` returns a finite `-1000.0` penalty for pruned N-grams, working with `ensure_unicode`'s continuation-byte start ban so rare characters never kill the DP path or split mid-character (with `ensure_unicode=False`, results are equivalent to $`-\infty`$). Extracted candidate pieces are stored in a `FlatStrMap` backed by an arena allocator, avoiding per-string `malloc`. Since v0.8.2, BNLM uses **8 KB survivor-coalescing windows** (capping `routes` at ~48 KB per thread): for non-final windows, all `ord` states are traced back along `routes` until they coalesce at a single `(k, state)` and reach a token start (`state == 0`), committing only that finalized prefix; if they fail to coalesce or reach `k == 0` (an ultra-long token spanning the window), the window doubles and recomputes. Dead-state (`NEG_INF`) sentinel backpointers only make coalescence more conservative, never premature.

### 4. Parallel Candidate Pruning (`cpp_prune` & `fuse_coarse_pools`, `_core.cpp`)

All pruning rounds share a single `DoubleArrayTrie` instance to reuse underlying buffers, and each round only needs deterministic Viterbi over "short pieces already in the vocabulary" (decoding each piece whole, naturally matching cross-line inference). The schedule is a single halving trajectory: filter count `<2` and over-length pieces with one redistribution; while `n > max(256, 4 * max_target)`, keep the top half by count via $`O(n)`$ `std::nth_element` (landing on the switch point on the final round) and redistribute; upon crossing the switch point, run a full `compact` directly (with no hard count cutoff); then for each target size repeatedly call `refine_to(max(target, n / 2))`—computing exact deletion $`\Delta\mathrm{NLL}`$ via `deletion_costs` in parallel, selecting the top half deterministically via `nth_element` + partial `sort`, and running `compact`.

Re-tokenization reuses `unigram_decode<false, false>` (order-independent counting skips the final reverse) with `parallel_for`: self-retokenization skips self-hit writes and accumulates only non-trivial splits into thread-local `FlatU64Map`s, switching to dense per-thread arrays merged in fixed thread order only when `items.size() >= vocab.size() * n_threads` (dense enough to amortize zeroing, avoiding hundreds of MB of sparse clearing on large vocabularies; integer addition is exact). `compact` redistributes counts, refreshes scores, and iterates wasted-piece elimination on the same Trie structure; removing pieces only disables terminals and remaps surviving IDs. `deletion_costs` then reuses that structure and obtains current scores and the total count through `refresh_unigram`, without rebuilding it. `deletion_costs` (since v0.8.3) runs a miniature Viterbi DP per multi-byte piece with the whole-piece edge $`(0 \to |w|)`$ forbidden (reusing `thread_local` score and backpointer buffers), aggregates duplicate subword multiplicities, and evaluates the exact NLL cost in numerically stable `log1p` form; halving round-by-round with `compact` minimizes BPB loss while avoiding empty slots left by single-shot cuts. The entire process is strictly deterministic regardless of thread count.

---

## 3. Python Pipeline Layer (`tokenizer.py` / `pipeline.py` / `converters.py`)

`Tokenizer` (`tokenizer.py`) subclasses `_core.CoreTokenizer`. With default arguments and no `post_processor`, `encode` / `encode_batch` dispatch straight to C++ with a single boolean check. When advanced features are enabled, `_Options.pop_from` extracts Python-side options; for right truncation, `_early_truncate_length` lets C++ stop early to avoid wasted work. Both single and batch paths then go through `_apply_pipeline` and `_Encoded` for assembly, truncation, and padding:

| Component | Location | Key Implementation Details |
| :--- | :--- | :--- |
| `_Options` / `_pack_output` | `tokenizer.py` | Dataclass absorbing 12 truncation/padding/tensor options; `_pack_output` formats tuple / dict / NumPy / PyTorch outputs |
| Offset mapping | `tokenizer.py` | C++ records byte spans; `_byte_offsets_to_char_offsets` vectorizes conversion to char indices via `cumsum`, with `_align_nfc_chars` realigning spans when NFC alters the text |
| `AddedToken` / `add_tokens` / `add_special_tokens` | `pipeline.py` / `tokenizer.py` | Unified entry point: lists auto-assign IDs, dicts set explicit IDs; `atomic × special` orthogonally controls matching and decoding |
| `_Encoded` / `TemplateProcessor` | `pipeline.py` | `_Encoded` wraps `ids`, `type_ids`, `offsets` through the pipeline (supporting slicing and `padded`), generating `attention_mask` only at the output boundary; `TemplateProcessor` precompiles template steps for single/pair inputs |
| `FIMProcessor` / `IncrementalDecoder` | `pipeline.py` | PSM/SPM code infilling; streaming decode calls C++ `utf8_valid_prefix_len` (checking at most the last 3 bytes) to buffer incomplete UTF-8 tails |
| `apply_chat_template` | `tokenizer.py` | Jinja2 sandbox or Python callable rendering; string templates cache compilation by content (up to 32 entries), with fresh message/parameter contexts for every render, no output caching or pickle changes, and lazy Jinja2 imports; native AST extension `GenerationExtension` parses `{% generation %}` without regex rewriting or sentinel strings, producing `assistant_masks` in one pass from streamed char spans and `_Encoded.offsets` |
| `Trainer` reserved special tokens | `trainer.py` | `special_tokens` occupy fixed slots `3..3+K-1`, deducting `K` from the pruning budget so final vocab size equals `max_vocab_size` exactly and IDs stay stable across sizes; `train()` returns a ready-to-use `Tokenizer` directly |
| Ecosystem export | `converters.py` | `convert_to_sentencepiece`; `to_hf_tokenizer` achieves lossless HF Unigram export via GPT-2 byte-to-Unicode mapping + regex-free `ByteLevel` (token-identical across full segments); `to_transformers` wraps `PreTrainedTokenizerFast` |
