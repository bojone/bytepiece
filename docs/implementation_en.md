[Home](../README_en.md) · [Guide](guide_en.md) · [Algorithm](algorithm_en.md) · **Code** · [Benchmarks](benchmarks_en.md) · [Models](../models/README_en.md) · [Changelog](CHANGELOG_en.md) · [Tests](../tests/README_en.md) &nbsp;|&nbsp; [中文](implementation.md)

# BytePiece: Implementation Walkthrough

Trace `encode()` in the [tokenization engine](#1-tokenization-engine) or follow vocabulary construction in the [training engine](#2-training-engine). See [Algorithm](algorithm_en.md) for derivations.

## Repository Layout

| Source | Role |
| :--- | :--- |
| [`__init__.py`](../bytepiece/__init__.py) | Expose public classes and functions. |
| [`trainer.py`](../bytepiece/trainer.py) | Validate constraints, allocate reserved IDs, and return tokenizers. |
| [`tokenizer.py`](../bytepiece/tokenizer.py) | Manage model files and configuration, and expose encoding, decoding, batch and export methods. |
| [`pipeline.py`](../bytepiece/pipeline.py) | Assign IDs and handle offsets, templates, truncation, padding, output formats and incremental decoding. |
| [`converters.py`](../bytepiece/converters.py) | Export Hugging Face and SentencePiece models. |
| [`_core.cpp`](../bytepiece/_core.cpp) | Implement the double-array Trie, Viterbi decoding, sampling, and Grow-and-Prune. |

See [pyproject.toml](../pyproject.toml) and [setup.py](../setup.py) for the build. The C++17 extension handles computation; NumPy is the only required Python dependency.

### Reading `_core.cpp`

The source follows dependency order. Search for `// [N]` or `// [N.M]` to jump to a chapter or section. Two paths give an overview:

- **One encoding call**: Start at `encode_text` in `[3.5]`. For ordinary spans, `[2.3]` enumerates piece edges. The two recurrences in `[2.2]` determine which predecessor to keep, and `[2.4]` reconstructs the sequence of pieces.
- **One training run**: Start at `TrainingPlan::train` in `[8.4]`. Each round counts pieces in `[5.3]`, proposes merges in `[5.2]` and exports tiers that have reached their thresholds in `[8.3]`. For pruning, `[7.1]` and `[7.2]` supply unigram and higher-order evidence. Sections `[6.1]` and `[6.2]` select the deletion set.

| Source chapter | Question | Entry points |
| :--- | :--- | :--- |
| `[1]` Foundations | Who owns the buffers, workers and random streams? | `BigVec`, `PyRef`, `SplitMix64`, `parallel_for` |
| `[2]` Segmentation | How does one graph support optimal paths, sampling and alternative splits? | `DoubleArrayTrie`, `forward_scores`, `traceback` |
| `[3]` Tokenizer model | How are pieces stored, added tokens matched and models saved? | `TokenizerCore`, `BinLayout` |
| `[4]` Corpus traversal | How do parallel reads and counts preserve document order? | `CorpusReader`, `TokenStream`, `TokenCounts` |
| `[5]` Vocabulary growth | Which adjacent pieces should merge? | `PairRun`, `MergeRanking`, `Growth` |
| `[6]` Constrained pruning | How do we balance loss, vocabulary size and token count? | `DeletionCost`, `PruneTarget`, `solve_prune`, `UnigramPruner` |
| `[7]` Leave-one-out scoring | How do we estimate split costs while excluding a document? | `UnigramLoo`, `SplitBatch`, `Pruner` |
| `[8]` Training schedule | When should growth stop and each tier be exported? | `TrainingTier`, `TrainingPlan` |
| `[9]` CPython interface | How do Python arguments and results connect to the engine? | `py_encode`, `PyTokenizer_decode`, `py_train` |

## 1. Tokenization engine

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

### 2. Forward Viterbi & Perfect Sampling (`unigram_decode`, `_core.cpp`)

#### 2.1 Why Forward DP by Start Position?

Compared with enumerating suffix matches by end position, scanning forward from each start position $`s = 0 \dots n - 1`$ along the Trie provides several advantages:

- Every candidate edge $`(s, e)`$ is visited exactly once, operating purely on C++ arrays with zero Python object allocations.
- **Edge bounds**: An edge from $`s`$ ends at $`s \lt e \le s+\min(M,n-s)`$, where $`M`$ is the maximum allowed piece length and $`n-s`$ is the number of remaining bytes. The same bound covers the last byte.
- **First-hop peeling & short-circuiting**: Single-byte tokens are relaxed directly from `root[text[s]]`; if `!has_long`, the Trie is skipped entirely. Otherwise, the second-byte slot is computed from `root`'s embedded `base`, saving one `base[node]` load, and deeper nodes advance via `base/check + fwd_score`.
- **Deterministic tie-breaking**: For a fixed end position $`e`$, start positions $`s`$ are visited in increasing order—meaning token lengths are visited from longest to shortest. Combined with strict `if (sc > scores[e])` updates, ties deterministically keep the longest token.
- **One graph, two recurrences**: `forward_scores` visits edges in order of their start positions. `Viterbi` keeps the best score and its predecessor. `SamplePath` accumulates the log of the total path weight and samples one predecessor in proportion to its weight. Both use `traceback` to recover the path.
- **Alternative splits for pruning**: For an $`n`$-byte candidate, only the edge $`0\to n`$ spans the entire piece. By capping edge length at $`n-1`$, `alt_viterbi_split` uses the same `Viterbi` recurrence to find the best segmentation excluding the candidate itself.
- **Python boundary caches**: `get_py_id` lazily caches `PyLong` objects per token ID (using `Py_INCREF` for Python 3.8+ compatibility), and single-text encoding reuses `thread_local` `Ids/Offsets/Segmentation` buffers to avoid repeated heap allocations.

#### 2.2 Ring-Buffer Scores & Adaptive Backpointers

Exploiting the bounded horizon ($`e \le s + M`$), the `Segmentation` scratchpad compresses forward DP scores into a **ring buffer `ring`** of size $`M + 1`$ (power-of-two aligned; 64 `double`s = 512 bytes for typical models, L1-resident). Each step reads `ring[s & mask]` and immediately resets it to `NEG_INF` for reuse, eliminating full-length score allocation and clearing. Backpointers adapt to input length and `max_len`:
- **Standard inputs ($`n \le 65536`$, or $`M \gt 255`$)**: the forward pass records 4-byte `best_node[e]` (Trie node index), so backtracking fetches `(id, len)` from `trie.val[node]` in O(1) without re-walking the Trie;
- **Very long single texts ($`n \gt 65536`$ and $`M \le 255`$)**: switches to 1-byte `best_len[e]` (shrinking backpointer memory 4×, e.g. 256 MB → 64 MB on a 64 MB string), recovering `s = e - best_len[e]` and re-walking the guaranteed-valid Trie path over `text[s:e]` for the token ID.

Reverse-order token IDs are appended directly to the output vector and reversed in place via `std::reverse` (pure pointer swaps, no intermediate arrays or second copy):

```cpp
size_t old_size = out.size();
for (int32_t e = end_pos; e > 0;) {
    int32_t node = best_node[e];
    int32_t s = e - trie.val[node].len;
    out.push_back(trie.val[node].id);
    if constexpr (WithOffsets) offsets->emplace_back(base + s, base + e);
    e = s;
}
std::reverse(out.begin() + old_size, out.end());
```

This avoids intermediate byte-slice copies and dictionary lookups, keeping the entire pass on contiguous arrays. `tokenize()` returns cached `PyBytes` objects by ID (`get_py_piece`), avoiding repeated bytes creation.

#### 2.3 Perfect Sampling & RNG

When `alpha >= 0`, `SamplePath` maintains the log-partition via `logsumexp` and performs reservoir sampling with probability $`\exp(x - \mathrm{lse})`$. Randomness comes from `SplitMix64` (`_core.cpp`): seeded from a high-resolution clock when unset, or reproducible after `set_seed(k)`. Batch encoding derives an independent sub-seed per document index (`derive_seed`), making sampling results independent of thread scheduling.

![Full-Segment Deterministic Viterbi and Linear-Time Perfect Sampling](assets/viterbi_sampling_en.svg)

### 3. Text Preprocessing & Special Tokens (`TokenizerCore::encode_text`, `_core.cpp`)

- **NFC fast path (RAII `Utf8Text`)**: Pure-ASCII inputs bypass NFC and read CPython's internal buffer directly. Non-ASCII inputs invoke a cached `unicodedata.normalize` C function via `PyObject_Vectorcall` (zero tuple allocation on Python 3.9+) and reuse `PyUnicode`'s cached UTF-8 representation. `Utf8Text` always holds a strong reference to the buffer owner, keeping temporary ASCII / bytes from generators alive until batch decoding finishes; destruction releases the reference without copying text.
- **Full-segment decoding with a 1 GB safety cap (`segment_range`)**: Newlines are treated as ordinary bytes, and each plain-text segment between special tokens is decoded in a single `unigram_decode` call (full-length exact for both Viterbi and perfect sampling). Only segments exceeding 1 GB (`kMaxSegmentBytes`) are split by backtracking `max_len` along the optimal path, preventing `int32_t` index overflow and bounding backpointer memory on extreme inputs.
- **Orthogonal two-flag added tokens (`set_added_tokens` / `find_special`)**: Unlike SentencePiece's single enum or HuggingFace's dual APIs, BytePiece decomposes added tokens into two orthogonal switches—`atomic` (match atomically in raw text) and `special` (skip during decoding):
  - `atomic=True, special=True`: Chat/FIM control tokens (matched atomically, skipped on decode);
  - `atomic=True, special=False`: Domain atomic words (matched atomically, kept on decode);
  - `atomic=False, special=True`: Pure structural control tokens (never inserted into the matching Trie—zero overhead and immune to text injection; inserted programmatically by ID only).
  Only `atomic=True` tokens enter `special_trie` and mark `special_first_byte[256]`, so registering no atomic tokens incurs zero overhead. When all atomic tokens share the same first byte (e.g., `<s>` and `<|im_start|>` both start with `<`, giving `special_first_count == 1`), the pre-scanner jumps directly between candidate positions using the C standard library's SIMD-optimized `memchr`, eliminating per-byte call overhead. Registration validates ID collisions upfront in C++ (forbidding overwriting normal pieces, clobbering non-identical built-in IDs `0/1/2`, or sharing an ID across distinct tokens) and leaves state untouched on failure. `allowed_special` / `disallowed_special` masks index into `added_str2idx` by token name; a blocklist hit reports the exact token ID and byte offset via `EncodeError`, and batch encoding records the smallest failing batch index so errors point directly to the offending input line.
- **Batch encoding**: `Utf8Text` holds the normalized input. `EncodedText` stores one document's IDs, offsets and error. `encode_rows` derives a seed from each input index and fills the rows in parallel. A failure skips only rows with larger indices. Even if row 128 fails first, an error in row 1 takes precedence.
- **Flat output**: `pack_flat` computes offsets by summing row lengths, then copies each row into its assigned range. Encoding allows one additional thread per 16 KiB of input. Copying allows one additional thread per MiB of output, up to the encoding thread count.
- **Batch decoding**: `decode` and `decode_batch` request a contiguous view via `PyObject_GetBuffer`. `native_id_buffer` checks whether the view holds a 1D array of native 32- or 64-bit integers (NumPy, `array.array`, `memoryview`). Other iterables go through `PySequence_Fast`. Both paths share ID validation, special-token filtering and UTF-8 assembly. `decode_batch` reuses a single string buffer within each call and returns a separate Python string for each row.

### 4. Binary Format, Lazy Construction & mmap

**One layout for both directions.** A `.bpk` file starts with a 64-byte `BinHeader`, whose first eight bytes are the magic string `BPC20002`. `BinLayout::init` computes each section's offset from the header, aligning sections to eight bytes. `serialize` uses the layout to size and populate the output. `load_binary` checks the same layout against the file length before creating views.

| Storage order | Contents | Ownership after loading |
| :--- | :--- | :--- |
| Piece lengths and `is_str` | Byte length and type per ID | Combined into `PieceSlot` records |
| `scores` and `counts` | `float64` log scores and `uint64_t` raw frequencies | Copied into model arrays; version 2 omits counts, which default to zero |
| `blob` and `added` | Piece bytes and added-token attributes | `PieceSlot` refers to the original bytes; `register_added` restores the added tokens |
| Regular and special tries | Two sets of `base`, `check` and `val` | `BinTrie::map` refers directly to the buffer |

**Mapping lifetime.** The extension holds a buffer view for the lifetime of the model. `get_py_piece` creates Python objects on first access to each ID, and `ensure_piece2id` builds the reverse map on first lookup. The writer emits version 3. A zero `BinSpecMeta::flags` field in a legacy model enables both `atomic` and `special`.

**Passing models between processes.** In `tokenizer.py`, `__reduce__` passes the result of `to_bytes()` to the constructor and `__setstate__` restores the Python configuration. The receiving process uses the two tries stored in the model.

## 2. Training engine

`Trainer.train()` validates inputs and calls `_core.train`. C++ runs Grow and Prune, returning pieces and counts. Python uses `_number_pieces` to assign ordinary IDs around the reserved ones and constructs a `Tokenizer` directly. With `verbose=True`, `Progress` reports stage timings to `stderr`.

![BytePiece Grow-and-Prune: unigram growth and optional higher-order pruning with a prefix cache](assets/architecture_en.svg)

### 1. Grow · Input and byte-pair counts

- **Reading and batching**: The main thread reads the Python iterable, normalizes `str` inputs to NFC and uses `bytes` inputs verbatim. After each input, it sends the batch to a bounded `BatchQueue` if it has accumulated at least 1,000 chunks or 4 MiB. Worker threads process batches concurrently.
- **Digits and document boundaries**: By default `split_training_chunks` preserves whole documents. With `isolate_digits=1`, each ASCII digit gets its own chunk. Larger integers and `'inf'` keep each digit run intact and apply the `min(max_piece_length, isolate_digits)` piece limit during Grow. LOO treats each digit or non-digit chunk as a separate document.
- **Round 0 counts bytes directly**: With only the 256 single bytes in the vocabulary, each text has one segmentation. Each worker uses `ByteCounts` to collect byte frequencies and a dense $`256 \times 256`$ matrix of pair counts (512 KiB) in one pass. `MergeRanking::seed` adds up to 256 pieces by merge gain. Unseen bytes get a count of one in the vocabulary. Compression uses the actual number of bytes.
- **One rule for repeated pieces**: `PairRun` handles runs of equal bytes in Round 0 and equal pieces in later rounds. For `aaaab`, it counts two disjoint occurrences of `aa` and one occurrence of `ab`. The two candidate merges are evaluated independently.
- **Dual-tier zero-overhead corpus cache (`CorpusCache`: 16 MiB RAM slabs / anonymous `SpillFile` `pread` spill)**:
  - For corpora $`\le \text{cache\_mb}`$ (default 4,096 MiB), normalized bytes are stored in fixed **16 MiB RAM slabs** allocated via `BigAlloc` (`mmap` / `VirtualAlloc` + Linux Transparent Huge Pages, returning freed pages directly to the kernel with zero `malloc` arena retention), eliminating `std::vector` 2× reallocation spikes, and scheduled in descending length order (LPT) so all subsequent rounds run purely in C++ memory with zero GIL contention;
  - Above `cache_mb` (e.g., 10–30 GB corpora), POSIX builds spill automatically to an anonymous `SpillFile` (`mkstemp` + immediate `unlink`, leaving zero files even on crash, freeing each RAM slab right after writing it). Subsequent rounds read pre-grouped **~1 MiB contiguous byte batches** via `::pread` into small per-thread buffers—**avoiding repeated Python JSON/NFC passes while also eliminating the multi-GB `VmHWM` page-table bloat of `mmap(MAP_SHARED)`** (falling back cleanly to zero-disk `feed_texts_pipeline` on Windows or when `cache_mb=0`).

### 2. Grow · Segmentation and UTF-8 checks

`TrainingPlan::train` calls `seed` to initialize the vocabulary, then alternates `Growth::step` with `export_from` for tiers that have reached their thresholds. Each growth step scans the corpus once for token and pair counts and proposes additions at a fixed factor of `kGrowth = 1.5`. Intermediate outputs take a snapshot, leaving the growth trajectory intact.

- **Scheduling and output order**: `CorpusReader::scan` presents in-memory slabs, temporary files and streaming input as batches of byte spans. For counts alone, the in-memory path schedules long spans first. Higher-order models also need the original order, so workers publish results by batch index. `TokenStream::join` uses prefix sums to locate each batch's tokens and document lengths in the output.
- **Windows and traceback**: Growth and pruning share `TrainingDecoder::decode`. Spans up to 16 MiB use a single Viterbi pass. Longer spans use successive windows. Windows advance left to right, but traceback emits `ids` from right to left within a window. Pair counting reads `(ids[j], ids[j - 1])` and carries the last piece and pairing state across windows. The token stream stores IDs in forward order.
- **Counting and compaction**: `TokenCounts::reduce` combines the workers' counts. A multi-byte piece with zero frequency cannot occur in a pair. Keep the current IDs until pair ranking finishes, then remove these pieces. Their byte strings stay in `Growth::tried` to prevent reintroduction.
- **6-state UTF-8 merge gating (`utf8_piece_kind` / `utf8_merge_ok`)**: Each round packs piece byte length and the 3-bit UTF-8 state into one array `pmeta[id] = (plen << 3) | ukind` (`ukind`: `0=COMPLETE`, `1=CONT`, `2..4=NEED1..3`, `5=INVALID`). The inner loop checks `(ku == 0 && kv == 0) || (ku >= 2 && ku <= 4 && kv == 1)` in a single instruction, letting valid multi-byte characters close cleanly while blocking all cross-character partial-byte merges before they enter the hash table.

### 3. Grow · Sharded counts and multiple outputs

- **8-byte single-word slots**: For $`V \lt 2^{20}`$, `(u << 20) | v` (high 40 bits) and a 24-bit saturating count (low 24 bits, spilling `0xFFFFFF` to a tiny `overflow` map) pack into a single `uint64_t`. Compared to conventional 16-byte `(key, count)` slots, pair-table memory is **cut in half** and cache-line density doubles.
- **Reused locals + 256-shard reduction**: Workers reuse cache-line-aligned `Growth::Worker::pairs` (`1 << 18` slots = 2 MiB/thread, cleared rather than reallocated across rounds), checking load every 128 inserts and flushing into 256 cache-line-aligned mutex-sharded tables (eliminating cross-thread false sharing).
- **From counts to gains**: `MergeRanking::score` applies the same formula to dense and sharded counts. `decrease(x, f)` implements $`A(x,f)=\phi(x)-\phi(x-f)`$ from Algorithm §3.1. Merging `uu` consumes two copies of `u`, so the cost is $`A(C_u,2f)`$. Only pairs with at least two occurrences and positive gain qualify.
- **Rank pairs, then deduplicate byte strings**: Sort by decreasing gain, then decreasing frequency, then lexicographically by the left and right byte strings. `select` keeps the top `max(3 * need + 512, 4096)` pairs per shard and releases the shard. The global top $`k`$ pairs lie in the union of the per-shard top $`k`$ pairs. `append` joins pieces in rank order and skips previously tried strings. For example, `a + bc` and `ab + c` yield just one `abc`. If necessary, it fills the remaining slots from the retained candidates.

**Export before adding new pieces.** Suppose a round starts with $`V`$ pieces and a tier requests $`K_i`$ pieces after reserving special tokens. `TrainingPlan::take_due` selects this tier when $`V \ge \lceil 1.5 K_i \rceil`$. The counts belong to the vocabulary just scanned, so take a snapshot of the surviving pieces before appending candidates. If there are no candidates, all remaining tiers enter pruning together.

For example, with just the three built-in symbols, a request for `[803, 259, 403, 403]` gets its second output from the initial byte vocabulary. The last two tiers prune independently once the vocabulary reaches 600 pieces, and the first tier waits for 1200. `TrainingTier::index` restores the requested order. With `ensure_unicode=True`, `strip_incomplete_utf8` folds incomplete prefixes back into bytes in the snapshot. They remain available for extension in the next growth round.

<details>
<summary>When does Grow stop with a compression floor alone?</summary>

Each compression-only tier tracks its own leave-one-out loss. Once the compression ratio $`B/T`$ reaches a tier's floor, `TrainingPlan::probe` measures the loss of the current snapshot. All qualifying tiers share this measurement. `TrainingTier::observe` compares the result with the tier's previous loss. The first increase sets a threshold of $`\lceil 1.5^2 V\rceil`$, allowing room for two more growth steps. If candidates run out or the vocabulary reaches the $`2^{20}-1`$ piece limit first, export the current vocabulary.

</details>

### 4. Prune · Scoring and selecting deletions

Once the final tier reaches its threshold, `Final Sync` refreshes token frequencies without building a pair table. If a round runs out of candidates, its counts are already available. Before the last export, `TrainingPlan::train` releases the `Growth` workspace and keeps the corpus available for re-tokenization. `export_from` selects the scorer by order:

| Entry point | Input | Deletion cost |
| :--- | :--- | :--- |
| `unigram_prune` | Counts and LOO corrections | Compute first-order loss for each replacement. |
| `anygram_prune` | Token sequences by document | Estimate corpus-wide split costs with the any-gram base model or its cached counterpart. |

Both scorers write a `DeletionCost` for each vocabulary ID. `loss` is the loss after the split minus the original loss, in nats for unigrams or bits for higher orders. `extra_tokens` is the token increase for that split alone. Single bytes always have infinite deletion cost.

`PruneTarget` holds two limits: $`K`$ usable pieces after reserving IDs, and $`B/C`$ tokens in the training corpus. An omitted constraint has no upper bound. With $`r`$ rounds left in this stage, `share` converts the deletion quota $`D`$ and remaining budget $`B_{\text{tok}}`$ from Algorithm §3.5 into $`\lceil D/r\rceil`$ and $`B_{\text{tok}}/r`$ for this round. For example, with five deletions required, nine extra tokens available and two rounds left, the first round must delete at least three pieces with a budget of 4.5 tokens. The next round recalculates both limits from the surviving vocabulary and its counts.

Start at `UnigramPruner::prune_to` in `[6.8]`. During training, each tier shrinks its own snapshot to the cap, then uses the LOO correction for up to two further rounds of optional deletions. For external count tables, `prune_counts` takes successive snapshots along one pruning path. Consider the split `aba → a + b + a`:

1. **Score the split.** Four occurrences of `aba` add eight copies of `a` and four of `b`, increasing the corpus length by eight tokens. `UnigramLoss::evaluate` in `[6.4]` combines repeated subpieces before scoring. Because the logarithm is nonlinear, scoring two independent increments of four for `a` would give the wrong loss.
2. **Update the vocabulary.** If `aba` is selected, `compact` in `[6.5]` removes it and `reindex` updates the mapping between surviving IDs and trie terminals.
3. **Redistribute counts.** `redistribute` in `[6.6]` segments removed pieces under the surviving vocabulary and transfers their counts to the replacements. `drop_dead` re-segments survivors and removes zero counts until the vocabulary size stabilizes. `refine` in `[6.7]` combines these operations into a pruning round.

`PruneRanking::select` picks pieces at a fixed token price. It rounds costs to the nearest millionth, breaking ties by shorter length and then by ascending byte string. `solve_prune` checks token growth for the entire set with `eval_nested_inc`: mask all selected pieces, segment their byte strings, then restore their scores. The returned IDs directly identify the pieces to remove.

<details>
<summary>Order 1: counts and document histograms</summary>

`unigram_loo` collects the total count $`C_w`$ and the histogram $`H(w,c)`$ from the same segmentation. The histogram counts documents containing exactly $`c`$ copies of piece $`w`$. For example, if two documents contain 2 and 3 copies, holding out each in turn leaves 3 and 2 copies respectively. `UnigramLoo::finish` groups contributions by within-document frequency:

$$
\Phi_{\mathrm{LOO}}(w)=\sum_{c\ge 1} H(w,c)\thinspace c\ln(C_w-c+\varepsilon).
$$

`record` stores three cases separately. For $`c=1`$, increment `singles`. For $`2\le c\lt 2^{20}`$, pack the ID and count into a key and shard by the low eight bits of the ID. Store larger counts separately. Each piece belongs to one shard. For $`c\ge 2`$, `q1e6` rounds each document's contribution to the nearest millionth of a nat before integer reduction.

- **Pruning**: `UnigramPruner` computes $`\delta\Phi(w)=\min(0,\thinspace\Phi_{\mathrm{LOO}}(w)-C_w\ln C_w)`$ once and reuses it across rounds. `compact` moves each correction together with its piece. Given only external counts, `Tokenizer(pieces, drop_dead=True)` uses maximum likelihood.
- **Growth stopping probe**: `UnigramLoo::loss` also uses document lengths $`T_d`$ for the denominator. The result is $`\sum_d T_d\ln(T-T_d+\varepsilon |V|)-\sum_w\Phi_{\mathrm{LOO}}(w)`$. Merging the length histograms before summing in increasing length order keeps floating-point reduction independent of worker scheduling.

</details>

<details>
<summary>Higher orders: replacements and C interface</summary>

For higher orders (`order >= 2` or `'inf'`), [`Trainer._build_anygram_config`](../bytepiece/trainer.py) retrieves native function pointers from `any-gram>=0.2.0`. `AnyGramConfig::train` calls `ag_fit_trainer` to fit the current tokenization. The handle calls `ag_free` when it goes out of scope. The C interface represents unbounded order as `0`.

- **Growth stopping probe:** when only `min_compression` is set, `Pruner::probe` calls `ag_score_loo` to measure the base model’s total leave-one-document-out cost at the requested order.
- **Pruning:** `Pruner::anygram_prune` calls `ag_score_delete_words_ex`. `Trainer.cache` determines the last argument, `options`: `1` enables the document-prefix cache (default), and `0` uses only the base. The separate `cache_mb` setting controls the capacity of `CorpusCache` for reading the corpus.

Higher-order pruning runs for at most two rounds. Each round has four steps:

1. **Re-tokenize**. `encode_stream` produces `(tokens, lens)` in document order while counting tokens. `apply_counts` keeps at least one count for each byte. `refresh_scores` updates scores in the existing trie.
2. **Find alternative splits**. `SplitBatch` computes replacements for multi-byte pieces in parallel, then packs them in ID order. Candidate `i` has original ID `words[i]` and replacement `pieces[offsets[i]:offsets[i+1]]`.
3. **Convert gains to costs**. `ag_score_delete_words_ex` returns split gains and occurrence counts at `loo=1`. Version 0.2.0 writes the total gain to `left` and zero to `right`. `AnyGramConfig::deletions` computes `-(left[i] + right[i])` to obtain the change in bits (after minus before) and stores it in the `DeletionCost` for the original ID. Splitting $`c`$ occurrences into $`k`$ pieces each adds $`(k-1)c`$ tokens.
4. **Apply the budgets**. Unused multi-byte pieces count toward the deletion quota. `PruneTarget::share` computes this round’s quota and token budget for `solve_prune`. After the last deletion, refresh counts and run `unigram_prune` to remove dead pieces. If higher-order fitting or deletion scoring fails, pruning falls back to unigrams. Corpus read errors propagate to Python.

</details>

## 3. Python pipeline

Start with `encode` or `encode_batch` in [`tokenizer.py`](../bytepiece/tokenizer.py) §5. Both call C++ directly with default options and no post-processor. For concatenation, truncation or structured output, continue to `_Pipeline` in [`pipeline.py`](../bytepiece/pipeline.py) §5. Each request parses its options once. Single texts, pairs and batches share one row transformation.

### 1. From a single row to a batch

1. **Prepare arguments.** `_Options.pop_from` extracts Python options and leaves the remaining arguments for the native methods. For right truncation without overflow windows, `native_limit` reserves space for BOS, EOS and template tokens before limiting the prefix returned by C++.
2. **Align one row.** `_row` assembles IDs, types and offsets via `_Encoded.from_native`, then applies `TemplateProcessor` or concatenates a pair. `truncate` slices the three fields together. Left and right windows advance in opposite directions with the same step, `max_length - stride`.
3. **Align multiple rows.** `single` can return this row directly. `batch` processes all rows before computing a width from their truncated lengths. `pad_and_mask` creates padding and attention masks together. `_pack` returns the requested fields as lists, tuples, dictionaries or tensors.

For example, apply `<bos> $A <eos>` to `['a', 'abc']` with the default byte vocabulary and pad on the right to the longest row. The first row becomes `<bos> a <eos> <pad> <pad>` with the mask `[1, 1, 1, 0, 0]`. Template tokens and padding both have `(0, 0)` offsets, but the template tokens participate in attention. The mask therefore uses the row length before padding.

### 2. Where to look next

Section numbers below refer to the `# [number]` markers in each Python file.

| Question | Source | Implementation |
| :--- | :--- | :--- |
| How are IDs assigned? | `pipeline.py` §1, `trainer.py` §4 | `_assign_ids` registers tokens and `_number_pieces` orders ordinary pieces by length and bytes. Both use `_available_ids` to skip occupied IDs. |
| How do byte offsets map back to the input? | `pipeline.py` §3 | For offset-only requests, C++ returns character positions directly when NFC preserves the text. If NFC changes the text, Python aligns the positions to the original string with `_align_nfc_chars`. |
| Which tokens belong to an assistant reply? | `pipeline.py` §6 | Jinja2 loads on demand and caches up to 32 compiled templates. `_render_chat` records the character spans of `{% generation %}` blocks and `_assistant_mask` marks overlapping tokens. |
| How are incomplete characters handled? | `pipeline.py` §7 | `IncrementalDecoder` uses `utf8_valid_prefix_len` to find the prefix ready to emit and retains the trailing bytes for the next token. |
| How do exporters share a vocabulary? | `converters.py` §1–4 | Both exporters iterate in ID order. SentencePiece uses byte fallback, while Hugging Face uses the GPT-2 byte mapping and `ByteLevel` with regex splitting disabled. |
