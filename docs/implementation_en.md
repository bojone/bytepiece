[Home](../README_en.md) · [Guide](guide_en.md) · [Algorithm](algorithm_en.md) · **Implementation** · [Benchmarks](benchmarks_en.md) · [Models](../models/README_en.md) · [Changelog](CHANGELOG_en.md) · [Tests](../tests/README_en.md) &nbsp;|&nbsp; [中文](implementation.md)

# BytePiece implementation

Suppose `encode('abc')` can choose `a + bc`, `ab + c` or `a + b + c`. Which path scores highest? If the training vocabulary also contains `abc`, estimating its deletion cost means excluding that single edge and asking the same question. BytePiece 1.0.2 uses the same prefix search, forward pass and traceback for both tasks.

[Repository layout](#repository-layout) · [1. Tokenization engine](#1-tokenization-engine) · [2. Training engine](#2-training-engine) · [3. Python pipeline](#3-python-pipeline) · [Derivations](algorithm_en.md)

## Repository layout

| Source | Role |
| :--- | :--- |
| [`__init__.py`](../bytepiece/__init__.py) | Exposes the public classes and version number. |
| [`tokenizer.py`](../bytepiece/tokenizer.py) | Loads and saves models and dispatches single and batch encoding requests. |
| [`trainer.py`](../bytepiece/trainer.py) | Collects constraints for each training tier, reserves IDs and builds the resulting tokenizers. |
| [`pipeline.py`](../bytepiece/pipeline.py) | Assigns IDs and handles offsets, templates, truncation, padding, output formats and incremental decoding. |
| [`converters.py`](../bytepiece/converters.py) | Exports models to SentencePiece, Hugging Face and Transformers. |
| [`_core.cpp`](../bytepiece/_core.cpp) | Implements segmentation, sampling, decoding, model mapping and Grow-and-Prune training in C++17. |

See [pyproject.toml](../pyproject.toml) and [setup.py](../setup.py) for the build configuration. The basic installation requires Python 3.8 or later and NumPy. Higher-order training also requires `any-gram>=0.2.0`.

### Reading `_core.cpp`

The source follows dependency order. Search for `// [N]` or `// [N.M]` to jump to a chapter or section. To follow calls instead, start at one of two entry points:

- **One encoding call**: `py_encode` in `[9.4]` prepares the input. `encode_text` in `[3.5]` isolates ordinary text spans. For each span, `[2.3]` enumerates edges, `[2.2]` chooses a predecessor and `[2.4]` recovers the sequence of pieces.
- **One training run**: `TrainingPlan::train` in `[8.4]` schedules the rounds. Section `[5.3]` counts pieces, `[5.2]` proposes merges and `[8.3]` exports tiers that have reached their thresholds. For pruning, `[7.1]` and `[7.2]` supply the data for unigram and higher-order scoring. Sections `[6.1]` and `[6.2]` select the deletion set.

| Source chapter | Question | Entry points |
| :--- | :--- | :--- |
| `[1]` Foundations | Who owns the buffers and assigns work and random seeds? | `BigVec`, `PyRef`, `SplitMix64`, `parallel_for` |
| `[2]` Segmentation | How do we find the best path, sample paths and compute alternative splits? | `DoubleArrayTrie`, `forward_scores`, `traceback` |
| `[3]` Tokenizer model | How are pieces stored, registered tokens matched and models saved? | `TokenizerCore`, `BinLayout` |
| `[4]` Corpus traversal | How do parallel counts preserve document order? | `CorpusReader`, `TokenStream`, `TokenCounts` |
| `[5]` Vocabulary growth | Which adjacent pieces should merge? | `PairRun`, `MergeRanking`, `Growth` |
| `[6]` Constrained pruning | How do we balance loss, vocabulary size and token count? | `DeletionCost`, `PruneTarget`, `solve_prune`, `UnigramPruner` |
| `[7]` Leave-one-out scoring | How do leave-one-document-out statistics inform split costs? | `UnigramLoo`, `SplitBatch`, `Pruner` |
| `[8]` Training schedule | When should growth stop and each tier be exported? | `TrainingTier`, `TrainingPlan` |
| `[9]` CPython interface | How are arguments, results and errors passed across the interface? | `py_encode`, `PyTokenizer_decode`, `py_train` |

## 1. Tokenization engine

### 1.1 The double-array trie

Suppose `a` and `ab` are both in the vocabulary. A scan from the first byte of `abc` must report a match at `a` and keep looking for `ab`. Each trie node answers two independent questions: **Can the scan continue?** and **Can a piece end here?**

| Array | How to read it |
| :--- | :--- |
| `base[node]` | XOR this value with the input byte to get a candidate child: `next = base[node] ^ byte`. |
| `check[next]` | The slot belongs to the current parent only if this value equals `node`. An empty slot holds `-1`. |
| `val[node]` | A 16-byte `TrieVal` holds `double score`, `int32_t id` and `uint32_t len`. A nonterminal has `id = -1`. |

**Address bounds.** A byte can change only the low eight bits. All 256 candidate children of a node therefore lie in one block of 256 slots. If every `base` is nonnegative and `(max_base | 0xFF) < size`, the forward scan can use `step<false>`. This skips `next < size` but still checks the parent. Tries built in memory satisfy this condition. When loading a binary model, `build_accelerators()` scans `base` in the ordinary trie and sets `xor_padded` accordingly. If the condition fails, `unigram_decode` uses a forward scan with `Checked=true`.

**Choosing `base`.** `build()` sorts entries by `(piece, id)` and keeps the smallest ID for each distinct byte string. It then traverses the prefixes depth first with an explicit stack. Suppose the first child has byte `b` and the candidate empty slot is `pos`. Setting `cand = pos ^ b` gives `cand ^ b == pos`. The builder accepts `cand` as the new `base` if it is nonzero and all the other children also land in empty slots.

- For one child, start at the earliest free slot, `first_free`. This fills holes in earlier blocks.
- For multiple children, start at `max(first_free, multi_free)`. If at least 16 probes fail before a position works, advance `multi_free` to that position. The next group of children can skip those probes.

Finally, the builder trims empty slots beyond `keep = (max_base | 0xFF) + 1`, preserving the entire last addressable block. The vectors `base_vec`, `check_vec` and `val_vec` own the arrays in a freshly built trie. With `set_view()`, the same lookup code can read arrays in a binary buffer or an `mmap` region.

**What does the forward scan read?** `init_root()` builds two lookup tables. The first byte indexes `root[256]`. Each 32-byte `RootEntry` has 32-byte alignment and caches `score`, `node`, `id` and `base`. The builder or loader then sets `has_long` for initial bytes of multibyte pieces. The second table, `fwd_score`, stores one 8-byte `double` per slot, with `NEG_INF` for nonterminals. Encoding reads both tables. Pruning can refresh the scores separately.

> **Historical measurements.** The compact layout reduced slot counts by about 50% for an 80k vocabulary and 37% for a 240k vocabulary. The `.bpk` files shrank by about 30%. In a separate comparison on a 500k vocabulary, introducing `multi_free` cut build time from 48.3 s to 0.98 s (about 49×) and increased `.bpk` size by 0.03%. The two comparisons measure layout and search strategy, respectively.

### 1.2 Viterbi tokenization and perfect sampling

#### 1.2.1 Why iterate over starting positions?

Let a window contain $`n`$ bytes and let $`L`$ be the maximum allowed piece length. Forward dynamic programming (DP) works here because all edges point to the right. By the time `forward_scores` reaches start position $`s`$, it has processed every incoming edge to $`s`$. It can now enumerate the outgoing edges. Their endpoints satisfy $`s\lt e\le s+\min(L,n-s)`$.

1. Read the single-byte match from `root[text[s]]` and try to update endpoint $`s+1`$. Move to the next start if `has_long` is false or only one byte remains.
2. Use the cached `base` to locate the slot for the second byte. Continue along `base` and `check`, updating the endpoint at each valid `fwd_score`. Stop at a mismatch or the length limit.
3. Each eligible edge is visited once. `Viterbi` replaces a predecessor only when `path > best`. For a given endpoint, earlier starts give longer final pieces. Ties therefore favor the longer final piece.

The scan operates on C++ arrays and takes at most $`O(nL)`$ time. During pruning, `alt_viterbi_split` in `[2.5]` caps the length at `min(n - 1, trie.max_len)`. For a multibyte piece of length $`n`$, this excludes exactly the edge $`0\to n`$. Every other segmentation remains eligible.

#### 1.2.2 Ring-buffer scores and adaptive backpointers

The forward pass updates only boundaries between $`s`$ and $`s+L`$. `Segmentation::prepare` chooses the smallest power of two strictly greater than $`L`$ as the ring size. It sets `mask` to that size minus one. Each step reads `ring[s & mask]` and resets the slot to `NEG_INF`. For example, $`L=36`$ gives 64 slots, or 512 bytes.

Predecessors must survive until traceback ends. The engine chooses one of two representations for the $`n+1`$ boundaries:

| Condition | Record per endpoint | Recovering the ID |
| :--- | :--- | :--- |
| $`n\le 65536`$ or $`L\gt 255`$ | 4-byte `best_node[e]` | Read the ID and length directly from `trie.val[node]`. |
| $`n\gt 65536`$ and $`L\le 255`$ | 1-byte `best_len[e]` | Start at `s = e - best_len[e]` and follow the matched bytes through the trie again. |

For a 64 MiB window, the second representation reduces backpointer storage from about 256 MiB to about 64 MiB. Here is the core of traceback for node records and forward output. It appends IDs in reverse order, then reverses just the newly appended range:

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

When requested, `traceback` reverses the corresponding range of offsets as well. Earlier spans stay in order, and each ID lines up with its half-open interval `[base + s, base + e)`.

#### 1.2.3 Perfect sampling and random numbers

`alpha < 0` selects `Viterbi`. `alpha >= 0` selects `SamplePath`. Both share the scan and traceback. Only the endpoint update changes. In sampling, a new edge represents **every path to its starting point** extended by that edge.

Let $`a`$ be the log of the total weight seen so far and $`x`$ the log weight of the new group. The first group wins automatically. Later groups compete by weighted reservoir sampling. With $`r=\exp(\min(a,x)-\max(a,x))`$, the updated log total is $`z=\max(a,x)+\ln(1+r)`$. The code uses `log1p(r)` for the update and switches to the new predecessor with probability $`\exp(x-z)`$. It stores one predecessor while carrying the total weight of all paths forward.

![Three paths for abc: Viterbi selects a + bc, which has sampling probability 5/7 at inverse temperature 1](assets/viterbi_sampling_en.svg)

In the example from [Algorithm §4](algorithm_en.md#4-perfect-sampling), `a + bc` has weight 0.030. The other two paths together weigh 0.012. With `alpha=1`, the probability of drawing `a + bc` is $`0.030/0.042=5/7`$. With `alpha=0`, all three paths are equally likely.

`SplitMix64` supplies the random numbers. A high-resolution clock provides the default seed. Calling `set_seed(k)` makes the same sequence of calls reproducible. For batches, `derive_seed` combines the batch seed with the row index. Sampling results are independent of thread scheduling.

#### 1.2.4 Where does the next window start?

| Task | Entry point | Window limit | Update rule |
| :--- | :--- | ---: | :--- |
| Encoding an ordinary text span | `TokenizerCore::segment_range` | 1 GiB (`kMaxSegmentBytes`) | Viterbi or sampling |
| Segmenting the training corpus | `TrainingDecoder::decode` | 16 MiB (`kWin`) | Viterbi |

A span that fits in one window takes a single forward pass. Longer spans use successive windows to bound `int32_t` indices and backpointer storage. For a nonfinal window, `traceback` follows the chosen path back from the end. It looks for a piece boundary at or before `max(1, n - trie.max_len)`. If the next step would reach 0, it stops at the current boundary to ensure progress.

The engine commits the prefix up to that boundary. The next window starts there and recomputes the rest. The optimality and perfect-sampling results for a whole span apply when it fits in one window. Across windows, later input can affect only the uncommitted suffix.

### 1.3 Text preprocessing and atomic tokens

**Who owns the input?** `Utf8Text` reads `bytes` directly and skips NFC for ASCII strings. For other strings, it calls a cached `unicodedata.normalize` and obtains CPython's UTF-8 representation. Python 3.9 and later use `PyObject_Vectorcall`. A `PyRef` holds a strong reference to the buffer owner. Workers can therefore read the bytes even when a generator produced the input.

**What defines a span?** Ordinary text runs from one matched atomic token to the next. Newlines are ordinary bytes. For a registered token, `atomic` controls matching during encoding. `special` controls filtering when `skip_special_tokens=True`. Common combinations are:

| `atomic` | `special` | Encoding | Default decoding | Typical use |
| :--- | :--- | :--- | :--- | :--- |
| `True` | `True` | Match as a unit | Skip | Chat or FIM controls |
| `True` | `False` | Match as a unit | Keep | Domain terms |
| `False` | `True` | Insert by ID | Skip | Structural tokens inserted by code or templates |

`set_added_tokens` checks all IDs before replacing the registry. Ordinary pieces retain their IDs, built-in IDs `0/1/2` accept only their own names, and distinct tokens cannot share an ID. Only atomic tokens enter `special_trie` and mark their first byte in `special_first_byte[256]`. An empty trie lets the encoder proceed directly to ordinary text. When all tokens start with the same byte (`special_first_count == 1`), as in `<s>` and `<|im_start|>`, `memchr` jumps to candidate positions.

`added_str2idx` maps names in `allowed_special` and `disallowed_special` to mask indices. At each position, `find_special` keeps the longest allowed match. A forbidden match immediately records the token ID and byte offset in `EncodeError`. `lstrip` and `rstrip` can remove adjacent ASCII whitespace. The token's offsets cover only the match itself.

**How are results returned?** Single-text encoding reuses `thread_local` storage for the `Ids` and `Offsets` in `EncodedText` and the `Segmentation` scratch space. `get_py_id` caches `PyLong` objects lazily by ID. `tokenize()` uses `get_py_piece` to reuse `bytes` for ordinary pieces and `str` for registered tokens.

- **Batch encoding**: `encode_rows` fills one `EncodedText` per row in parallel. If row 128 fails first, earlier rows still run. The reported error has the smallest failing index.
- **Flat output**: `pack_flat` takes prefix sums of row lengths, then copies IDs into disjoint ranges. `encode_batch_flat` uses `np.frombuffer` to return `int32` IDs and `int64` row offsets. The thread limit starts at one and increases by one per 16 KiB of input for encoding or per 1 MiB of output for copying. Copying uses at most as many threads as encoding.
- **Decoding**: `decode` and `decode_batch` try `PyObject_GetBuffer` on inputs such as NumPy arrays, `array.array` and `memoryview`. `native_id_buffer` accepts contiguous 1D views of native-endian 32- or 64-bit integers. Other iterables go through `PySequence_Fast`. Both paths validate IDs, filter special tokens and concatenate bytes before decoding UTF-8. Batch decoding reuses a byte buffer within the call and returns a separate string for each row.

### 1.4 Binary format, lazy construction and memory mapping

A `.bpk` file starts with a 64-byte `BinHeader`. Its first eight bytes are the magic string `BPC20002`. `BinLayout::init` computes section offsets from the header and aligns them to eight bytes. `serialize` uses the layout to allocate and write a version 3 model. `load_binary` checks the same layout against the file length.

| Storage order | Contents | Ownership after loading |
| :--- | :--- | :--- |
| `lengths` and `is_str` | Byte length and type per ID | Combined into `PieceSlot` records |
| `scores` and `counts` | `float64` log scores and `uint64_t` raw counts | Copied into model arrays; version 2 omits counts, which default to zero |
| `blob` and `added` | Piece bytes and registered-token attributes | `PieceSlot` refers to the original bytes; `register_added` restores the registry |
| Ordinary and atomic-token tries | Two sets of `base`, `check` and `val` | `BinTrie::map` refers directly to the buffer |

File loading defaults to a read-only `mmap`. `TokenizerCore` holds `model_buffer` for its lifetime to keep the piece and trie views valid. The loader builds the root and forward-score tables. `ensure_piece2id` builds the reverse map on the first ID lookup by byte string. For compatibility with older models, a zero `BinSpecMeta::flags` field enables both `atomic` and `special`.

To pass a model between processes, `__reduce__` in `tokenizer.py` supplies `to_bytes()` as the constructor argument. `__setstate__` restores the Python configuration. The receiving process uses both tries stored in the model.

## 2. Training engine

`Trainer.train()` groups vocabulary caps and compression floors into training tiers. It checks that the corpus is re-iterable, then calls `_core.train`. All tiers share one growth trajectory. Each tier starts pruning independently when its turn comes. C++ returns pieces and counts in request order. Python uses `_number_pieces` to skip reserved IDs and constructs one or more `Tokenizer` objects. With `verbose=True`, `Progress` reports stage timings to `stderr`.

![Starting from 256 bytes, Grow ranks merges by unigram gain and Prune checks leave-one-document-out costs and the budget for a set of deletions](assets/architecture_en.svg)

### 2.1 Grow: reading the corpus and counting byte pairs

**Document boundaries.** The main thread in `feed_texts_pipeline` reads Python inputs one at a time. It normalizes `str` to NFC and uses `bytes` verbatim. By default, `split_training_chunks` keeps each nonempty document intact. With `isolate_digits=1`, each ASCII digit gets its own span. Larger integers and `'inf'` keep each digit run together. During growth, numeric pieces are limited to `min(max_piece_length, isolate_digits)` bytes. Each resulting digit or nondigit span counts as a separate document. Pair counting stops at this boundary, and leave-one-document-out (LOO) scoring excludes the same unit.

**Round 0.** With only the 256 single bytes in the vocabulary, each text has one segmentation. After each input, the reader sends the batch to a bounded `BatchQueue` if it contains at least 1,000 spans or 4 MiB. Each worker uses `ByteCounts` to collect byte frequencies and a dense $`256\times256`$ matrix of pair counts (512 KiB) in one pass. Once the counts are combined, `MergeRanking::seed` adds up to 256 pieces by merge gain.

**Where do later rounds read from?** During Round 0, `CorpusCache::append_batch` also stores the processed bytes. The native `_core.train` entry point defaults to `cache_mb=4096`, or 4,096 MiB (4 GiB). The threshold applies to cumulative corpus bytes. Indices, spare capacity and training workspaces take additional memory. The public `Trainer.cache` option controls the document-prefix cache for higher-order scoring.

| Path | When it applies | Storage and subsequent reads |
| :--- | :--- | :--- |
| Memory | Caching is enabled and the byte count is within the threshold. | Use 16 MiB slabs. `SlabChunk` records the slab number, offset and length. A span longer than 16 MiB gets a slab large enough to hold it. |
| Temporary file | The next batch would exceed the threshold and a POSIX temporary file is available. | `SpillFile` calls `mkstemp` and immediately calls `unlink`. It writes and releases existing slabs one by one, then appends subsequent batches in order. |
| Streaming | `cache_mb=0`, or the threshold is exceeded and the file cannot be created or written. This includes spill attempts on Windows. | Later scans call `feed_texts_pipeline` again to iterate over the input and process it from the beginning. |

Slabs let the cache grow without moving earlier blocks. For allocations of at least 256 KiB, `BigAlloc` uses `mmap` or `VirtualAlloc` and returns the memory directly to the operating system on release. Where `MADV_HUGEPAGE` is available, it also requests transparent huge pages for mappings of at least 1 MiB.

For example, a successful spill at the default threshold puts an entire 10–30 GB corpus in the temporary file. `spill_offs` records span boundaries. `prepare` groups consecutive whole spans into reads of at most 1 MiB. A longer span forms a batch on its own. Workers use `pread` to read assigned ranges into their own buffers without mapping the entire file.

Both cache paths release the Python global interpreter lock (GIL) for subsequent reads and avoid repeating input parsing and NFC normalization. Failure to read an existing spill file raises `OSError` in Python.

### 2.2 Grow: segmentation and UTF-8 checks

**One scan, two ordering requirements.** `CorpusReader::scan` presents all three input paths as batches of `ByteSpan` objects. For counts alone, the in-memory path schedules longer spans first. Higher-order scoring also needs the original document order. Workers publish their results by batch index. `TokenStream::join` assigns output ranges by prefix sums, yielding `tokens` in forward order and `lens` with the number of tokens in each document.

**Backward within a window, forward across windows.** `TrainingDecoder::decode` moves left to right in windows of up to 16 MiB. Traceback gives `ids` in reverse order within each window. `Growth::count_pairs` reads from the end of the array, counting adjacent pairs as `(ids[j], ids[j - 1])`. It carries the last piece and the pairing state in `PairRun` across windows, resetting both at the next document.

Round 0 and later rounds share `PairRun`. A run of $`r`$ identical pieces contributes $`\lfloor r/2\rfloor`$ disjoint pairs of that piece. For example, `aaaab` contributes two occurrences of `aa` and one of `ab`. The two merges are scored independently, even though they can compete for the same `a`.

**Check both ends, then classify the result.** `build_vocab_trie` packs byte length and UTF-8 state into `pmeta[id] = (plen << 3) | ukind`. With `ensure_unicode=True`, `utf8_piece_kind` distinguishes six states. State `0` denotes a complete string, `1` a single continuation byte, `2..4` a prefix of one character needing 1–3 more continuation bytes, and `5` everything else.

After the length check, `utf8_merge_ok` allows only `(ku == 0 && kv == 0) || (ku >= 2 && ku <= 4 && kv == 1)`. For example, the prefix `E4 B8` of `中` can take `AD` next. Passing this check makes a pair eligible for a merge. The resulting string still needs classification because some leading bytes impose tighter limits on the second byte.

### 2.3 Grow: sharded counts and multiple outputs

#### 2.3.1 How do pair counts become new pieces?

`Growth::scan` counts pieces and pairs in one segmentation pass. `TokenCounts::reduce` combines worker-local arrays by piece ID. The space of possible pairs is much larger. After Round 0, the trainer stores only eligible pairs it encounters.

- **Slots**: `PackedPairMap` stores each entry in a `uint64_t`. The high 40 bits hold the key `(u << 20) | v`, formed from two 20-bit IDs. The low 24 bits hold the count. At `0xFFFFFF`, this field becomes a sentinel and `overflow` stores the full count. A main-table slot takes 8 bytes, compared with 16 bytes for a pair of `uint64_t` values.
- **Reduction**: Each worker reuses `Growth::Worker::pairs` across rounds, with `1 << 18` slots (2 MiB). It checks capacity every 128 eligible writes and at the end of each span. Near the threshold, it distributes entries by key hash across 256 global shards. Each shard has its own lock. The local maps and shard structures have 64-byte alignment. A final flush collects any remaining entries.

**Sign of the gain.** `MergeRanking::score` computes the cost before a merge minus the cost after it, in nats, for both dense and sharded tables. Following [Algorithm §3.1](algorithm_en.md#31-grow-the-gain-from-a-merge), let $`\phi(x)=x\ln x`$ and $`\phi(0)=0`$. The function `decrease(x, f)` implements $`A(x,f)=\phi(x)-\phi(x-f)`$. For $`f`$ merges, the gain is

$$
G(u,v)=A(T,f)+\phi(f)-\begin{cases}
A(C_u,f)+A(C_v,f), & u\ne v, \\
A(C_u,2f), & u=v.
\end{cases}
$$

One merge of `uu` consumes two copies of `u`, so we subtract $`A(C_u,2f)`$ once. Here $`C_u,C_v,T`$ are the working counts and their total. Even an unseen byte gets a count of one. A pair must occur at least twice and have positive gain. Compression uses the actual byte and token counts.

**Rank pairs, then deduplicate byte strings.** Let $`M`$ be the number of ordinary pieces at the start of the round. Keeping every single byte and every observed multibyte piece leaves $`M_{\mathrm{live}}`$ entries. After Round 0, the growth factor is `kGrowth = 1.5`. The number of available slots, `need`, is $`\min(\lfloor 1.5M\rfloor,2^{20}-1)-M_{\mathrm{live}}`$.

1. Rank by decreasing gain, then decreasing pair count. Break ties by ascending byte string, first for the left piece and then for the right. `select` keeps up to `max(3 * need + 512, 4096)` pairs per shard and releases each shard after scoring. The global top $`k`$ pairs lie in the union of the top $`k`$ pairs from each shard.
2. `append` first sorts the leading `max(3 * need, need + 512)` pairs in the combined candidate list. It joins pieces in rank order and skips strings already in `Growth::tried`. Thus `a + bc` and `ab + c` yield just one `abc`. If slots remain, it sorts and checks the tail of the retained list.
3. Pair keys refer to this round's IDs. Only after the last pair lookup can the trainer remove unused multibyte pieces. Their byte strings stay in `tried`, so later rounds skip them.

#### 2.3.2 Which vocabulary does each tier receive?

Each round of `TrainingPlan::train` proceeds in four steps: **measure, probe, export, append**. The counts belong to the vocabulary just used for segmentation. `take_due` checks the size $`M`$ at the start of the round. `export_from` takes a snapshot of the surviving pieces. Only if tiers are still pending does the trainer append the proposed pieces to the growing vocabulary.

Subtract the three built-in symbols and any entries reserved for training from `max_vocab_size` to get the ordinary piece budget $`K`$, with a minimum of 256. A tier with $`K=256`$ can take the byte vocabulary directly from Round 0. Larger budgets use a threshold of $`\lceil 1.5K\rceil`$, even when `min_compression` is also set. The training entry point requires this threshold to be at most $`2^{20}-1`$.

For example, suppose the request is `[803, 259, 403, 403]` with only the three built-in symbols reserved. The second tier returns the byte vocabulary. Given enough candidates, the last two tiers prune independently when $`M`$ first reaches or exceeds 600. The first tier waits for 1,200. `TrainingTier::index` restores the requested order and gives duplicate tiers separate output slots.

**A compression floor alone.** Suppose the round still has candidates and the compression ratio $`B/T`$ meets a tier's floor in B/Tok. Then `TrainingPlan::probe` measures the leave-one-out loss on a snapshot. `TrainingTier::observe` compares it with the previous measurement for that tier. The first strict increase ends probing and sets the threshold to $`\min(\lceil 1.5^2 M\rceil,2^{20}-1)`$. At the full growth rate, this leaves room for about two more rounds.

**The last count.** If all pending tiers have reached their thresholds at the start of a round, `Final Sync` collects only piece frequencies. If a regular growth round runs out of candidates, all pending tiers use that round's snapshot directly. Before the last export, the trainer releases the `Growth` workspace and retains the corpus for pruning.

#### 2.3.3 Which scans can tiers share?

With `ensure_unicode=True`, both probing and export first call `strip_incomplete_utf8` on a snapshot. It redistributes counts from incomplete multibyte pieces to their constituent bytes, respecting multiplicity. The first 256 entries of the growth vocabulary are in byte order, so each byte directly indexes its count. The growing vocabulary keeps partial prefixes available for extension in the next round.

| Operation | Statistics needed | Scope of sharing |
| :--- | :--- | :--- |
| `Growth::step` | Piece counts for the current segmentation, plus pair counts if growth continues | All pending tiers share one growth scan. |
| `TrainingPlan::probe` | Full unigram LOO loss or total LOO cost of the base model at the requested higher order | Qualifying tiers share one extra measurement per round. Each keeps its own previous loss. |
| Unigram `export_from` | `unigram_loo` re-segments the corpus for both piece counts and LOO numerator terms | Tiers on the same snapshot share one set of statistics and prune independently. |
| Higher-order `export_from` | `encode_stream` produces an ordered token stream and piece counts | Each tier re-segments the corpus each round. A higher-order probe needs only the stream; the final refresh needs only counts. |

### 2.4 Prune: scoring and selecting deletions

#### 2.4.1 One deletion record, two scorers

Both scorers write a `DeletionCost` indexed by the current piece ID. `loss` is the cost after a split minus the cost before it. A negative value favors deletion. `extra_tokens` is the increase in token count for that rule alone. Single bytes retain infinite `loss`.

| Entry point | What does it compute for one split? | Unit |
| :--- | :--- | :--- |
| `unigram_prune` | A loss delta from aggregate counts, with a LOO correction for the deleted piece when within-document statistics are available | nat |
| `anygram_prune` | The corpus-wide effect of the rewrite under the any-gram base model or the model with its document-prefix cache | bit |

Both paths use unigram Viterbi to find alternative splits. Consider `aba → a + b + a`. Four occurrences of `aba` add eight copies of `a` and four of `b`, increasing the corpus length by eight tokens. `UnigramLoss::evaluate` in `[6.4]` groups repeated pieces in order of first occurrence before computing logarithms. Since the logarithm is nonlinear, adding eight copies of `a` differs from scoring two increments of four independently from the same initial count.

#### 2.4.2 Unigrams: from document histograms to a per-piece correction

For a vocabulary snapshot $`V`$, `unigram_loo` combines all windows of each document and sorts its IDs. It collects the corpus count $`C_w`$ and a histogram $`H(w,c)`$. The histogram counts documents in which piece $`w`$ occurs exactly $`c`$ times. For example, if two documents contain 2 and 3 copies, holding out each in turn leaves 3 and 2 copies, respectively.

Let $`\varepsilon=10^{-4}`$. `UnigramLoo::finish` groups the numerator terms from [Algorithm §3.3](algorithm_en.md#33-unigram-prune-from-a-count-delta-to-a-leave-one-out-correction) by within-document count:

$$
\Phi(w)=\sum_{c\ge 1} H(w,c)\thinspace c\ln(C_w-c+\varepsilon).
$$

For $`c=1`$, `record` increments `singles` directly. For $`2\le c\lt 2^{20}`$, it packs the piece ID and count into one key. Sharding by the low eight bits of the ID gives one shard exclusive access to each piece's result. Larger counts are stored separately. For $`c\ge 2`$, `q1e6` rounds each document's contribution to the nearest millionth of a nat before integer reduction.

- **Growth probes** need the full LOO loss. `UnigramLoo::loss` merges document-length histograms and adds denominator terms in ascending order of length $`T_d`$. The result is $`\sum_d T_d\ln(T-T_d+\varepsilon |V|)-\sum_w\Phi(w)`$. This fixed summation order makes floating-point results independent of worker scheduling.
- **Unigram pruning** computes $`\delta\Phi(w)=\min(0,\Phi(w)-\phi(C_w))`$ once for each candidate on the snapshot. Let $`f`$ be its count in the current round. `evaluate` adds this frozen correction to the source term $`f\ln f`$. The correction is nonpositive and can lower the cost of deleting a piece concentrated in one document. Replacement pieces and total length still use current aggregate counts, so the score approximates the change in full LOO loss.

#### 2.4.3 Unigrams: deletion, count redistribution and trie reuse

The `UnigramPruner` constructor supplies any missing bytes. `prepare` protects all single bytes, filters out multibyte pieces that are too long or occur fewer than twice, then removes dead pieces. `prune_to` in `[6.8]` calls `refine` with a temporary vocabulary cap of $`\max(K,\lfloor |V|/2\rfloor)`$ and the entire remaining token budget for each round. After reaching the cap, the LOO path allows up to two more rounds of beneficial deletions.

When several pieces disappear together, their proposed replacements may also disappear. Sections `[6.5]` through `[6.7]` therefore apply updates in this order:

1. **Compact and reindex.** `compact` moves pieces, counts and frozen corrections together. Each `UnigramPruner` builds its trie only on the first call to `reindex`. Since the vocabulary only shrinks, later calls retain `base/check`. They disable old terminals, rebuild the `id_node` map from surviving IDs to nodes, and update `max_len` and the root table. A scan may still traverse old branches, but disabled nodes no longer report matches.
2. **Redistribute counts.** `redistribute` segments each deleted piece under the surviving vocabulary. Each replacement receives the old count times its multiplicity. `refresh_scores` updates `fwd_score` and the root scores in $`O(|V|)`$ time.
3. **Remove dead pieces.** `drop_dead` segments each surviving piece's own bytes under the current scores. It weights the new counts by the original frequencies and removes zero-count pieces. If the vocabulary shrinks, it reindexes and repeats. Ties in Viterbi favor the whole piece. This loop works on individual byte strings with their outer boundaries fixed.

For external frequency tables, `Tokenizer(pieces, drop_dead=True)` uses the cleanup path in `prune_counts`. If the native interface receives several target sizes, it takes successive snapshots along one shrinking trajectory. Without within-document counts, the scorer uses maximum likelihood. `select_exact` fills the quota using unrounded costs. On ties, it prefers to retain more frequent pieces, then longer pieces, then lexicographically smaller byte strings.

#### 2.4.4 Higher orders: from alternative splits to C callbacks

For an integer `order` above 1 or `'inf'`, [`Trainer._build_anygram_config`](../bytepiece/trainer.py) requires `any-gram>=0.2.0` and looks up two native callbacks. An import failure raises `ImportError`; a missing or outdated version or either missing callback symbol raises `RuntimeError`. C++ receives `(probe, splits, order, cache)`, with `0` for unbounded order.

**Probing and pruning.** Each callback fits the current token stream, scores with document-level leave-one-out and releases the model on return. `Pruner::probe` uses `ag_bp_probe_v1` (7 arguments) to measure total base-model bits at the requested order. `Pruner::anygram_prune` scores splits through `ag_bp_splits_v1` (12 arguments). `Trainer.cache` sets argument 7: `1` enables the document-prefix cache by default; `0` uses only the base model. LOO excludes the current document from global counts. The cache can still use the prefix observed so far. It updates after each prediction and resets at document boundaries.

**What crosses the interface each round?** Higher-order scoring runs for at most two rounds.

1. `encode_stream` re-segments the training corpus with the current vocabulary and counts pieces in the same pass. `apply_counts` keeps a minimum count of one for each byte. `refresh_scores` updates the unigram scores in this round's trie.
2. `SplitBatch` finds alternatives for observed multibyte pieces in parallel, then packs them in ID order. Candidate `i` has source ID `words[i]` and replacement `pieces[offsets[i]:offsets[i+1]]`. Every rule in a batch starts from the same original token stream.
3. `AnyGramConfig::deletions` uses the callback output `delta[i]` directly as `loss` for `w = words[i]` and reuses `counts[w]` from this round of `encode_stream`. For a split into $`k`$ pieces, `extra_tokens = (k - 1) * counts[w]`.
4. Unused multibyte pieces count toward the deletion quota. `solve_prune` selects the remaining deletions. If the last round removes pieces, a further scan refreshes counts. Finally, the trainer removes unused pieces and calls `unigram_prune` without a LOO correction to clean up rare and dead pieces.

Both callbacks return a null pointer on success or a thread-local error string on failure. BytePiece reacquires the GIL on the calling thread and raises `RuntimeError` with the stage (`growth` or `pruning`) and original message. A negative probe total or any nonfinite score also stops training with a stage-specific error. Corpus read errors propagate unchanged.

**What does the sign mean?** `delta[i]` is the number of bits after the split minus the number before it, matching Python's `delta_bits()`. A projected saving of 3 bits gives `loss` of −3.

**Where does approximation enter?** `ag_bp_splits_v1` uses `exact=False` and keeps the gates fitted for this round at every order from two to infinity. Eligible split rules can share a scan of the original corpus to estimate their individual cost deltas, with or without the cache. The fast path recomputes the replacement block and affected following positions locally and estimates effects beyond that window. Edits in other documents can also change the global counts used for the current document.

**How can you check a finite-order estimate?** At finite orders, any-gram fully rescores ineligible or flagged rules with the original gates. You can also call any-gram's `delta_bits()` with one effective rule at a time on the same model, keeping the same order and cache setting. Here `exact=False` gives the exact fixed-gate delta, which can differ from the batch estimate. `exact=True` also recalibrates the gates. See [Algorithm §3.4](algorithm_en.md#34-higher-order-prune-the-cost-of-a-split-in-context) and [Replacement perturbations in any-gram](https://github.com/bojone/any-gram/blob/main/docs/perturbation_en.md).

#### 2.4.5 How do both paths check the budget for a set of deletions?

`PruneTarget` stores the ordinary piece cap $`K`$ and the training token limit $`B/C`$. Here $`B`$ is the number of processed corpus bytes and $`C`$ the minimum compression in B/Tok. An omitted constraint has no upper bound. Let $`D`$ and $`B_{\mathrm{tok}}`$ be the deletion quota and remaining budget from [Algorithm §3.5](algorithm_en.md#35-vocabulary-cap-and-minimum-compression). With $`m`$ rounds left, `share` assigns this round a quota of $`\lceil D/m\rceil`$ and a budget of $`B_{\mathrm{tok}}/m`$.

Unigram pruning sums piece counts. If $`b`$ bytes never occur as standalone tokens in the snapshot, setting their counts to one raises the total to $`T_0+b`$. These byte pieces always survive, so the same $`b`$ is added to a finite budget, leaving $`B/C-T_0`$ tokens of slack. Higher-order pruning uses the actual token count from each encoding pass. At $`C=1`$ both paths omit the compression constraint during pruning. When compression is the only target, Grow still uses it to trigger the LOO probe.

Suppose higher-order pruning has two rounds left, at least five pieces to remove and room for nine extra tokens. The first round must delete at least three pieces with a budget of 4.5 tokens. The next round recomputes both limits from the actual vocabulary and new segmentation. Unigram pruning uses $`m=1`$ for each temporary cap. Cleanup rounds after reaching the cap share only the remaining token budget.

- **Pricing**: `PruneRanking::select` ranks pieces by `loss + price * extra_tokens`. `q1e6` rounds costs to the nearest millionth. Take all negative-cost items, then fill any remaining quota in increasing order of cost. Ties favor deleting shorter pieces first, then lexicographically smaller byte strings.
- **Checking**: `eval_nested_inc` sets `fwd_score` to `NEG_INF` for all selected pieces at once. It segments their byte strings separately, then restores the original scores. Suppose `abc` could split into `ab + c`. If `ab` is also deleted and `bc` is unavailable, the extra token count must reflect `a + b + c`.
- **Searching**: `solve_prune` starts at price zero. If the set exceeds a finite budget, it first checks the set that fills the quota by extra token count alone. If further search is needed, it doubles the price to find an upper bound, then runs 16 bisection steps. It retains a set it actually tested. When the constraints conflict, the vocabulary cap takes priority.

The joint check recomputes only the token increase. Losses still add across individual rules. The check holds occurrence counts and the outer boundaries of each deleted piece fixed. Re-segmenting a whole document can move those boundaries. Measure the final B/Tok by encoding the training corpus again with the exported vocabulary. To compare held-out BPB, also fix the evaluation model, order and cache setting.

## 3. Python pipeline

With default options and no post-processor, `encode` and `encode_batch` in [`tokenizer.py`](../bytepiece/tokenizer.py) §5 call C++ directly. Pairs, templates, truncation and structured output go through `_Pipeline` in [`pipeline.py`](../bytepiece/pipeline.py) §5. Each request parses its options once. Single texts, pairs and batches share `_row`.

### 3.1 From a single input to a batch

1. **Allocate the length budget.** `_Options.pop_from` extracts Python options and passes the remaining arguments to the native interface. For right truncation without overflow windows, `native_limit` reserves space for BOS, EOS and template tokens. C++ finishes segmentation before limiting the length of the returned text sequence.
2. **Align one row.** `_Encoded.from_native` assembles IDs, types and offsets. `_row` applies `TemplateProcessor` or concatenates a pair directly. `truncate` slices the three fields together. Overflow windows advance in opposite directions for left and right truncation, with the same step of `max_length - stride`.
3. **Align multiple rows.** `single` can return a row directly. `batch` processes every row before choosing a width according to the padding policy. `pad_and_mask` produces padding and attention masks together. `_pack` returns the requested fields as lists, tuples, dictionaries or tensors.

For example, apply `<bos> $A <eos>` to `['a', 'abc']` with the default byte vocabulary and pad on the right to the longest row. The first row becomes `<bos> a <eos> <pad> <pad>` with the mask `[1, 1, 1, 0, 0]`. Template tokens and padding both have `(0, 0)` offsets, but template tokens participate in attention. The mask therefore uses the row length before padding.

### 3.2 Where to look next

Section numbers below refer to the `# [number]` markers in each Python file.

| Question | Source | Implementation |
| :--- | :--- | :--- |
| How are piece IDs assigned? | `pipeline.py` §1, `trainer.py` §4 | `_assign_ids` registers tokens. `_number_pieces` sorts ordinary pieces by byte length, then lexicographically. Both use `_available_ids` to skip occupied IDs. |
| How do offsets map back to the input? | `pipeline.py` §3 | For character-offset-only requests, C++ converts positions directly when NFC returns the original object. If NFC changes the text, `_align_nfc_chars` matches occurrences of each NFD component in order, merging overlapping or out-of-order source spans to recover original coordinates. `bytes` inputs retain byte coordinates. |
| Which tokens belong to an assistant reply? | `pipeline.py` §6 | Jinja2 loads on demand. The pipeline caches up to 32 compiled templates. `_render_chat` records nonempty `{% generation %}` spans. `_assistant_mask` marks overlapping tokens using character positions in the original text. |
| How are incomplete characters handled? | `pipeline.py` §7 | `IncrementalDecoder` uses `utf8_valid_prefix_len` to find the prefix ready to emit and retains trailing bytes for the next token. |
| How are models exported? | `converters.py` §1–4 | The exporters iterate in ID order. SentencePiece uses byte fallback. Hugging Face uses the GPT-2 byte mapping and `ByteLevel` with regex splitting disabled. |
