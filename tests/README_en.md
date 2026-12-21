[Home](../README_en.md) · [Guide](../docs/guide_en.md) · [Algorithm](../docs/algorithm_en.md) · [Code](../docs/implementation_en.md) · [Benchmarks](../docs/benchmarks_en.md) · [Models](../models/README_en.md) · [Changelog](../docs/CHANGELOG_en.md) · **Tests** &nbsp;|&nbsp; [中文](README.md)

# BytePiece Test Suite

Run the test runner from the repository root. Each suite runs in a separate process using a temporary working directory and the installed BytePiece package.

## 1. Running the Tests

Install the current package and optional test dependencies, then run from the **repository root**:

```bash
pip install . "any-gram>=0.1.3" sentencepiece protobuf tokenizers transformers jinja2
python tests/run_all.py                  # run all 12 test suites
python tests/run_all.py test_full_api.py # run a specific suite
```

To check only the docs, run `python tests/run_all.py test_docs.py run_guide_examples.py`.

## 2. Test Inventory

### Docs and examples

| Script | Coverage |
| :--- | :--- |
| [`test_docs.py`](test_docs.py) | Check math, links, tables and bilingual parity. Verify the `_core.cpp` contents, headings, entry points and both reading guides. |
| [`run_guide_examples.py`](run_guide_examples.py) | Run every Python example from both user guides independently. |

### Training and tokenization

| Script | Coverage |
| :--- | :--- |
| [`test_high_order.py`](test_high_order.py) | Check pruning orders, compression, multiple outputs, and determinism. |
| [`test_audit_round2.py`](test_audit_round2.py) | Compare Grow-and-Prune against Python and check batch boundaries. |
| [`test_sampling.py`](test_sampling.py) | Check sampling distributions, seeds, and extreme parameters. |

### API and integration

| Script | Coverage |
| :--- | :--- |
| [`test_all_params.py`](test_all_params.py) | Exercise parameter combinations, validation, and storage paths. |
| [`test_full_api.py`](test_full_api.py) | Cover training, loading, encoding, offsets, and export. |
| [`test_innovations.py`](test_innovations.py) | Check added tokens, template masks, UTF-8 merges, and byte round trips. |
| [`test_roadmap.py`](test_roadmap.py) | Test mmap, pickle, templates, streaming, and HF export. |
| [`test_special_fix.py`](test_special_fix.py) | Test matching rules, allowlists, and blocklists. |

### Stress and regression

| Script | Coverage |
| :--- | :--- |
| [`stress_fuzz.py`](stress_fuzz.py) | Fuzz bytes, sampling, truncation, padding, and damaged files. |
| [`test_regression.py`](test_regression.py) | Compare model and token hashes and check multiprocessing serialization. |

<details>
<summary>Detailed test coverage</summary>

| Script | Coverage |
| :--- | :--- |
| `test_high_order.py` | **8 high-order & compression-constraint suites (`Trainer(order=..., min_compression=...)`)** (`order` validation, bit-exact `order=1` parity, finite/`'inf'` training, cross-thread determinism, multi-tier export, document-order invariance, streaming parity & multi-segment $`k \ge 3`$ UTF-8 splits, fixed `min_compression` auto-vocab & dual constraints) |
| `test_all_params.py` | **69-group full parameter matrix** (every parameter, `drop_dead` switches, RAM/`pread`/streaming parity, boundary values, and invalid-input checks on all public classes/methods) |
| `test_full_api.py` | **35 API test groups** (Trainer returning Tokenizer directly, Tokenizer loading/saving/serialization, NumPy zero-copy decode & C++ char-offset fast paths, batching/offsets/truncation/padding/tensors, ecosystem export) |
| `test_innovations.py` | Special-token ID collision guards & atomic rollback, actionable batch error locations, orthogonal `atomic × special` flags, training-time ID reservation, `{% generation %}` assistant masks, template-cache isolation/sandbox/pickle/concurrency, 6-state UTF-8 valid-prefix merge gating & lossless raw-byte roundtrip |
| `test_roadmap.py` | Millisecond binary `mmap` loading, `pickle`, per-document lossless HF export parity, templates/FIM/chat, char & byte offsets, streaming decode |
| `test_audit_round2.py` | Temporary generator-input lifetime (ASCII / Unicode / bytes, Flat, sampling, threads), batch error-state reset across calls, added-token removal cleanup, empty/mixed piece dicts and list-input rejection, **Grow-and-Prune minimum-entropy training (incl. 6-state UTF-8 gating, full-document exact decoding, bit-exact multi-tier == single-tier parity & 1st-order deletion-loss pruning) cross-checked bit-for-bit against a pure-Python mathematical reference**, plus RAM / `pread` spill / streaming parity |
| `test_special_fix.py` | Special-token allow/block lists and `split_special_tokens` matching controls |
| `test_sampling.py` | **Perfect-sampling statistical check** (exhaustive segmentation enumeration vs. TVD / KL divergence), cross-thread seed determinism, extreme `alpha` (`1e308`/`NaN`/`inf`) guards, and SP export regression on partial / non-UTF-8 / colliding vocabularies |
| `stress_fuzz.py` | **13,000 fuzz iterations** (random bytes/sampling/HF parity, special-token injection, truncation/padding, corrupted binary headers, `isolate_digits × ensure_unicode` training determinism) |
| `test_regression.py` | **Regression anchors** (SHA256 over 1,500 open ZH/EN/Code `.bpk` samples and `spawn` multiprocessing pickling; legacy 80k JSON model inference SHA256 on open docs; pure-C++ piece-count and `.bpk` SHA256 for 4 training configurations on an open 5,000-doc slice—`isolate_digits` × `ensure_unicode`—plus byte-identical `Trainer` wrapping); all hashes are bit-exact across Python and NumPy versions |

</details>

### Native mathematical checks

[`test_core.cpp`](test_core.cpp) uses equal-scoring paths to check tie-breaking, path order, offsets and alternative splits. It then explicitly excludes each document to check per-piece terms and the total unigram LOO loss. It covers single occurrences, repeated counts and the 20-bit packing boundary. For pruning, it recomputes loss after splitting `aba` into `a + b + a` to check repeated subpieces. It also enumerates every deletion subset of a small vocabulary to verify optimal costs at fixed token prices, then tests nested splits and conflicting budgets. Tier checks cover unordered and duplicate targets, the compression stopping rule and byte counts recovered from UTF-8 prefixes. Run it separately from the repository root with Python development headers and a C++17 compiler:

```bash
mkdir -p build
g++ -O2 -std=c++17 -pthread $(python3-config --includes) tests/test_core.cpp \
    -o build/test_core $(python3-config --embed --ldflags) \
    -Wl,-rpath,"$(python3 -c 'import sysconfig; print(sysconfig.get_config_var("LIBDIR"))')"
./build/test_core
```

## 3. Sanitizer Stress Tests (Linux + GCC)

After installing the test dependencies, run from the repository root:

```bash
bash tests/sanitizers/run_sanitizers.sh
```

The script builds the C++ extension with `-fsanitize=address,undefined` in a temporary directory and runs the fuzz and parameter suites, followed by a pure C++ LeakSanitizer check (`leak_pure_cpp.cpp`, zero-leak baseline) and a 16-thread ThreadSanitizer check (`tsan_mt.cpp`, using `../tmp/models/stats_240k.bpk` when present or an in-memory vocabulary otherwise).

## 4. Benchmarks & External Large-File Workspace

- [`run_benchmark.py`](../benchmarks/run_benchmark.py) compares training and tokenization on public corpora. See [Benchmarks](../docs/benchmarks_en.md) for reproduction commands.
- [`eval_high_order.py`](../benchmarks/eval_high_order.py) evaluates BPB-n on held-out JSONL data. This command also checks vocabulary and segmentation stability.

```bash
python benchmarks/eval_high_order.py --model model.bpk \
    --train train.jsonl --eval-dir eval/ --audit --stability-docs 200
```

Set `BYTEPIECE_WORK` to use a different data directory. Without cached data, tests use built-in samples or skip checks that require external corpora.
