[[中文](README.md)|English]

# BytePiece Test Suite

This directory contains only the lightweight test scripts shipped with the source distribution (sdist)—no large corpora or model files. Every suite runs in an isolated subprocess and does not depend on the system `/tmp` directory.

## 1. Running the Tests

Install the current package and optional test dependencies, then run from the **repository root**:

```bash
pip install . any-gram sentencepiece protobuf tokenizers transformers jinja2
python tests/run_all.py                  # run all 12 test suites
python tests/run_all.py test_full_api.py # run a specific suite
```

## 2. Test Inventory

| Script | Coverage |
| :--- | :--- |
| `test_docs.py` | Repository-wide Markdown lint (inline `$`...`$` spans, blank lines around `$$` blocks, no indented/quoted multiline `$$`, balanced LaTeX braces/environments/scripts, CN/EN display-math parity, plus positive/negative self-tests) |
| `run_guide_examples.py` | Automatically extracts and executes all 34 Python example blocks across `docs/guide.md` (17) and `docs/guide_en.md` (17) |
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

> Tests automatically detect a sibling `../tmp/` workspace (override with the `BYTEPIECE_WORK` environment variable) and reuse cached models/corpora when available. In a fresh external checkout without caches, tests fall back to tiny built-in corpus training or skip external-corpus checks gracefully.

## 3. Sanitizer Stress Tests (Linux + GCC)

Run from any directory (requires `pip install .` plus the test dependencies above):

```bash
bash tests/sanitizers/run_sanitizers.sh
```

The script builds the C++ extension with `-fsanitize=address,undefined` in a temporary directory and runs the fuzz and parameter suites, followed by a pure C++ LeakSanitizer check (`leak_pure_cpp.cpp`, zero-leak baseline) and a 16-thread ThreadSanitizer check (`tsan_mt.cpp`, using `../tmp/models/stats_240k.bpk` when present or an in-memory vocabulary otherwise).

## 4. Benchmarks & External Large-File Workspace

- Reproducible open-corpus training/tokenization benchmarks: see [`docs/benchmarks_en.md`](../docs/benchmarks_en.md) (`python docs/run_benchmark.py`).
- High-order BPB-$`n`$ spectrum, vocabulary fixed-point audit, and segmentation boundary-stability diagnostics (requires `any-gram>=0.1.3` and external JSONL corpora; not part of `run_all.py`): `python tests/eval_high_order.py --model model.bpk --train train.jsonl --eval-dir eval/ --audit --stability-docs 200`.
- To cache large test corpora or pretrained models outside the repository, point the `BYTEPIECE_WORK` environment variable to a local workspace (defaults to a sibling `../tmp/` directory; external-corpus checks are skipped automatically when absent).
