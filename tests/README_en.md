[[中文](README.md)|English]

# BytePiece Test Suite

This directory contains only the lightweight test scripts shipped with the source distribution (sdist)—no large corpora or model files. Every suite runs in an isolated subprocess and does not depend on the system `/tmp` directory.

## 1. Running the Tests

Install the current package and optional test dependencies, then run from the **repository root**:

```bash
pip install . sentencepiece protobuf tokenizers transformers jinja2
python tests/run_all.py                  # run all 11 test suites
python tests/run_all.py test_full_api.py # run a specific suite
```

## 2. Test Inventory

| Script | Coverage |
| :--- | :--- |
| `test_docs.py` | Repository-wide Markdown lint (inline `$`...`$` spans, blank lines around `$$` blocks, no indented/quoted multiline `$$`, balanced LaTeX braces/environments/scripts, CN/EN display-math parity, plus positive/negative self-tests) |
| `run_guide_examples.py` | Automatically extracts and executes all 32 Python example blocks across `docs/guide.md` (16) and `docs/guide_en.md` (16) |
| `test_all_params.py` | **65-group full parameter matrix** (every parameter, the `boundary_calibration` / `prune` switches, boundary values, and invalid-input checks on all public classes/methods) |
| `test_full_api.py` | **33 API test groups** (Trainer returning Tokenizer directly, Tokenizer loading/saving/serialization, batching/offsets/truncation/padding/tensors, ecosystem export) |
| `test_innovations.py` | Special-token ID collision guards & atomic rollback, actionable batch error locations, orthogonal `atomic × special` flags, training-time ID reservation, `{% generation %}` assistant masks, template-cache isolation/sandbox/pickle/concurrency, BNLM rare-char fallback & UTF-8 validity |
| `test_roadmap.py` | Millisecond binary `mmap` loading, `pickle`, per-document lossless HF export parity, templates/FIM/chat, char & byte offsets, streaming decode |
| `test_audit_round2.py` | Temporary generator-input lifetime (ASCII / Unicode / bytes, Flat, sampling, threads), batch error-state reset across calls, added-token removal cleanup, empty/mixed/duplicate piece inputs, `order=1` training, **unified halving pruning (coarse count-halving + exact deletion-NLL refinement) and classic & calibrated BNLM (BOW + hierarchical EOW, incl. >8 KB windows) cross-checked bit-for-bit against a pure-Python mathematical reference** |
| `test_special_fix.py` | Special-token allow/block lists and `split_special_tokens` matching controls |
| `test_sampling.py` | **Perfect-sampling statistical check** (exhaustive segmentation enumeration vs. TVD / KL divergence), cross-thread seed determinism, extreme `alpha` (`1e308`/`NaN`/`inf`) guards, and SP export regression on partial / non-UTF-8 / colliding vocabularies |
| `stress_fuzz.py` | **13,000 fuzz iterations** (random bytes/sampling/HF parity, special-token injection, truncation/padding, corrupted binary headers, `order 1..7` training determinism) |
| `test_regression.py` | **Regression anchors** (SHA256 over 1,500 open ZH/EN/Code `.bpk` samples and `spawn` multiprocessing pickling); when the WuDao corpus and legacy 80k model exist locally, additionally verifies legacy JSON inference SHA256, pure-C++ piece-count SHA256 and final `.bpk` SHA256 for WuDao 10k training (4 anchors: classic/calibrated × `ensure_unicode` on/off), and byte-identical `Trainer`-to-`Tokenizer` wrapping—all hashes are bit-exact across Python and NumPy versions |

> Tests automatically detect a sibling `../tmp/` workspace (override with the `BYTEPIECE_WORK` environment variable) and reuse cached models/corpora when available. In a fresh external checkout without caches, tests fall back to tiny built-in corpus training or skip external-corpus checks gracefully.

## 3. Sanitizer Stress Tests (Linux + GCC)

Run from any directory (requires `pip install .` plus the test dependencies above):

```bash
bash tests/sanitizers/run_sanitizers.sh
```

The script builds the C++ extension with `-fsanitize=address,undefined` in a temporary directory and runs the fuzz and parameter suites, followed by a pure C++ LeakSanitizer check (`leak_pure_cpp.cpp`, zero-leak baseline) and a 16-thread ThreadSanitizer check (`tsan_mt.cpp`, using `../tmp/models/stats_240k.bpk` when present or an in-memory vocabulary otherwise).

## 4. Benchmarks & External Large-File Workspace

- Reproducible open-corpus training/tokenization benchmarks: see [`docs/benchmarks_en.md`](../docs/benchmarks_en.md) (`python docs/run_benchmark.py`).
- During local development, large corpus caches, pretrained comparison models, historical benchmark outputs, isolated dependency environments, and microbenchmark scripts live **outside the repository** in a sibling `../tmp/` workspace (see `../tmp/README.md`), keeping the `bytepiece/` release directory clean.
