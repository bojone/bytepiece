[Home](../README_en.md) · [Guide](../docs/guide_en.md) · [Algorithm](../docs/algorithm_en.md) · [Implementation](../docs/implementation_en.md) · [Benchmarks](../docs/benchmarks_en.md) · [Models](../models/README_en.md) · [Changelog](../docs/CHANGELOG_en.md) · **Tests** &nbsp;|&nbsp; [中文](README.md)

# BytePiece Test Suite

A segmentation reconstructs the input. Does it also have the highest score? A fixed seed reproduces a sample. Does each path occur with the right frequency? BytePiece checks the first question with a full dynamic programming table and the second by enumerating all paths. The training tests recompute merge gains and split costs from piece counts, then compare the exported vocabularies.

[Run the tests](#1-running-the-tests) · [Find a test](#2-test-inventory) · [Check a pruning cost by hand](#native-mathematical-checks) · [Native stress tests](#3-sanitizer-stress-tests-linux--gcc) · [Evaluate on a held-out set](#4-benchmarks--external-large-file-workspace)

## 1. Running the tests

Run these commands from the repository root containing `setup.py`. Building from source requires Python 3.8+ and a C++17 compiler. The first command installs the local package and all test dependencies. The next two show how to run all 12 scripts or a single script, respectively:

```bash
pip install ".[high-order]" sentencepiece protobuf "tokenizers<1" transformers jinja2
python tests/run_all.py
python tests/run_all.py test_full_api.py
```

[`run_all.py`](run_all.py) launches a separate subprocess for each script, in sequence, using the current Python interpreter. The subprocesses share a temporary working directory and import the installed BytePiece package. You can pass several script names, as in `python tests/run_all.py test_docs.py run_guide_examples.py`. For static documentation checks alone, run `python -B tests/test_docs.py` directly. It uses only the Python standard library.

When all scripts exit with status 0, the runner reports `ALL 12 TEST SUITES PASSED!`. If a script fails, the runner finishes the others, lists `FAILED SUITES` and exits with status 1. To see which checks ran, also look for `SKIP` and `[skip]` in the individual logs.

### What affects coverage?

- **Higher-order training.** `.[high-order]` installs `any-gram>=0.2.0`, which prefers a prebuilt extension. If Python cannot find `any_gram`, `test_high_order.py` still checks arguments, unigram training, audit candidates and stability sampling, then skips higher-order training. The guide examples run higher-order training directly and require this dependency. The [build workflow](https://github.com/bojone/bytepiece/actions/workflows/build_wheels.yml) installs Jinja2 and any-gram 0.2.0 in an isolated environment, runs higher-order training and injects failures into the growth probe and pruning callbacks to verify `RuntimeError` propagation.
- **Platforms and versions.** Pull requests install and test the source distribution on Linux. Pushes to `main` test wheels on Linux, Windows and macOS with CPython 3.12. Manual runs and `vX.Y.Z` tag pushes build and test 42 wheels from a single source distribution for CPython 3.9–3.14: manylinux and musllinux on both x86-64 and ARM64, Windows x64, and macOS on Intel and Apple Silicon. Both Linux architectures also test installation from source on Python 3.8. A tag push matching the package version publishes the wheels and source distribution to PyPI once all checks pass.
- **Templates and export.** String chat templates use `jinja2`. Hugging Face export uses `tokenizers`, and the adapter also needs `transformers`. SentencePiece export uses `sentencepiece` and `protobuf`. Missing packages cause failures in the guide examples and tests that call these interfaces.
- **External files.** [`_common.py`](_common.py) looks for cached files in `../tmp` alongside the repository by default. To use a different workspace, set `BYTEPIECE_WORK` to its **absolute path** before running the tests so subprocesses can find it after changing directories. All paths below are relative to that workspace.

| Cached files | When present | When missing |
| :--- | :--- | :--- |
| `models/bytepiece.eu.plus.80k.json`, falling back to the same name with `.model` | `test_full_api.py` and `test_roadmap.py` load the legacy 80k vocabulary. The regression test also checks its encoding digest when the next row's conditions hold. | The first two scripts generate a small JSON vocabulary. The legacy digest check is skipped. |
| `models/open_50k_anchor.bpk` **and** `data/open_bench_data/t32_e8/` | `test_regression.py` checks encoding, serialization across processes and training digests on public data. | If either is missing, the script prints `[skip]`, trains on built-in samples and checks NFC text round trips. |
| `data/open_bench_data/t32_e8/` | `test_roadmap.py` compares token IDs with the Hugging Face export on the first 200 documents in `eval_zh.jsonl`. | It uses the built-in `SAMPLE_DOCS`. |
| `models/stats_240k.bpk` | The thread test in [Section 3](#3-sanitizer-stress-tests-linux--gcc) loads the large vocabulary. | It uses a built-in vocabulary. |

The corpus checks branch on **whether the directory exists**. Once it exists, the scripts open the files they need. Full regression requires `eval_zh.jsonl`, `eval_en.jsonl`, `eval_code.jsonl` and `train_mix.jsonl`, each with one JSON object containing a `text` field per line. Missing files raise errors. Changes to content or order can change the digests.

## 2. Test inventory

### Docs and examples

| Script | How to verify the result |
| :--- | :--- |
| [`test_docs.py`](test_docs.py) | Test the checker on valid and invalid examples, then check math markup, links and anchors. The two languages must agree on display equations, table dimensions, heading counts and benchmark table numbers. Recompute B/Tok and BPB from the CSVs and check the 900 MB mixed and per-domain tables, both rounds of split scoring times and the pruning chart. Match model hashes and training configurations across both CSVs. Check versions, callback names and the section order in both implementation guides against the source. |
| [`run_guide_examples.py`](run_guide_examples.py) | Extract every Python block from both guides in order and run each with a fresh global namespace. On an exception, report the file, block number and starting line. |

### Training and tokenization

| Script | How to verify the result |
| :--- | :--- |
| [`test_audit_round2.py`](test_audit_round2.py) | The Python reference recomputes merge gains from disjoint adjacent pairs, applies a 6-state UTF-8 filter and calls `Tokenizer` to segment whole documents at each step. Given a count table, a separate Python dynamic program excludes the candidate piece, recomputes its unigram deletion cost and checks the resulting counts. Compare trained models byte for byte on small corpora, including joint and separate runs for multiple targets. Also check temporary generator inputs in regular and flat batches, sampling and threaded calls, error reset between calls, removal of added tokens, empty or mixed-key vocabularies and rejection of list inputs. |
| [`test_high_order.py`](test_high_order.py) | Compare default training with `order=1, cache=False` byte for byte. Check that document-level leave-one-out scoring prunes a particular piece repeated in just one document. Record both pruning calls during higher-order training. Check trainer reuse, multiple targets, streaming and error propagation, B/Tok targets and conflicting budgets. A small vocabulary and a JSONL file with duplicates exercise the audit and sampling rules in [Section 4](#4-benchmarks--external-large-file-workspace). |
| [`test_sampling.py`](test_sampling.py) | Enumerate segmentations to check the sampling distribution. Compare two backpointer layouts on inputs of 65,536 and 65,537 bytes, checking ties, offsets and sampled paths. On the toy sampling input, `alpha=1e6` and `1e308` must return the best path. Reject `NaN` and either infinity. Test SentencePiece export with incomplete vocabularies, non-UTF-8 bytes, spaces and name collisions. |

**Does sampling follow the target distribution?** `test_perfect_sampling_distribution` uses the 9 counts in `TOY_COUNTS` and enumerates all 251 segmentations of `abcabcabca`. For each path $`s`$, sum its piece log probabilities to get $`S(s)`$, then normalize $`\exp(\alpha S(s))`$ over all paths to get $`p_s`$. For example, at $`\alpha=0`$ each path has probability $`1/251`$.

Draw 40,000 samples for each `alpha` in 0, 0.2 and 1. Let $`\hat p_s`$ be the empirical frequency of path $`s`$. Each run must meet both the total variation and KL divergence thresholds:

$$
\frac{1}{2}\sum_s\lvert\hat p_s-p_s\rvert\lt0.045,\qquad
\sum_{s:\hat p_s\gt0}\hat p_s\ln\frac{\hat p_s}{p_s}\lt0.005.
$$

A separate check resets the seed to 42 and requires identical ID sequences for 1 thread, 16 threads and flat batches with 16 threads. The distribution check tests the path probabilities in [perfect sampling](../docs/algorithm_en.md#4-perfect-sampling). The reproducibility check tests how the implementation assigns random draws.

**Did higher-order pruning use the requested model?** `check_anygram_dependency` checks the exceptions for a missing package, a missing or outdated version, or either missing callback. The C++ test checks both v1 function pointer types with `static_assert`.

`check_pruning_cache` records the order-six growth probe and pruning calls with `order=2`, `order=6` and `order='inf'`. It checks document count, thread count, order and a null return pointer on success. All three orders trigger two pruning rounds on this corpus. Both rounds must have candidates and `cache=int(trainer.cache)`. The C ABI uses `0` for unbounded order.

- The default and explicit `cache=True` must produce byte-identical models. Reusing the trainer with `False` gives the same first-round candidate count and different model bytes on this corpus.
- `ag_bp_probe_v1` (7 arguments) outputs total base-model LOO bits. `ag_bp_splits_v1` (12 arguments) outputs LOO cost deltas (after minus before). `check_scoring_errors` injects error strings, nonfinite values and a negative probe total, then checks that `RuntimeError` identifies the stage and preserves the callback error text when supplied.
- With document order fixed, the unbounded-order models trained with 1 and 4 threads must match byte for byte. After shuffling the documents, the unigram models must still match byte for byte. At unbounded order, the two vocabulary sizes must differ by at most 10.

### API and integration

| Script | How to verify the result |
| :--- | :--- |
| [`test_all_params.py`](test_all_params.py) | Change settings on a reused trainer and check types, limits, invalid inputs, ASCII digit chunks and `drop_dead`. Compare in-memory, temporary-file (`pread`) and streaming configurations. `test_audit_round2.py` also checks outputs for `cache_mb` values of 64, 1 and 0 on a corpus larger than 1 MiB. |
| [`test_full_api.py`](test_full_api.py) | The 35 groups cover `Tokenizer` instances returned by `Trainer`, saving and loading, buffer lifetimes, zero-copy NumPy decoding, the C++ character-offset fast path, batches, truncation, padding, tensors and export. For long multiline inputs, compare the ring buffer's output piece by piece with a full Python Viterbi table, then reconstruct the input from byte offsets. Also test a 900-byte piece. |
| [`test_innovations.py`](test_innovations.py) | Check rollback of an entire batch on ID collision, error locations, ID reservation during training and the independent effects of `atomic` and `special`. Compare `{% generation %}` assistant masks under character and byte offsets, including empty replies, combining marks and explicit offset output. Test template-cache isolation, dynamic arguments, sandboxing, `pickle`, UTF-8 merge restrictions and raw-byte round trips. |
| [`test_roadmap.py`](test_roadmap.py) | Record `mmap` load time in milliseconds. Compare IDs before and after loading, after a `pickle` round trip and after Hugging Face export. Check paired inputs, fill-in-the-middle (FIM) and chat templates, character and byte offsets, truncation, padding and streaming decode across split UTF-8 characters. |
| [`test_special_fix.py`](test_special_fix.py) | Check `allowed_special`, `disallowed_special` and `split_special_tokens` separately. For example, an explicitly blocked token must still raise `ValueError` when splitting is enabled. |

### Stress and regression

| Script | How to verify the result |
| :--- | :--- |
| [`stress_fuzz.py`](stress_fuzz.py) | Run 13,000 randomized iterations: 3,000 on bytes, vocabularies, sampling and Hugging Face comparisons; 3,000 on special tokens, NFC, offsets and streaming; 2,000 on truncation, padding and masks; and 5,000 on truncated or modified binary files. Separately compare model bytes for 1 and 16 threads across 8 combinations of `isolate_digits` and `ensure_unicode`. |
| [`test_regression.py`](test_regression.py) | Check fixed SHA-256 digests under the [conditions in Section 1](#what-affects-coverage). Take the first 500 documents each from Chinese, English and code, for 1,500 in total. Compare encodings across processes with `spawn` and `pickle` on the first 100. Prepend 8 edge cases for the legacy 80k model. For training, take the first 5,000 documents, cap the vocabulary at 5,000 and combine `isolate_digits` values 0 and 1 with both values of `ensure_unicode`. |

**How can I reproduce the digests?** For the encoding digest, write decimal IDs in document order, separated by commas within each document and ending each document with a semicolon. For training, hash the sequence of `piece:count;` entries sorted by piece bytes and the entire `.bpk` file separately. The script uses the same reference values across Python and NumPy versions. It also serializes the counts from a 32-thread `_core.train()` call with `Tokenizer` and compares the resulting bytes with the output of a 4-thread `Trainer` run.

### Native mathematical checks

[`test_core.cpp`](test_core.cpp) calls the training core directly. Build and run it separately. Consider `check_unigram_loss`: the counts of `a`, `b`, `aba` and `c` are 12, 7, 4 and 9. Splitting all 4 occurrences of `aba` into `a + b + a` adds 2 tokens per occurrence. The count of `a` rises by 8 and that of `b` by 4. Recompute the [unigram cost](../docs/algorithm_en.md#3-grow-and-prune) without smoothing or a leave-one-out correction:

$$
L(\boldsymbol c)=T\ln T-\sum_i c_i\ln c_i,\qquad T=\sum_i c_i,
$$

$$
\Delta=L(20,11,9)-L(12,7,4,9)\approx-0.654436\ \mathrm{nat}.
$$

The test uses the unrounded value and requires an absolute difference below $`10^{-12}`$ nats. It also checks that the frozen leave-one-out correction stays with the original piece when IDs change. Further checks use these references:

| Quantity | Independent reference |
| :--- | :--- |
| Paths and offsets | Assign a score of −1 per byte. On a tie for `aba`, the longest final piece wins. The forward path is `a + ba`, with spans `[7, 8)` and `[8, 10)` starting at offset 7. Also check reverse traceback, alternative splits after excluding a whole piece, and the IDs and offsets in higher-order candidate batches. |
| Document-level leave-one-out scores | Subtract each document's piece counts and length in turn, with smoothing $`10^{-4}`$, and compare with the histogram reduction. Cover single and repeated occurrences, an unseen ID and both sides of the 20-bit packing boundary. Absolute differences must be below $`1.1\times10^{-6}`$ nats for each piece's log-numerator term and $`4\times10^{-6}`$ nats for total loss. |
| Deletion sets | Enumerate all 32 subsets of 5 candidates. Check the minimum linear cost for a fixed price per extra token and a minimum deletion count. Test nested splits separately: removing `ab` as well forces `abc` to split into `a + b + c` instead of `ab + c`. |
| Budgets and multiple targets | Check budget allocation across two rounds, conflicting constraints, unordered and duplicate targets, the growth stopping probe for a B/Tok target and byte counts recovered from incomplete UTF-8 prefixes. A lower bound of 1 B/Tok still allows probing but imposes no token limit during pruning. |
| Parallel exceptions | Raise an exception in the calling thread and in a worker in separate runs. Check that all other threads finish before the caller receives the original exception. |

From the repository root, run with Python development headers and a C++17 compiler:

```bash
mkdir -p build
g++ -O2 -std=c++17 -pthread $(python3-config --includes) tests/test_core.cpp \
    -o build/test_core $(python3-config --embed --ldflags) \
    -Wl,-rpath,"$(python3 -c 'import sysconfig; print(sysconfig.get_config_var("LIBDIR"))')"
./build/test_core
```

## 3. Sanitizer stress tests (Linux + GCC)

Install the test dependencies from Section 1, Python development files and the corresponding GCC runtime libraries. Run from the repository root. The script defaults to `python3`; set `PYTHON` to select the interpreter with BytePiece installed.

```bash
bash tests/sanitizers/run_sanitizers.sh
```

The [script](sanitizers/run_sanitizers.sh) runs three checks in sequence in a temporary directory:

1. **Out-of-bounds access and undefined behavior.** Rebuild the extension with `-fsanitize=address,undefined` and run 6 scripts covering fuzzing, the training audit, the parameter matrix, the full API, sampling and higher-order training.
2. **Memory leaks.** Run the standalone C++ program [`leak_pure_cpp.cpp`](sanitizers/leak_pure_cpp.cpp) under LeakSanitizer with a baseline of 0 leaks.
3. **Thread access.** Run [`tsan_mt.cpp`](sanitizers/tsan_mt.cpp) under ThreadSanitizer. Each of 16 threads encodes 2,000 times on the same tokenizer, mixing Viterbi decoding and sampling with and without offsets.

## 4. Benchmarks & external large-file workspace

[`run_benchmark.py`](../benchmarks/run_benchmark.py) compares training and tokenization performance on public corpora. See [Benchmarks](../docs/benchmarks_en.md) for reproduction commands. To evaluate a trained vocabulary, use [`eval_high_order.py`](../benchmarks/eval_high_order.py) and `any-gram>=0.2.0`. Prepare disjoint training and held-out sets in advance. `--eval-dir` accepts one JSONL file or a directory containing `eval_*.jsonl` files. Each line can be a string or an object with a `text` field.

```bash
python benchmarks/eval_high_order.py --model model.bpk \
    --train train.jsonl --eval-dir eval/ --dedup-eval --audit --stability-docs 200
```

**Which documents count?** The script skips empty texts and normalizes each document to NFC. With `--dedup-eval`, it visits files in filename order and keeps only the first occurrence of each text across the held-out set. Scoring and stability sampling use that same order. The script reads the training set separately.

| Question | Calculation and interpretation |
| :--- | :--- |
| How predictable is the held-out set? | Fit any-gram once per vocabulary. The default orders are `1,3,6,inf`. Use `loo=-1` to compare the base model (`bpb`) with the same model using the document-prefix cache (`bpb_cache`). Let $`L`$ be total prediction cost in bits, $`B`$ the UTF-8 byte count of the NFC text and $`T`$ the token count. Sum across domains first, then compute BPB $`=L/B`$ and B/Tok $`=B/T`$ (`btok`). |
| Which splits might save bits? | `--audit` starts with ordinary multibyte pieces observed in this training stream. Exclude each candidate in turn and find its highest-scoring segmentation using the other ordinary pieces in the vocabulary. Skip added tokens, empty ID slots and pieces with no alternative path. Score-only vocabularies work too. Both modes estimate leave-one-document-out deltas with `delta_bits(splits, order='inf', cache=...)`. `negative_frac` is the fraction of candidates with a negative delta. Each rule is evaluated separately against the original stream. |
| How stable are the boundaries under sampling? | `--stability-docs N` takes the first N retained documents per file, then keeps only those strictly longer than 50 characters. Short documents count toward the limit. Use the set $`R`$ of internal Viterbi boundaries as the reference and skip documents with empty $`R`$. Draw 3 samples per document (default `alpha=0.3`). For each sampled boundary set $`S`$, compute $`2\lvert R\cap S\rvert/(\lvert R\rvert+\lvert S\rvert)`$ and average these scores per domain to get `boundary_f1`. |

**Check the selection order on a small sample.** In `test_audit_observed_splits`, `abc` occurs in the training stream but `ab` never occurs on its own. The only proposal is `abc → ab + c`: a candidate must occur in the stream, while its replacement pieces need only belong to the vocabulary. In `test_stability_sample`, the set of previously seen documents already contains `é`. Reading two spellings of `é`, two copies of `b`, then `c` and `d` gives `b` and `c` as the first 2 retained documents, before the length filter.

Check the effective sample when interpreting `boundary_f1`. If none of the first N documents exceeds 50 characters, the domain has no F1 entry. If some documents pass the length filter but all their reference segmentations lack internal boundaries, the function returns its default value of `1.0`.
