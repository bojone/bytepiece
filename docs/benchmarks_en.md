[Home](../README_en.md) · [Guide](guide_en.md) · [Algorithm](algorithm_en.md) · [Code](implementation_en.md) · **Benchmarks** · [Models](../models/README_en.md) · [Changelog](CHANGELOG_en.md) · [Tests](../tests/README_en.md) &nbsp;|&nbsp; [中文](benchmarks.md)

# Benchmarks

On 96 MB, 300 MB and 900 MB of mixed text with a 64,000-token cap, base pruning gave the lowest unbounded-order BPB with the any-gram 0.2.0 base evaluator. Cached pruning gave the lowest BPB with caching enabled. Unigram pruning produced the shortest sequences at all three scales.

[Setup](#1-benchmark-setup) · [Pruning](#21-higher-order-pruning) · [Training](#22-training-time-memory-and-compression) · [Speed](#24-encoding-and-decoding-throughput) · [Metrics](#3-vocabulary-size-and-scoring) · [Vocabularies](#4-pretrained-vocabularies) · [Analysis](#5-performance-analysis) · [History](#6-historical-results) · [Outlook](#7-future-work)

## 1. Benchmark setup

The main benchmarks use Chinese Wikipedia, English Wikipedia, and GitHub Python code. **Compare within each table.** The general benchmark holds out 24 MB; the pruning experiments specify their own evaluation sets and vocabulary limits. The 30 GB WuDao run is a private scaling check.

- **B/Tok ↑**: total UTF-8 bytes divided by total tokens, not an arithmetic mean of domain ratios.
- **BPB-n ↓**: bits per original byte needed by an order-n language model to predict held-out text. This is a statistical proxy, not a direct measure of downstream neural model quality.
- **MB/s ↑**: original bytes processed per second, best of three runs.

<details>
<summary>Hardware, versions, and scoring</summary>

- **Hardware & runtime**: Intel Xeon Platinum 8575C (192 vCPUs, all cores locked at 3.2 GHz, no single-core turbo), Python 3.12.
- **Versions tested**:
  - **BytePiece 1.0.2** with any-gram 0.2.0, compared with BytePiece 1.0.1 and any-gram 0.1.3. Section 2.2 opens with the 1.0.2 unigram benchmark. The collapsible section in 2.1 and the cross-library comparisons in Sections 2.2–2.4 retain the historical 1.0.0 measurements.
  - `sentencepiece 0.2.3` (C++; legacy `0.1.99` comparison in Section 6.4);
  - `tokenizers 0.23.3` (Rust; `0.21.1` reference in Section 6.4), `tiktoken 0.14.0` (Rust; `0.9.0` reference in Section 6.4);
  - `mistral-common 1.13.1` (`tekken v11`, Rust), public Qwen3 / Qwen2.5 vocabularies;
  - `PreTrainedTokenizerFast` adapter verified compatible with `transformers 5.24.1`.
- **Compression (`B/Tok`, higher is better)**: `raw UTF-8 bytes / encoded tokens` (without `<bos>`/`<eos>` or other special tokens), assigning every token a uniform cost of `1`. **Mixed compression** is **`total bytes / total tokens`** across the three 8 MB held-out sets (ZH, EN, Code)—not the arithmetic mean of per-domain ratios. Evaluated for all models, including pretrained `tiktoken o200k_base`.
- **Cross-Entropy (`BPB`, in `Bit/B`, lower is better)**:
  - Order-1 `BPB` (`BPB-1`): computed over the deterministic token sequence as $`\text{BPB} = -\frac{1}{L}\sum_{i=1}^N \log_2 p(w_i)`$, factoring as $`(\text{B/Tok})^{-1} \times (\text{Bit/Tok})`$ and naturally penalizing vocabulary bloat via $`\sum_w p(w) = 1`$. Unigram models use generative probabilities after sentinel exclusion and $`\ln Z`$ renormalization; BPE models use empirical token frequencies fitted on the training split outside the training timer (first-order empirical entropy), with penalties for unseen characters and zero-count tokens (methodology audit in Section 3.2);
  - Section 2.1 fits [any-gram](https://github.com/bojone/any-gram) on the tokenized training set and scores held-out documents. The base uses global frequencies at order 1, up to five preceding tokens at order 6 and all matching suffixes at unbounded order. Caching adds frequencies from the observed prefix at every order. See [Algorithm §3.4](algorithm_en.md).
- **Throughput (`MB/s`)**: $`10^6`$ bytes/second, best of 3 runs. `1T` is single-threaded single-document encoding; `Batch` is 32-way parallel encoding returning `list[list[int]]`; `Flat` is BytePiece's 32-thread zero-copy NumPy API `encode_batch_flat`.
- **Training resources:** each training run uses a fresh process. The 1.0.2 pruning comparison measures `train()` wall time and peak process memory (Section 2.1). The multi-library benchmark also times saving and, when `psutil` is installed, samples the memory of the process tree every 10 ms.
- **Variation:** timing depends on concurrent load on the shared host. Floating-point reductions in higher-order scoring can affect close rankings. Record both thread count and vocabulary when repeating a run.

</details>

<details>
<summary>Open datasets, licenses, and splits</summary>

All datasets require no authentication and carry clear licenses. For each shard, we take **the first 8 MB as the held-out evaluation set, then `--train-mb` MB as the training set** (strictly disjoint). Training mixes ZH/EN/Code 1:1:1 shuffled with fixed seed `42`:

| Domain | HuggingFace Dataset & Pinned Shards | License | Available Shard Text | Default Train Slice (32 MB/domain) | Heldout Eval Slice |
| :--- | :--- | :--- | ---: | ---: | ---: |
| Chinese | `wikimedia/wikipedia` (`20231101.zh/train-00002-of-00006.parquet`; automatically continues into `train-00001-of-00006.parquet` when exhausted) | CC BY-SA 3.0 / GFDL | 223.5 MB (624 MB joined) | 31,607 docs / 32.01 MB | 6,961 docs / 8.01 MB |
| English | `wikimedia/wikipedia` (`20231101.en/train-00028-of-00041.parquet`) | CC BY-SA 3.0 / GFDL | 316.1 MB | 13,276 docs / 32.15 MB | 3,685 docs / 8.00 MB |
| Code | `codeparrot/codeparrot-clean` (`file-000000000001.json.gz`, auto-generated files removed, permissive licenses only) | MIT / Apache-2.0 / BSD / ISC / MPL-2.0 | 594.3 MB | 3,035 files / 32.00 MB | 853 files / 8.00 MB |

The first 500 Chinese held-out articles are also concatenated in groups of 50 into 10 long documents (~51.5 KB each) to measure long-text throughput.

</details>

### 1.3 Commands and baseline settings

Run from the repository root (in mainland China, set `HF_ENDPOINT=https://hf-mirror.com`; if `numpy < 2.0`, install `pip install "pyarrow<18"`):

```bash
pip install . pyarrow huggingface_hub requests psutil
pip install "sentencepiece>=0.2.3" "tokenizers>=0.23.3" "tiktoken>=0.14.0"

python benchmarks/run_benchmark.py --quick
python benchmarks/run_benchmark.py
python benchmarks/run_benchmark.py --train-mb 100 --vocab-size 50000
python benchmarks/run_benchmark.py --train-mb 300 --vocab-size 100000
python benchmarks/run_benchmark.py --skip-train --sampling

# Optional: run pip install . in the 0.6.3 checkout first.
python benchmarks/run_benchmark.py --legacy-repo /path/to/bytepiece-0.6.3 --libs bytepiece
```

<details>
<summary>Script options and baseline settings</summary>

Common flags: `--train-mb` (train MB per domain, default 32), `--eval-mb` (held-out MB per domain, default 8), `--vocab-size` (default 50000), `--threads` (default `min(32, CPU cores)`, also caps HF Rayon), `--libs` (subset selection), `--legacy-repo` (enables `0.6.3` comparison plus a 600-doc cross-engine bit-exactness check), `--skip-train` (reuse trained models for evaluation only), `--data-dir` / `--out-dir` (default `benchmarks/data` / `benchmarks/results`, git-ignored; use `--data-dir docs/data --out-dir docs/results` to reuse existing caches). Missing optional libraries are skipped automatically.

**Baseline fairness settings**:
- **BytePiece**: defaults are `max_piece_length=36, ensure_unicode=True, isolate_digits=0`. The higher-order comparison in Section 2.1 uses `order='inf'`. The unigram benchmark in Section 2.2 uses `order=1`. See Section 6 for historical BNLM settings.
- **SentencePiece `0.2.3`**: `byte_fallback=True`, NFC input preserving raw newlines, `identity` normalization, `add_dummy_prefix=False, remove_extra_whitespaces=False`, enlarged `max_sentence_length` to keep long documents. **The script benchmarks two configurations side-by-side by default**: (1) **Default settings** (`sp_unigram_default` / `sp_bpe_default` / `sp_bpe_raw_default`); (2) **Compression-tuned settings** (`sp_unigram` / `sp_bpe` / `sp_bpe_raw`, enabling lossless compression-friendly flags `split_by_unicode_script=False, split_by_number=False, allow_whitespace_only_pieces=True, max_sentencepiece_length=36, treat_whitespace_as_suffix=True`; ablations in Section 3.2). Besides whitespace-split `sp_bpe` / `sp_unigram`, we also test `sp_bpe_raw` with whitespace splitting disabled (`split_by_whitespace=False`). SP-Unigram fails with `isfinite` errors when whitespace splitting is disabled; on `>= 900 MB`, feeding whole documents underflows SP's linear-space forward EM on long space-free strings, so the script retries with **streaming chunks of at most 32 lines and 2 KB (split at safe UTF-8 boundaries)** preserving internal `\n`;
- **HF `tokenizers` `0.23.3`**: `NFC` + `ByteLevel` (GPT-2 regex pre-tokenization, full 256-byte alphabet). Its Unigram uses linear-space EM and panics with `likelihood is NAN` on unpre-tokenized paragraphs, so both BPE and Unigram train on regex pre-tokenized words;
- **tiktoken `o200k_base`**: official pretrained vocabulary, evaluated as an inference-only baseline (`encode_ordinary`).

</details>

## 2. Training and tokenization results

### 2.1 Higher-order pruning

#### Vocabulary cap of 64,000

Training sets use 32, 100 and 300 MB of whole documents per domain. After NFC normalization, they contain 47,918, 172,439 and 439,889 documents totaling 96,151,981, 300,005,400 and 900,019,621 bytes, respectively. Duplicates within training are retained. All three share a held-out set with zero whole-document matches against any training set after normalization. Removing three duplicate English documents leaves 11,496 documents and 24,013,238 bytes.

Each scale has four tokenizers. **Unigram** uses the BytePiece 1.0.2 default, `order=1`. The other three use `order='inf'`. Grow ranks merges by unigram gain, then Prune evaluates splits in two higher-order rounds:

- **0.1.3 Base**: BytePiece 1.0.1 with any-gram 0.1.3.
- **0.2.0 Base**: BytePiece 1.0.2 with any-gram 0.2.0 and `cache=False`.
- **0.2.0 + Cache**: the same versions with the default `cache=True`.

Training used Linux x86-64, Python 3.12.2, NumPy 2.5.5 and 16 workers. Each time measures one run of `train()`, including JSONL input, normalization, Grow and Prune. Initial compilation, saving and evaluation ran separately. Peak memory is the maximum process RSS in GiB at the end of `train()`. All 15 training jobs ran sequentially on the same set of logical CPUs on a shared host.

**Cross-evaluation.** Each tokenizer re-encodes all training and held-out documents. Both language model versions fit the resulting training sequences with the actual vocabulary size. The final three columns report mixed held-out BPB at unbounded order (`loo=-1`) with the 0.1.3 base, 0.2.0 base and cached 0.2.0 evaluators. Compare pruning methods within a column. Bold marks the minimum in each scoring column at each scale.

| Train | Pruning | Vocab | Time (s) | Peak (GiB) | Held-out B/Tok | 0.1.3 | 0.2.0 | 0.2.0 + Cache |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 96 MB | Unigram | 63,999 | 4.34 | 0.53 | 5.0914 | 2.017570 | 2.016961 | 1.518093 |
| 96 MB | 0.1.3 Base | 29,649 | 11.70 | 1.27 | 2.7819 | 1.844193 | 1.840367 | 1.377073 |
| 96 MB | 0.2.0 Base | 18,356 | 14.20 | 1.07 | 2.1694 | **1.835111** | **1.828983** | 1.376786 |
| 96 MB | 0.2.0 + Cache | 26,462 | 15.84 | 1.06 | 2.7653 | 1.842999 | 1.839128 | **1.370220** |
| 300 MB | Unigram | 64,000 | 11.34 | 0.92 | 5.1540 | 1.801417 | 1.799595 | 1.390590 |
| 300 MB | 0.1.3 Base | 27,618 | 36.59 | 3.28 | 3.0061 | 1.669548 | 1.664751 | 1.282596 |
| 300 MB | 0.2.0 Base | 15,157 | 45.36 | 2.84 | 2.3696 | **1.660793** | **1.653622** | 1.280166 |
| 300 MB | 0.2.0 + Cache | 27,173 | 49.15 | 2.57 | 2.9755 | 1.667470 | 1.662557 | **1.274630** |
| 900 MB | Unigram | 63,999 | 32.11 | 1.83 | 5.1724 | 1.574536 | 1.571255 | 1.253233 |
| 900 MB | 0.1.3 Base | 29,188 | 119.62 | 9.27 | 3.1775 | 1.478136 | 1.473590 | 1.169013 |
| 900 MB | 0.2.0 Base | 15,834 | 141.99 | 8.32 | 2.5943 | **1.473618** | **1.467774** | 1.170010 |
| 900 MB | 0.2.0 + Cache | 30,204 | 144.30 | 7.29 | 3.1407 | 1.478854 | 1.474282 | **1.166264** |

![Bits saved per 1,000 bytes relative to 0.1.3 base pruning, evaluated without the cache on the left and with it on the right](assets/pruning_comparison.svg)

Relative to 0.2.0 base pruning, cached pruning reduced the held-out token count by **21.55%, 20.36% and 17.40%** at the three scales. Cached BPB fell by 0.006566, 0.005537 and 0.003746, respectively, while base BPB rose by 0.010145, 0.008935 and 0.006509. On 900 MB, training took 141.99 s with base pruning and 144.30 s with cached pruning. Peak memory was 8.32 and 7.29 GiB, respectively.

The chart uses the vocabulary pruned with the earlier version as its zero point. On 900 MB with the 0.2.0 cached evaluator, the earlier base, new base and cached pruning scored 1.169013, 1.170010 and 1.166264 BPB. Rankings can differ by domain: on code, the lowest cached BPB came from the new base pruning (0.674859).

**Split scoring time on 900 MB.** With a 64,000-token cap, the three high-order runs score the same first-round candidates on the same token stream. Their pruning decisions change the second-round inputs. Times below cover only `ag_score_delete_words` (0.1.3) or `ag_score_delete_words_ex` (0.2.0). They exclude fitting, re-tokenization and vocabulary selection.

| Pruning | Round 1 candidates | Round 1 (s) | Round 2 candidates | Round 2 (s) |
| :--- | ---: | ---: | ---: | ---: |
| 0.1.3 Base | 96,890 | 22.35 | 39,316 | 44.33 |
| 0.2.0 Base | 96,890 | 24.64 | 26,008 | 56.24 |
| 0.2.0 + Cache | 96,890 | 30.38 | 39,848 | 59.85 |

#### Minimum training compression only

On 900 MB, `Trainer(min_compression=4.0, order='inf')` lets training determine the vocabulary size. Once compression reaches the target, Grow monitors the leave-one-out cost of the corresponding base model to decide when to stop. All three runs scored 64,310 splits in the first round. The last three columns use the same evaluators as above.

| Pruning | Vocab | Time (s) | Train B/Tok | Held-out B/Tok | 0.1.3 | 0.2.0 | 0.2.0 + Cache |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.1.3 Base | 35,467 | 138.21 | 4.0481 | 3.9654 | 1.497010 | 1.492809 | 1.185800 |
| 0.2.0 Base | 34,244 | 134.50 | 4.0456 | 3.9706 | **1.496823** | **1.492418** | 1.185044 |
| 0.2.0 + Cache | 36,827 | 156.66 | 4.0484 | 3.9568 | 1.498279 | 1.494261 | **1.181169** |

All three runs met the training compression target after re-tokenization. The default cached pruning produced 36,827 entries and 4.0484 training B/Tok versus 3.9568 held-out B/Tok. The constraint applies to training data. Held-out sequence length also depends on vocabulary coverage in new documents.

<details>
<summary>Reproduction and per-vocabulary measurements</summary>

Run `pip install -e ".[high-order]"` from the source root. Using the splits in Section 1.3, this example trains and evaluates both 1.0.2 tokenizers on 900 MB. Substitute `t32_e8` or `t100_e8` for the other scales. For the compression-only run, replace `max_vocab_size=64000` with `min_compression=4.0`.

```python
from pathlib import Path
from benchmarks.run_benchmark import JsonlCorpus
from bytepiece import Trainer

corpus = JsonlCorpus(Path('benchmarks/data/t300_e8/train_mix.jsonl'))
for name, opts in [('base', {'cache': False}), ('cache', {})]:
    tok = Trainer(max_vocab_size=64000, order='inf', **opts).train(
        corpus, workers=16, verbose=False)
    tok.save(name + '.bpk')
```

```bash
for mode in base cache; do
    python benchmarks/eval_high_order.py --model "$mode.bpk" \
        --train benchmarks/data/t300_e8/train_mix.jsonl \
        --eval-dir benchmarks/data/t300_e8 --dedup-eval --threads 16 \
        --output "$mode.json"
done
```

For the unigram control, use `Trainer(max_vocab_size=64000)`. For the earlier baseline, install `bytepiece==1.0.1` and `any-gram==0.1.3` in a separate environment and train with `Trainer(max_vocab_size=64000, order='inf')`. Score the resulting `.bpk` files in the 0.2.0 environment above. To reproduce the earlier scoring column, use `AnyGram(order='inf').fit(train, vocab_size=tok.vocab_size, compact=False)` in the 0.1.3 environment, call `score(docs, order='inf', loo=-1)` on the deduplicated documents for each domain and divide total bits by total bytes.

The [per-vocabulary CSV](assets/pruning_comparison.csv) records settings, times, peak memory, candidate counts, `.bpk` SHA-256 digests, training and held-out token counts, BPB at orders 1, 3, 6 and ∞ with each evaluator, and unbounded-order BPB by domain for all 15 runs. `round1_delta_s` and `round2_delta_s` record split scoring time per round. They are empty for unigram pruning, which does not use these callbacks. `prune_cache` is the training option. Column prefixes `ag013`, `ag020` and `ag020_cache` identify evaluators. `eval_bytes / eval_tokens` gives held-out B/Tok.

</details>

<details>
<summary>Historical comparison: BytePiece 1.0.0 by order, library and compression target</summary>

The following runs used BytePiece 1.0.0 with any-gram 0.1.3 in isolated training processes. Both the 300 MB and 900 MB runs held out 900 MB (300 MB per domain). The 10 GB run held out 24 MB.

#### 900 MB · 64k · 32T

| `order` | `1` | `6` | `'inf'` |
| :--- | ---: | ---: | ---: |
| Training time | **23.04 s** | 76.39 s | 79.66 s |
| Peak RAM | **1.96 GB** | 8.52 GB | 9.47 GB |
| Actual vocab | 63,999 | 38,776 | 29,188 |
| Mixed B/Tok ↑ | **4.985** | 3.712 | 3.170 |
| Mixed BPB-1 ↓ | **2.7346** | 3.0746 | 3.2998 |
| Mixed BPB-3 ↓ | **1.7987** | 1.8168 | 1.8902 |
| Mixed BPB-6 ↓ | 1.7203 | **1.6423** | 1.6505 |
| Mixed BPB-∞ ↓ | 1.7074 | 1.6217 | **1.6082 (-5.81%)** |
| Code BPB-∞ ↓ | 1.2909 | 1.2154 | **1.1950** |

<details>
<summary>300 MB · 32k · 32T</summary>

| `order` | `1` | `6` | `'inf'` |
| :--- | ---: | ---: | ---: |
| Training time | **7.47 s** | 24.66 s | 24.91 s |
| Peak RAM | **0.86 GB** | 3.19 GB | 3.48 GB |
| Actual vocab | 31,998 | 25,561 | 20,425 |
| Mixed B/Tok ↑ | **4.411** | 3.348 | 2.962 |
| Mixed BPB-1 ↓ | **2.9063** | 3.2394 | 3.4401 |
| Mixed BPB-3 ↓ | **1.9704** | 1.9760 | 2.0150 |
| Mixed BPB-6 ↓ | 1.8978 | 1.8269 | **1.8212** |
| Mixed BPB-∞ ↓ | 1.8882 | 1.8108 | **1.7930 (-5.04%)** |
| Code BPB-∞ ↓ | 1.5623 | 1.4842 | **1.4647** |

</details>

<details>
<summary>10 GB · 50k · 64T</summary>

| `order` | `1` | `6` | `'inf'` |
| :--- | ---: | ---: | ---: |
| Training time | **170.3 s** | 722.0 s | 786.1 s |
| Peak RAM | **4.50 GB** | 74.02 GB | 120.18 GB |
| Actual vocab | 49,994 | 49,992 | 34,203 |
| Mixed B/Tok ↑ | **4.927** | 4.492 | 3.591 |
| Mixed BPB-1 ↓ | **2.7207** | 2.8247 | 3.1302 |
| Mixed BPB-3 ↓ | **1.4144** | 1.4304 | 1.5969 |
| Mixed BPB-6 ↓ | 1.1728 | **1.1493** | 1.1837 |
| Mixed BPB-∞ ↓ | 1.1458 | 1.1218 | **1.1089 (-3.22%)** |
| Code BPB-∞ ↓ | 0.5588 | 0.5500 | **0.5310** |

</details>

Compared with `order=1`, unbounded pruning reduced mixed BPB-∞ by **5.04%, 5.81%, and 3.22%** on 300 MB, 900 MB, and 10 GB, respectively. The trade-offs are longer sequences, slower training, and extra memory for the language model index. Higher-order training took 3.3–3.5× as long in the two smaller runs and 4.2–4.6× as long on 10 GB.

<details>
<summary>30 GB WuDao · Chinese scaling check</summary>

At a 50k cap, `order=1` took 367.4 s and peaked at 6.25 GB. `order='inf'` yielded 41,505 pieces and lowered BPB-∞ from 1.2860 to 1.2650 (1.63%).

</details>

#### Across libraries: 900 MB, 64k cap

Each library used the same 900 MB training and 900 MB held-out texts, with `any-gram` for scoring. Each line links one configuration across two rankings; higher is better. The pretrained tiktoken vocabulary (about 200k) is a reference only.

![BPB-1 and BPB-∞ ranks for 13 configurations](assets/bpb_rank_inversion.svg)

BytePiece labels indicate the pruning order. Actual vocabulary sizes are 63,999, 38,776, 29,188, and about 45,000. SP means SentencePiece; Raw disables whitespace splitting. HF uses the GPT-2 regex.

| Tokenizer | B/Tok ↑ | BPB-1 ↓ | BPB-6 ↓ | BPB-∞ ↓ |
| :--- | ---: | ---: | ---: | ---: |
| BytePiece · 1 | **4.985** | **2.7346** | 1.7203 | 1.7074 |
| BytePiece · 6 | 3.712 | 3.0746 | **1.6423** | 1.6217 |
| BytePiece · ∞ | 3.170 | 3.2998 | 1.6505 | **1.6082** |
| BytePiece · ∞, C = 4 | 3.875 | 2.9966 | 1.6464 | 1.6235 |
| SP Unigram | 3.291 | 3.1172 | 1.7140 | 1.6522 |
| SP Unigram · tuned | 4.514 | 2.8900 | 1.6982 | 1.6817 |
| SP BPE | 3.419 | 3.2025 | 1.7165 | 1.6575 |
| SP BPE · tuned | 4.541 | 2.9792 | 1.7065 | 1.6901 |
| SP BPE Raw | 4.184 | 3.0716 | 1.7072 | 1.6828 |
| SP BPE Raw · tuned | 4.967 | 2.8712 | 1.7332 | 1.7204 |
| HF BPE | 3.939 | 3.0745 | 1.6774 | 1.6503 |
| HF Unigram | 3.084 | 3.3809 | 1.6991 | 1.6435 |
| tiktoken · o200k | 3.773 | 3.2654 | 1.6803 | 1.6565 |

<details>
<summary>BPB-∞ by domain</summary>

| Tokenizer | Chinese | English | Code |
| :--- | ---: | ---: | ---: |
| BytePiece · 1 | 2.1072 | 1.7241 | 1.2909 |
| BytePiece · 6 | 2.0280 | 1.6217 | 1.2154 |
| BytePiece · ∞ | **2.0183** | **1.6114** | **1.1950** |
| BytePiece · ∞, C = 4 | 2.0305 | 1.6287 | 1.2112 |
| SP Unigram | 2.0722 | 1.6462 | 1.2381 |
| SP Unigram · tuned | 2.1026 | 1.6771 | 1.2654 |
| SP BPE | 2.0821 | 1.6476 | 1.2428 |
| SP BPE · tuned | 2.1075 | 1.6896 | 1.2730 |
| SP BPE Raw | 2.0911 | 1.6902 | 1.2673 |
| SP BPE Raw · tuned | 2.1165 | 1.7400 | 1.3046 |
| HF BPE | 2.0766 | 1.6422 | 1.2322 |
| HF Unigram | 2.0637 | 1.6452 | 1.2216 |
| tiktoken · o200k | 2.0687 | 1.6435 | 1.2574 |

</details>

Tuning SP Unigram lowered BPB-1 from 3.1172 to 2.8900 but raised BPB-∞ from 1.6522 to 1.6817. Both SP BPE variants show the same reversal.

<details>
<summary>Transfer between corpora</summary>

Transferring the 32k vocabulary from 300 MB to a disjoint 900 MB corpus, unbounded pruning reduced BPB-6, BPB-∞, and code BPB-∞ by 2.33%, 3.41%, and 4.64% relative to order 1. In the opposite direction (900 MB, 64k → 300 MB), the reductions were 4.60%, 4.94%, and 6.13%.

</details>

#### Minimum training compression only

`min_compression=C` sets a floor on **training** B/Tok, not held-out B/Tok. The following runs omit `max_vocab_size`. At 900 MB and C = 4, the same floor produces very different vocabulary sizes depending on the pruning order.

#### 900 MB · 32T

| `order` · C | `1` · 4.0 | `'inf'` · 4.0 | `'inf'` · 4.4 |
| :--- | ---: | ---: | ---: |
| Training time | **67.0 s** | 100.8 s | 94.4 s |
| Actual vocab | 920,902 | **35,467** | 69,378 |
| Train B/Tok | 7.964 | **4.048** | **4.453** |
| Test B/Tok ↑ | **7.116** | 3.878 | 4.217 |
| Mixed BPB-1 ↓ | **2.3133** | 3.0157 | 2.8771 |
| Mixed BPB-3 ↓ | 1.8616 | 1.8118 | **1.7859** |
| Mixed BPB-6 ↓ | 1.8432 | **1.6472** | 1.6530 |
| Mixed BPB-∞ ↓ | 1.8348 | **1.6257** | 1.6348 |

<details>
<summary>300 MB · 32T</summary>

| `order` · C | `1` · 4.0 | `3` · 4.0 | `6` · 4.0 | `'inf'` · 4.0 |
| :--- | ---: | ---: | ---: | ---: |
| Training time | 31.0 s | 45.7 s | 30.7 s | **30.0 s** |
| Actual vocab | 832,122 | 154,006 | 31,281 | 31,956 |
| Train B/Tok | 8.641 | 5.490 | **4.053** | **4.051** |
| Test B/Tok ↑ | **6.889** | 4.760 | 3.707 | 3.686 |
| Mixed BPB-1 ↓ | **2.3635** | 2.7756 | 3.0866 | 3.0829 |
| Mixed BPB-3 ↓ | 2.0702 | **1.9322** | 1.9443 | 1.9467 |
| Mixed BPB-6 ↓ | 2.0601 | 1.8918 | 1.8278 | **1.8265** |
| Mixed BPB-∞ ↓ | 2.0552 | 1.8846 | 1.8150 | **1.8119** |

Matching the training and evaluation orders does not guarantee the best score. For instance, BPB-6 was slightly lower with `order='inf'` (1.8265) than with `order=6` (1.8278).

</details>

<details>
<summary>10 GB · 64T</summary>

| `order` · C | `'inf'` · 4.0 |
| :--- | ---: |
| Training time | 1061.3 s |
| Actual vocab | **56,511** |
| Train B/Tok | **4.062** |
| Test B/Tok ↑ | 4.056 |
| Mixed BPB-1 ↓ | 2.9211 |
| Mixed BPB-3 ↓ | 1.5200 |
| Mixed BPB-6 ↓ | 1.1642 |
| Mixed BPB-∞ ↓ | **1.1121** |

</details>

![Compression and prediction difficulty on 900 MB](assets/pareto_bpb_compression.svg)

Further right means shorter sequences; lower means easier prediction. The two points for `order='inf'`, C = 4 almost coincide. With a 64k cap the result is 3.875 B/Tok and 1.6235 BPB-∞; without a cap it is 3.878 and 1.6257. The two configurations stop Grow at different points.

</details>

### 2.2 Training time, memory, and compression

**BytePiece 1.0.2, default unigram pruning.** Run `benchmarks/run_benchmark.py --libs bytepiece --threads 32 --vocab-size 50000` with `--train-mb` set to 32, 100 and 300. Timing includes training and saving. Evaluation uses each complete 8 MB held-out slice, including duplicate documents. BPB uses the tokenizer's own piece scores. The last column reports single-thread encoding throughput for Chinese, English and code, in that order.

| Training set | Vocab | Time (s) | Peak (MiB) | Mixed B/Tok | Piece BPB | Encoding (MB/s) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| 96 MB | 49,995 | 4.32 | 646.8 | 4.887 | 2.7197 | 48.1 / 23.6 / 30.2 |
| 300 MB | 49,995 | 8.68 | 1,040.6 | 4.932 | 2.7049 | 53.1 / 24.6 / 32.7 |
| 900 MB | 49,995 | 20.47 | 1,985.4 | 4.948 | 2.7003 | 54.9 / 25.0 / 32.9 |

**Historical comparisons.** The following charts and tables and Sections 2.3 and 2.4 cover BytePiece 1.0.0 and the libraries evaluated alongside it.

![BytePiece 1.0.0 Training Efficiency and Encoding Throughput](assets/performance_overview.svg)

Each group shares the same training corpus and vocabulary target. The runs use 24 MB of held-out text and 32 threads (64 for 10 GB). ZH, EN, Code, and Mix report B/Tok; higher is better. See the note below for the 900 MB SP Unigram setup.

#### 96 MB · 50k

| Tokenizer | Time | Peak | ZH | EN | Code | Mix | BPB-1 ↓ |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| BytePiece · 1 | **3.96 s** | **640 MB** | 4.582 | **4.863** | 5.265 | 4.887 | **2.7197** |
| SP Unigram | 70.32 s | 1,885 MB | 4.184 | 3.932 | 2.357 | 3.269 | 3.0984 |
| SP Unigram · tuned | 91.79 s | 2,417 MB | 4.505 | 4.331 | 4.473 | 4.435 | 2.8675 |
| SP BPE | 13.27 s | 1,686 MB | 4.266 | 4.243 | 2.473 | 3.431 | 3.1758 |
| SP BPE · tuned | 13.05 s | 2,333 MB | **4.639** | 4.382 | 4.507 | 4.507 | 2.9543 |
| SP BPE Raw | 28.42 s | 3,579 MB | 4.187 | 4.607 | 3.786 | 4.167 | 3.0510 |
| SP BPE Raw · tuned | 27.48 s | 4,775 MB | 4.614 | 4.827 | **5.280** | **4.892** | 2.8583 |
| HF BPE | 28.00 s | 2,931 MB | 4.025 | 4.075 | 3.614 | 3.893 | 3.0644 |
| HF Unigram | 44.72 s | 2,842 MB | 3.986 | 3.095 | 3.031 | 3.319 | 3.2428 |
| tiktoken · o200k | - | - | 3.118 | 4.301 | 4.094 | 3.762 | - |

<details>
<summary>300 MB · 50k</summary>

| Tokenizer | Time | Peak | ZH | EN | Code | Mix | BPB-1 ↓ |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| BytePiece · 1 | **8.54 s** | **1,045 MB** | 4.572 | **4.908** | **5.384** | **4.932** | **2.7049** |
| SP Unigram | 227.44 s | 5,675 MB | 4.193 | 3.965 | 2.369 | 3.287 | 3.0860 |
| SP Unigram · tuned | 350.99 s | 6,665 MB | 4.518 | 4.369 | 4.568 | 4.483 | 2.8461 |
| SP BPE | 26.05 s | 3,933 MB | 4.238 | 4.261 | 2.484 | 3.436 | 3.1688 |
| SP BPE · tuned | 38.09 s | 5,536 MB | **4.599** | 4.395 | 4.543 | 4.511 | 2.9465 |
| SP BPE Raw | 70.76 s | 9,945 MB | 4.157 | 4.628 | 3.820 | 4.176 | 3.0434 |
| SP BPE Raw · tuned | 91.07 s | 12,737 MB | 4.576 | 4.849 | 5.347 | 4.904 | 2.8475 |
| HF BPE | 63.61 s | 6,145 MB | 4.007 | 4.091 | 3.633 | 3.900 | 3.0576 |
| HF Unigram | 92.73 s | 3,330 MB | 3.973 | 2.982 | 2.893 | 3.216 | 3.2884 |

</details>

<details>
<summary>900 MB · 100k</summary>

| Tokenizer | Time | Peak | ZH | EN | Code | Mix | BPB-1 ↓ |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| BytePiece · 1 | **28.91 s** | **2,247 MB** | 5.145 | **5.548** | **6.066** | **5.561** | **2.5386** |
| SP Unigram | 201.47 s | 10,035 MB | 4.371 | 4.128 | 2.301 | 3.313 | 2.9795 |
| SP Unigram · tuned | 528.03 s | 11,286 MB | 4.976 | 4.833 | 5.040 | 4.948 | 2.7293 |
| SP BPE | 79.12 s | 11,239 MB | 4.687 | 4.553 | 2.543 | 3.631 | 3.0454 |
| SP BPE · tuned | 116.72 s | 14,844 MB | **5.207** | 4.795 | 4.980 | 4.988 | 2.7921 |
| SP BPE Raw | 225.18 s | 28,720 MB | 4.599 | 5.140 | 4.069 | 4.561 | 2.9011 |
| SP BPE Raw · tuned | 250.18 s | 36,263 MB | 5.171 | 5.474 | 6.059 | 5.544 | 2.6784 |
| HF BPE | 203.39 s | 18,598 MB | 4.398 | 4.327 | 3.735 | 4.131 | 2.9389 |
| HF Unigram | 259.79 s | 8,250 MB | 4.247 | 2.787 | 2.737 | 3.126 | 3.3246 |

</details>

<details>
<summary>10 GB · 50k / 200k · 64T</summary>

Exporting four tiers in one run took **240.5 s** and peaked at **5.25 GB**. The smallest and largest tiers are shown below.

| Vocab | ZH | EN | Code | Mix | BPB-1 ↓ |
| :--- | ---: | ---: | ---: | ---: | ---: |
| 50k | 4.488 | 4.945 | 5.440 | 4.927 | 2.7213 |
| 200k | **5.589** | **6.279** | **6.824** | **6.189** | **2.4264** |

</details>

On 900 MB with a 100k target, BytePiece trained 8.7× as fast as tuned SP BPE Raw and used 6.2% of its peak memory. BytePiece adds pieces in batches without a corpus-wide occurrence index. These ratios depend on pre-tokenization, parallelism, and implementation; they are not intrinsic to the algorithms.

<details>
<summary>900 MB · SentencePiece scoring protocol</summary>

**Note on SP BPB at 900 MB**: Native `input=file` strips `\n` and inflates default SP-Unigram BPB to 3.7722; for fairness, we evaluate the **streaming 32-line-chunk model** preserving internal newlines (2,020 newline-containing pieces). Compression-tuned SP-Unigram with 2 KB streaming chunks (528.03 s / 11,286 MB) achieves ZH/EN/Code/Mixed BPB of `2.9108 / 2.7062 / 2.5706 / 2.7293` vs. BytePiece `1.0.0 (order=1)`'s **`2.7873 / 2.5418 / 2.2861 / 2.5386`**.

</details>

### 2.3 Non-Wikipedia Single-Domain Comparison (32 MB Six Domains + 300 MB Five Domains, 50k Vocab)

Across the six login-free 32 MB single-domain datasets, BytePiece `1.0.0 (order=1)` **achieves the lowest BPB on 5 of 6 domains (ZH, EN, Code, JA, RU)** and also overtakes tuned `SP-BPE-Raw` on Contest Code compression; on 32 MB Math, document-level LOO prunes single-document formula fragments so 1st-order BPB is slightly above SP (scaling to 300 MB reverses this to a new record low, see below). Measured with 32 threads and 4 MB held-out per domain; SP uses the compression-friendly flags + whitespace suffix from Section 3.2:

| Domain (Dataset) | Legacy `0.8.3` B/Tok / Bit/B (vocab) | Legacy `0.9.0` B/Tok / Bit/B | SP-Unigram B/Tok / Bit/B | SP-BPE-Raw B/Tok / Bit/B | **BytePiece `1.0.0` B/Tok / Bit/B (Time)** |
| :--- | ---: | ---: | ---: | ---: | ---: |
| ZH synthetic (`chinese-cosmopedia`) | 5.463 / 2.2194 (35k) | 6.225 / 2.0629 | 6.433 / 2.0347 | **6.754** / 2.0469 | 6.616 / **1.9876** (1.52 s) |
| EN web (`fineweb-edu`) | 4.243 / 2.7272 (28k) | 5.283 / 2.3526 | 5.073 / 2.3303 | **5.922** / 2.3597 | 5.862 / **2.2278** (2.74 s) |
| Contest code (`code_contests`) | 5.211 / 2.1540 (18k) | 6.545 / 1.8434 | 4.654 / 2.2117 | 7.836 / 1.7450 | **7.838** / **1.6027** (1.87 s) |
| Math (`finemath`) | 3.760 / 3.3101 (50k) | 4.496 / 2.7536 | 5.097 / **2.4020** | **5.681** / 2.4047 | 4.923 / 2.4394 (3.35 s) |
| JA web (`fineweb-2 jpn`) | 5.533 / 2.1812 (40k) | 6.356 / 1.9858 | 6.769 / 1.9256 | **6.950** / 1.9849 | 6.779 / **1.9086** (1.96 s) |
| RU web (`fineweb-2 rus`) | 5.666 / 2.0288 (19k) | 7.507 / 1.7544 | 8.065 / 1.5566 | **8.754** / 1.5972 | 8.630 / **1.4940** (5.87 s) |

- **300 MB single-domain scaling (32 MB held-out + 300 MB train each, 50k)**: Scaling 10× to 300 MB, BytePiece finishes in **6.5–16.3 s** across the five non-code domains—ZH synthetic (**`6.797 / 1.9477`**, 6.45 s), EN web (**`5.885`** / `2.2320`, 10.31 s), JA web (**`6.732 / 1.9277`**, 6.95 s), RU web (**`8.668 / 1.4888`**, 16.31 s), and Math (**`4.668 / 2.6245`**, 10.86 s)—lifting compression by **+2.7%–+11.8%** over the strongest legacy `0.9.3` bidirectional `bi-am` across all five domains and setting new BPB lows on ZH, RU, and Math.

### 2.4 Encoding and decoding throughput

These results use 96 MB / 50k models. Throughput is in MB/s. Triples refer to Chinese, English, and code, in that order.

#### Deterministic throughput (single-thread & 32-thread batch across ZH/EN/Code)

| Library / Algorithm | ZH 1T↑ | ZH Long 1T↑ | EN 1T↑ | Code 1T↑ | Batch ZH/EN/Code↑ | Flat ZH/EN/Code↑ |
| :--- | ---: | ---: | ---: | ---: | :---: | :---: |
| **BytePiece `1.0.0`** | **56.2** | **77.2** | **23.6** | **32.5** | **292.9 / 201.2 / 278.8** | **606.4 / 326.3 / 649.3** |
| SP-Unigram `0.2.3` (default) | 26.5 | 37.6 | 14.8 | 15.4 | 98.4 / 88.3 / 58.9 | - |
| SP-Unigram `0.2.3` (compression-tuned) | 26.9 | 35.5 | 15.3 | 13.9 | 92.7 / 80.1 / 82.5 | - |
| SP-BPE `0.2.3` (default) | 15.0 | 17.3 | 3.7 | 4.2 | 91.9 / 54.7 / 42.1 | - |
| SP-BPE `0.2.3` (compression-tuned) | 15.3 | 16.7 | 3.8 | 3.4 | 103.7 / 58.1 / 45.1 | - |
| SP-BPE-Raw `0.2.3` (default) | 14.7 | 16.7 | 3.6 | 4.0 | 92.6 / 55.3 / 46.1 | - |
| SP-BPE-Raw `0.2.3` (compression-tuned) | 15.2 | 14.8 | 3.4 | 2.9 | 88.6 / 50.6 / 41.1 | - |
| HF `tokenizers` BPE `0.23.3` | 3.2 | 3.9 | 2.7 | 2.4 | 23.4 / 31.1 / 28.1 | - |
| HF `tokenizers` Unigram `0.23.3` | 2.1 | 3.1 | 2.1 | 1.6 | 8.9 / 6.9 / 5.2 | - |
| *Ref: tiktoken `o200k_base` `0.14.0`* | 12.8 | 14.7 | 20.7 | 19.1 | 47.0 / 79.2 / 102.6 | - |

- **Backtracking, vectorcall & multi-scale throughput**: `0.9.4` upgrades `unigram_decode` to O(1) `best_node` backtracking on standard-length texts ($`n \le 65536`$) (reaching **61.2 MB/s** ZH 1T, **80.4 MB/s** ZH Long, and **660.9 / 343.6 / 674.5 MB/s** Flat on the same-vocabulary 96 MB 50k baseline; the `1.0.0` vocabulary above scores **56.2 MB/s** due to longer pieces and denser prefixes); `1.0.0` upgrades non-ASCII NFC normalization to `PyObject_Vectorcall` (Python 3.9+), adding another **+4.6%** on 64k ZH single-thread (`52.7 → 55.1 MB/s`) and **+3.0%** on 32-thread `Flat` (`578.3 → 595.8 MB/s`). Same-size open models reach **62.0 / 26.6 / 34.2 MB/s** 1T (**622 / 338 / 666 MB/s** Flat) at 300 MB / 50k and **53.4 / 23.3 / 30.0 MB/s** 1T (**607 / 328 / 617 MB/s** Flat) at 900 MB / 100k.
- **Ultra-long newline-free stress test**: On a **64 MB single string with zero newlines** (~67.1M tokens), the 512 B score ring buffer + 1-byte length backpointers require only **64 MB** of DP workspace (**12× less** than naive unbounded decoding's **768 MB**), reaching **126.4 MB/s** single-threaded (~**30% faster** than small-window chunking, with zero boundary approximation).

#### Batch decoding (`decode_batch`) throughput

`decode` / `decode_batch` include a zero-copy fast path for contiguous 1D native integer buffers (such as the `np.int32` arrays returned directly by `encode_batch_flat`), measured on 5,000 mixed ZH/EN/Code documents (16k vocabulary exported to SP):

| Library / API | Threads | Batch Decode Throughput↑ |
| :--- | ---: | ---: |
| **BytePiece `1.0.0` `decode_batch(np.int32)`** | 1 | **271.1 MB/s** |
| BytePiece `1.0.0` `decode_batch(list)` | 1 | 221.0 MB/s |
| SP-Unigram `0.2.3` `decode` | 1 | 88.2 MB/s |
| tiktoken `o200k_base` `decode_batch` | 32 | 78.6 MB/s |

#### Randomized tokenization (Subword Regularization) throughput & exactness

Randomized modes differ across libraries: **tiktoken** has none; **SP-BPE / HF-BPE** only support BPE-Dropout; **SP-Unigram / HF-Unigram** and **BytePiece** sample from $`P(w) \propto \exp(\alpha S(w))`$ (96 MB / 50k models, `alpha=0.2`, BPE `dropout=0.1`):

| Library / Randomized Mode | 1T ZH / EN / Code↑ | 32-Thread Batch ZH / EN / Code↑ | 1T Same-Seed Reproducible | 32T Same-Seed Reproducible | 1T == 32T |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **BytePiece `1.0.0` perfect sampling (`alpha=0.2`)** | **31.3 / 11.1 / 11.0** | **216.0 / 101.6 / 109.8** (Flat **478.0 / 218.5 / 211.1**) | **Yes** | **Yes** | **Token-identical** |
| SP-Unigram `0.2.3` full lattice (`nbest=-1`) | 5.0 / 2.4 / 2.2 | 64.5 / 36.3 / 26.5 | Yes | **No** | **No** |
| SP-Unigram `0.2.3` Top-k (`nbest=64`) | 1.0 / 0.6 / 0.7 | 18.8 / 18.8 / 15.2 | Yes | **No** | **No** |
| HF-Unigram `0.23.3` (`nbest=0`) | 1.1 / 0.9 / 0.9 | 19.7 / 17.0 / 14.9 | No seed API | **No** | **No** |
| SP-BPE `0.2.3` (`dropout=0.1`) | 13.1 / 3.4 / 3.4 | 112.5 / 59.5 / 35.1 | Yes | **No** | **No** |
| HF-BPE `0.23.3` (`dropout=0.1`) | 3.0 / 2.2 / 2.1 | 33.6 / 29.1 / 29.0 | No seed API | **No** | **No** |
| tiktoken `0.14.0` | Unsupported | Unsupported | - | - | - |

On a 10-byte string with **251** valid segmentations (100,000 samples vs. exact Boltzmann distribution):
- **BytePiece perfect sampling**: Covers all **251/251** segmentations at $`\alpha = 0, 0.2, 1.0`$, with TVD **0.015–0.019** and KL **≈ 0.0011** (at the $`N = 10^5`$ Monte Carlo floor $`(K - 1)/(2N) = 0.00125`$); **4.6–6.3×** faster than SP full-lattice 1T and **6.0–8.0×** on 32T zero-copy, with per-document seed derivation guaranteeing **strict cross-thread reproducibility**.
- **SP-Unigram `0.2.3`**: `nbest=-1` is exact (KL ≈ 0.0013) but **non-reproducible** under OpenMP; `nbest=16` covers only 16/251 segmentations (KL **0.98–2.75**), and `nbest=64` frequently logs `NBest search exceeded max shrink count` and silently falls back to Viterbi.
- **HF-Unigram `0.23.3`**: Requires `unk_token`; `nbest_size=0` actually caps at **16** candidates (TVD **0.63–0.90**), and `alpha=0` collapses to a single deterministic segmentation (TVD **0.996**).

## 3. Vocabulary size and scoring

### 3.1 96 MB Per-Domain BPB & 10 GB Vocabulary Scaling (50k → 200k)

Heldout BPB (`Bit/B`) and compression (`B/Tok`) across 50k models trained on the 96 MB open mix:

| Model | ZH Bit/B↓ | EN Bit/B↓ | Code Bit/B↓ | Mixed Bit/B↓ | Mixed B/Tok↑ |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **BytePiece `1.0.0` (`order=1`)** | **2.9773** | **2.7189** | **2.4623** | **2.7197** | 4.887 |
| BytePiece `0.9.2` / `0.9.3` (legacy BNLM, L2R) | 3.0064 | 2.7631 | 2.4890 | 2.7530 | 4.661 |
| SP-Unigram `0.2.3` (default) | 3.1963 | 2.9360 | 3.1627 | 3.0984 | 3.269 |
| SP-Unigram `0.2.3` (compression-tuned) | 3.0385 | 2.8513 | 2.7125 | 2.8675 | 4.435 |
| HF Unigram `0.23.3` | 3.2312 | 3.3276 | 3.1696 | 3.2428 | 3.319 |
| SP-BPE `0.2.3` (default, freq-fitted) | 3.2277 | 2.9918 | 3.3080 | 3.1758 | 3.431 |
| SP-BPE `0.2.3` (compression-tuned, freq-fitted) | 3.0595 | 2.9592 | 2.8440 | 2.9543 | 4.507 |
| SP-BPE-Raw `0.2.3` (default, freq-fitted) | 3.1965 | 2.9200 | 3.0364 | 3.0510 | 4.167 |
| SP-BPE-Raw `0.2.3` (compression-tuned, freq-fitted) | 3.0344 | 2.8995 | 2.6406 | 2.8583 | **4.892** |
| HF BPE `0.23.3` (freq-fitted) | 3.2219 | 2.9451 | 3.0260 | 3.0644 | 3.893 |

Single-run multi-tier export (`[200k, 150k, 100k, 50k]`) on a **10 GB open mix** (2.62 GB full ZH Wikipedia + 3.65 GB EN Wikipedia + 3.65 GB permissive GitHub Python, same 24 MB held-out sets):

| Version (10 GB single-run 4-tier export) | Train Time / Peak RSS | 50k Bit/B↓ (B/Tok↑) | 100k Bit/B↓ (B/Tok↑) | 150k Bit/B↓ (B/Tok↑) | 200k Bit/B↓ (B/Tok↑) |
| :--- | :---: | ---: | ---: | ---: | ---: |
| `0.8.3` (legacy BNLM) | - | 2.8103 (4.591) | 2.7078 (5.119) | 2.6647 (5.394) | 2.6428 (5.558) |
| `0.9.0` (`m=32`, 32T) | 376.4 s / ~38 GB | 2.7458 (4.602) | 2.6020 (5.205) | 2.5371 (5.549) | 2.4954 (5.837) |
| `0.9.1` (`m=32`, 32T) | 527.4 s / 39.0 GB | 2.7304 (4.611) | 2.5705 (5.222) | 2.4940 (5.577) | 2.4479 (5.838) |
| `0.9.2` (`auto=222`, 32T) | - / 33.6 GB | 2.7264 (4.618) | 2.5633 (5.230) | 2.4881 (5.585) | 2.4414 (5.854) |
| `0.9.4` (`order=1` MLE, 64T) | 213.9 s / 6.19 GB | 2.7223 (4.927) | 2.5554 (5.540) | 2.4778 (5.898) | 2.4268 (6.191) |
| **`1.0.0` (`order=1`, $`\Phi_{\text{LOO}}`$, 64T)** | **240.5 s / 5.25 GB** | **2.7213 (4.927)** | **2.5548 (5.540)** | **2.4763 (5.900)** | **2.4264 (6.189)** |

- **100% bit-exact multi-tier == single-tier parity**: Forking in-flight at the first growth milestone with $`V \ge 1.5 K_i`$ makes **every exported tier 100% bit-identical to standalone training with zero extra scans** (on 10 GB, standalone 50k and the 50k tier of the 4-tier export both yield `49,994` pieces at `4.927 B/Tok`, vs. legacy `0.9.1`'s `4.604 / 2.7364` vs. `4.611 / 2.7304`); 200k reaches **`6.189 B/Tok`** (ZH/EN/Code `5.589 / 6.279 / 6.824`, BPB `2.7224 / 2.3928 / 2.1635`), edging out `0.9.4` on BPB across all four tiers while cutting peak RSS by **15.2%** vs. `0.9.4` (6.19 GB) and **84.4%** vs. `0.9.2` (33.6 GB).
- **Shortest token sequence $`\ne`$ minimum-entropy coding**: Tuned SP-BPE `0.2.3` has worse Mixed BPB (96/300 MB `2.9543 / 2.9465`) than SP-Unigram (`2.8675 / 2.8461`); even `SP-BPE-Raw` trails BytePiece badly on Mixed BPB (`2.8583` vs. `2.7197` at 96 MB) while losing on both compression and BPB at 300 MB / 900 MB.
- **EM & vocabulary scaling**: Hard-EM on a fixed 50k vocab leaves compression unchanged while lowering BPB (`2.9798 → 2.9724`, ~-0.25%); scaling 50k → 200k on 10 GB shows zero vocabulary-bloat penalty (`-0.167 → -0.079 → -0.050 bit/byte` for `1.0.0`).

### 3.2 SentencePiece Split-Flag Ablation & `<unk>` / Normalization Audit

#### SentencePiece split-flag ablation (96 MB, 50k vocab)

By default, SP sets `split_by_unicode_script=True`, `split_by_number=True`, `allow_whitespace_only_pieces=False`, `max_sentencepiece_length=16`, and `treat_whitespace_as_suffix=False`. Relaxing these lossless constraints step by step (`identity` normalization, `byte_fallback=True`):

| Model Configuration | ZH B/Tok↑ | EN B/Tok↑ | Code B/Tok↑ | Mixed B/Tok↑ | Mixed Bit/B↓ |
| :--- | ---: | ---: | ---: | ---: | ---: |
| SP-BPE (SP default splits) | 4.266 | 4.243 | 2.473 | 3.431 | 3.1758 |
| SP-BPE (whitespace-only pieces only) | 4.272 | 4.241 | 3.712 | 4.058 | 3.0492 |
| SP-BPE (no script/number split only) | 4.609 | 4.405 | 2.767 | 3.725 | 3.0821 |
| SP-BPE (`max_sentencepiece_length=36` only) | 4.264 | 4.243 | 2.475 | 3.432 | 3.1756 |
| SP-BPE (all 4 flags) | 4.629 | 4.403 | 4.439 | 4.488 | 2.9586 |
| **SP-BPE (all 4 + whitespace suffix)** | **4.639** | 4.382 | 4.507 | **4.507** | **2.9543** |
| SP-BPE-Raw (no whitespace split, other SP defaults) | 4.187 | 4.607 | 3.786 | 4.167 | 3.0510 |
| **SP-BPE-Raw (all 4 + whitespace suffix)** | **4.614** | 4.827 | **5.280** | **4.892** | **2.8583** |
| SP-Unigram (SP default splits) | 4.184 | 3.932 | 2.357 | 3.269 | 3.0984 |
| **SP-Unigram (all 4 + whitespace suffix)** | **4.505** | 4.331 | **4.473** | **4.435** | **2.8675** |
| **BytePiece `1.0.0` (`order=1`)** | 4.582 | **4.863** | 5.265 | 4.887 | **2.7197** |

- **Main drivers**: `allow_whitespace_only_pieces=True` merges code indentation (Code `2.473 → 3.712`); disabling `split_by_unicode_script` and `split_by_number` merges Kanji-Kana and alphanumeric tokens (ZH `4.266 → 4.609`); `treat_whitespace_as_suffix=True` improves both B/Tok and BPB; `max_sentencepiece_length=36` alone has almost no effect. Raising SP-Unigram `num_sub_iterations=4` or `shrinking_factor=0.85` adds 35%–43% time for `< 0.0014` BPB.

#### BPE frequency fitting, renormalization & `<unk>` methodology audit

1. **$`Z`$-correction does not touch `<unk>` mass**: SP assigns `<unk>` zero probability during EM; post-EM unreachable-piece pruning and hard cutoff drop pieces without renormalizing, leaving $`Z = \sum_{w \in V_{\text{normal}}} p(w)`$ at `0.980–0.995`. Subtracting $`\ln Z`$ solely repairs that truncation artifact.
2. **Rankings are fully robust to the `<unk>` convention**: Uncovered characters are only **0.11%–0.14%** of held-out bytes; whether charging native `<unk>`, spreading $`1 - Z`$ over ~150k Unicode codepoints, or making `<unk>` free, SP trails BytePiece everywhere:

| Train Size | SP Uncovered Bytes | SP (`<unk>` free, normal only) | SP ($`1 - Z`$ over Unicode) | SP (native `<unk>`) | **BytePiece `1.0.0` (`order=1`)** |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **96 MB** | 0.123% | 2.8511 | 2.8605 | 2.8675 | **2.7197** |
| **300 MB** | 0.140% | 2.8265 | 2.8381 | 2.8461 | **2.7049** |
| **900 MB** | 0.106% | 2.7146 | 2.7227 | 2.7293 | **2.5386** |

3. **Empirical BPE BPB scope**: BPE vocabularies contain **0.39%–2.05%** zero-count "ghost tokens" shadowed by later merges (hit ~1,300–2,200 times on held-out sets), charged `min_logprob - 10`.

## 4. Pretrained vocabularies

Comparing the latest official open pretrained vocabularies on the **three open held-out sets** from Section 1:

| Pretrained Tokenizer | Actual Vocab | 1T ZH/EN/Code↑ | 32T ZH Batch↑ | ZH Wiki B/Tok↑ | EN Wiki B/Tok↑ | Code B/Tok↑ | Mixed B/Tok↑ |
| :--- | ---: | :---: | :---: | ---: | ---: | ---: | ---: |
| **BytePiece `eu.plus.240k` (general, 185 GB ZH/EN/Code)** | 239,862 | **54.7 / 17.2 / 28.6** | **609.0** (Flat) | **3.424** | **5.361** | **4.280** | **4.212** |
| **BytePiece `eu.plus.160k` (general)** | 159,831 | **56.7 / 17.3 / 29.8** | **641.9** (Flat) | 3.068 | **5.200** | 3.990 | 3.902 |
| tiktoken `o200k_base` (`0.14.0`) | 200,019 | 14.2 / 23.5 / 21.0 | 41.6 | 3.118 | 4.301 | 4.094 | 3.762 |
| tiktoken `o200k_harmony` (`0.14.0`) | 201,088 | 14.0 / 24.6 / 21.4 | 42.8 | 3.118 | 4.301 | 4.094 | 3.762 |
| tiktoken `cl100k_base` (`0.14.0`) | 100,277 | 12.5 / 15.9 / 13.2 | 36.9 | 2.183 | 4.216 | 4.132 | 3.201 |
| Qwen3 / Qwen2.5 (`tokenizers 0.23.3`) | 151,669 / 151,665 | 2.9 / 2.2 / 2.1 | 15.9 | **3.406** | 4.002 | 4.025 | 3.788 |
| Mistral `tekken v11` (Small 3.2, `1.13.1`) | 131,072 | 9.1 / 11.8 / 11.0 | No native batch API | 2.765 | 4.004 | 3.786 | 3.426 |
| **BytePiece `zh.id.eu.240k` (ZH-web trained)** | 239,066 | **44.9 / 33.3 / 43.7** | **572.4** (Flat) | 2.864* | 3.317* | 2.058* | 2.640* |
| **BytePiece `zh.id.eu.160k` (ZH-web trained)** | 159,220 | **46.9 / 37.1 / 47.8** | **524.6** (Flat) | 2.796* | 3.037* | 1.946* | 2.498* |

- **Generational audit**: Mistral Small 3.2 `tekken v11`'s core BPE vocabulary remains **131,072** (identical to Nemo `v3`); Qwen3 and Qwen2.5 share the exact same `vocab.json` hash; `o200k_harmony` only adds control tokens.
- **General-purpose & domain match**: `eu.plus.240k` leads on EN Wikipedia (5.361), Code (4.280), and Mixed compression (**4.212**), ties Qwen3 on ZH Wikipedia, and runs **3.9×** faster than `o200k_base` single-threaded (**14.6×** on zero-copy ZH batch). Domain-matched 100k BytePiece reaches **5.561** mixed compression (10 GB 200k: **6.189**), showing domain-matched training beats scaling up a generic vocabulary alone.

## 5. Performance analysis

### 5.1 Tokenization Speed Attribution (Why Is ZH Much Faster Than EN and Code?)

Throughput differences across domains are governed by **Trie probes per byte** and **average document length** (instrumented below on the `0.8.x` open 50k model; see Section 2.4 for latest throughput):

| Eval Set (same open 50k model) | Avg Doc Length | Trie Steps / Byte `steps/B` | DP Updates / Byte `upd/B` | 1-Thread Throughput |
| :--- | ---: | ---: | ---: | ---: |
| Chinese Wikipedia | 1,151 B | 1.76 | 1.03 | 58.6 MB/s |
| Chinese Long Docs (50-doc concat) | 51,482 B | 1.76 | 1.03 | **79.5 MB/s** |
| English Wikipedia | 2,171 B | **3.61** | 1.36 | 26.6 MB/s |
| GitHub Python Code | 9,379 B | **4.30** | 1.25 | 32.2 MB/s |

- In 3-byte UTF-8 Chinese characters, continuation bytes rarely start long tokens (1.76 probes/B); English and code have dense prefixes (`t/th/the...`, `s/se/sel/self.`), requiring **2.1–2.4×** more probes/B.
- Short ZH articles (~1.15 KB) incur higher per-document fixed overhead; concatenating into ~51 KB documents lifts throughput from **58.6 to 79.5 MB/s (+36%)**.

### 5.2 Why Is BPE (and Default SP) Compression Lower on Code?

**27.1%** of bytes in the code eval set are whitespace (indentation and newlines), and identifiers sit tightly against operators:
- **Regex / whitespace pre-tokenization boundaries**: HF BPE's GPT-2 regex splits letters, digits, punctuation (including `_`), and whitespace so `__init__`, `self.`, and `=None` cannot merge across classes; default SP maps spaces to `▁`, splitting 12-space indents into 12 `▁` tokens. Over the first 200 code files, **pure-whitespace token share under default splits** is **38.7%** (SP-BPE), **42.5%** (SP-Unigram), and **9.1%** (HF-BPE), vs. just **7.9%** for BytePiece.
- **Cross-boundary & cross-line atomic pieces**: With no pre-tokenization and no hard newline boundary, structures like `:\n    ` and `\n    return ` merge directly; at 300 MB / 900 MB, BytePiece leads tuned `SP-BPE-Raw` on both Code compression (`5.384 / 6.066`) and Code BPB (**`2.4623`** at 96 MB, **`2.2861`** at 900 MB).

## 6. Historical results

This section preserves the complete historical evolution from `0.2.0` to `1.0.0`, retired BNLM ablations, and legacy third-party comparisons.

![Order-1 training costs and results by release on 96 MB](assets/scaling_evolution.svg)

Compared with `0.8.0`, `1.0.0 (order=1)` cuts Mixed BPB cumulatively by **9.84% / 8.76% / 10.13%** across 96 / 300 / 900 MB; compared with `0.9.4` (MLE), it simultaneously improves held-out Mixed `B/Tok` (`+0.47% / +0.14% / +0.20%`) and `BPB` (`-0.29% / -0.09% / -0.08%`) at every scale.

<details>
<summary>6.1 Algorithm Evolution (0.8.0 → 1.0.0)</summary>

On top of the C++17 engine baseline (`0.8.0`), `0.8.1` through `1.0.0` span nine algorithmic iterations:
1. **`0.8.1` fixes `ensure_unicode` rare-character dead paths**: Replaces missing N-gram scores with a finite $`-1000`$ penalty to eliminate dead DP states.
2. **`0.8.2` removes hard newline boundaries**: `\n` participates as an ordinary byte; inference upgrades to full-segment exact decoding with a score ring buffer and 1-byte length backpointers.
3. **`0.8.3` exact deletion-NLL truncation**: Ranks pieces beyond `max_vocab_size` by exact global deletion NLL increase $`\Delta\mathrm{NLL}(w)`$.
4. **`0.9.0` explicit boundary calibration (BOW/EOW)**: Analytically estimates hierarchical suffix-backoff end-of-word probabilities $`q(h)`$ and token-initial probabilities $`p_{\text{bow}}(c)`$ for a cleaner candidate pool.
5. **`0.9.1` unified halving pruning**: Merges coarse count pruning and $`\Delta\mathrm{NLL}`$ refinement into one halving redistribution trajectory.
6. **`0.9.2` adaptive BNLM threshold & cutoff-free pruning**: `min_count='auto'` uses the parameter-free square-root law $`\mathrm{round}(\max(2, \sqrt{N_0/K}))`$ and drops the hard count floor within $`4K`$.
7. **`0.9.3` bidirectional BNLM pre-segmentation with deferred fusion**: Adds `direction='r2l' | 'bi-am' | 'bi-gm'` to remove unidirectional scan bias.
8. **`0.9.4` bottom-up Grow-and-Prune minimum-entropy training**: Retires BNLM, growing from 256 raw bytes over ~12–15 full-document exact Viterbi rounds at $`1.5\times`$ with bit-exact multi-tier parity—beating `0.9.3` on all four axes.
9. **`1.0.0` unified any-order document-level LOO pruning & minimum-compression constraints (`Trainer(order=..., min_compression=...)`)**: Default `order=1` upgrades to a zero-dependency exact global document-level LOO closed form ($`\Phi_{\text{LOO}}`$) that automatically prunes single-document overfit pieces; higher orders reuse 1st-order growth and prune via a unified 2-round `any-gram` document-level LOO deletion loop (`anygram_prune`) to minimize higher-order $`\text{BPB-}n`$ / $`\text{BPB-}\infty`$, unifying fixed minimum compression with automatic vocabulary sizing and dual constraints (high-order results in Section 2.1).

Cross-version comparison on identical open slices (`ensure_unicode=True`, 32 threads; `0.9.1` and earlier use fixed `min_count=16/32`, `0.9.2`/`0.9.3` use `'auto'`, `0.9.4`/`1.0.0` use default `order=1`):

| Training Corpus (Settings) | Version | Actual Vocab | Train Time | ZH B/Tok↑ | EN B/Tok↑ | Code B/Tok↑ | Mixed B/Tok↑ | Bit/B↓ |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Open 96 MB** (50k) | `0.8.0` | 49,971 | 3.60 s | 4.330 | 4.193 | 4.742 | 4.410 | 3.0166 |
| | `0.8.1` | 49,970 | 3.77 s | 4.360 | 4.193 | 4.731 | 4.417 | 2.9923 |
| | `0.8.2` | 49,982 | 3.77 s | 4.398 | 4.225 | 4.820 | 4.467 | 2.9798 |
| | `0.8.3` | 50,000 | 3.14 s | 4.359 | 4.106 | 4.667 | 4.365 | 2.9629 |
| | `0.9.0` | 50,000 | 6.66 s | 4.512 | 4.493 | 4.897 | 4.627 | 2.7987 |
| | `0.9.1` | 50,000 | 8.39 s | 4.456 | 4.472 | 4.881 | 4.595 | 2.7493 |
| | `0.9.2` / `0.9.3` (L2R) | 50,000 | 4.89 s | 4.496 | 4.512 | 5.011 | 4.661 | 2.7530 |
| | `0.9.4` (MLE) | 50,000 | **3.12 s** | 4.555 | 4.826 | 5.264 | 4.864 | 2.7277 |
| | **`1.0.0` (`order=1`, $`\Phi_{\text{LOO}}`$)** | 49,995 | 3.96 s | **4.582** | **4.863** | **5.265** | **4.887** | **2.7197** |
| **Open 300 MB** (50k) | `0.8.0` | 49,931 | 10.22 s | 4.255 | 4.392 | 4.985 | 4.523 | 2.9646 |
| | `0.8.1` | 49,930 | 10.36 s | 4.285 | 4.391 | 4.980 | 4.532 | 2.9543 |
| | `0.8.2` | 49,947 | 8.20 s | 4.351 | 4.434 | 5.148 | 4.618 | 2.9311 |
| | `0.8.3` | 50,000 | 7.36 s | 4.404 | 4.280 | 4.922 | 4.519 | 2.8943 |
| | `0.9.0` | 50,000 | 16.05 s | 4.463 | 4.497 | 5.071 | 4.661 | 2.7657 |
| | `0.9.1` | 50,000 | 19.49 s | 4.471 | 4.486 | 5.018 | 4.645 | 2.7270 |
| | `0.9.2` / `0.9.3` (L2R) | 50,000 | 12.59 s | 4.496 | 4.492 | 5.030 | 4.659 | 2.7279 |
| | `0.9.4` (MLE) | 50,000 | **6.86 s** | 4.565 | 4.894 | **5.385** | 4.925 | 2.7074 |
| | **`1.0.0` (`order=1`, $`\Phi_{\text{LOO}}`$)** | 49,995 | 8.54 s | **4.572** | **4.908** | 5.384 | **4.932** | **2.7049** |
| **Open 900 MB** (100k) | `0.8.0` | 99,867 | 29.59 s | 4.894 | 4.664 | 5.389 | 4.964 | 2.8246 |
| | `0.8.1` | 99,870 | 30.32 s | 4.903 | 4.666 | 5.385 | 4.967 | 2.8179 |
| | `0.8.2` | 99,939 | 24.36 s | 4.962 | 4.681 | 5.479 | 5.019 | 2.8069 |
| | `0.8.3` | 100,000 | 22.45 s | 4.921 | 4.579 | 5.324 | 4.923 | 2.7904 |
| | `0.9.0` | 100,000 | 42.44 s | 5.016 | 5.095 | 5.694 | 5.251 | 2.6254 |
| | `0.9.1` | 100,000 | 55.19 s | 5.014 | 5.163 | 5.702 | 5.276 | 2.5634 |
| | `0.9.2` / `0.9.3` (L2R) | 100,000 | 39.99 s | 5.050 | 5.122 | 5.701 | 5.276 | 2.5615 |
| | `0.9.4` (MLE) | 100,000 | **24.27 s** | 5.140 | 5.528 | 6.057 | 5.550 | 2.5407 |
| | **`1.0.0` (`order=1`, $`\Phi_{\text{LOO}}`$)** | 99,999 | 28.91 s | **5.145** | **5.548** | **6.066** | **5.561** | **2.5386** |

</details>

<details>
<summary>6.2 Generational Baseline: BytePiece 0.6.3 vs 0.8.0 (C++ Rewrite)</summary>

Main and Tree show peak RSS; the last four columns report B/Tok.

Compared on identical open slices and hyperparameters (`order=6, max_piece_length=36, ensure_unicode=True`, `min_count=16` at 96/300 MB and `min_count=32` at 900 MB, 32-way parallelism):

| Corpus | Version | Vocab | Time | Main | Tree | ZH | EN | Code | Mix |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **96 MB** (50k) | `0.6.3` (legacy) | 49,972 | 75.38 s | 2,391 MB | 42,387 MB | 4.330 | 4.193 | 4.742 | 4.410 |
| | **`0.8.0` (C++ baseline)** | 49,971 | **3.60 s** | **890 MB** | **890 MB** | **4.330** | **4.193** | **4.742** | **4.410** |
| | **Improvement** | - | **20.9×** | **2.7×** | **47.6×** | Equal | Equal | Equal | Equal |
| **300 MB** (50k) | `0.6.3` (legacy) | 49,931 | 197.10 s | 3,243 MB | 88,489 MB | 4.255 | 4.392 | 4.985 | 4.523 |
| | **`0.8.0` (C++ baseline)** | 49,931 | **10.22 s** | **1,466 MB** | **1,466 MB** | **4.255** | **4.392** | **4.985** | **4.523** |
| | **Improvement** | - | **19.3×** | **2.2×** | **60.4×** | Equal | Equal | Equal | Equal |
| **900 MB** (100k) | `0.6.3` (legacy) | 99,867 | 585.18 s | 8,661 MB | 168,091 MB | 4.894 | 4.664 | 5.389 | 4.964 |
| | **`0.8.0` (C++ baseline)** | 99,867 | **29.59 s** | **3,441 MB** | **3,441 MB** | **4.894** | **4.664** | **5.389** | **4.964** |
| | **Improvement** | - | **19.8×** | **2.5×** | **48.8×** | Equal | Equal | Equal | Equal |

Tokenization & loading comparison on the 96 MB / 50k model:

| Metric | `0.6.3` (Aho-Corasick + Cython) | `0.8.0` (C++17 Double-Array Trie) | Improvement |
| :--- | ---: | ---: | ---: |
| ZH `1T` / ZH long docs (~51 KB) | 3.9 / 4.2 MB/s | **57.1 / 79.3 MB/s** | **14.6× / 18.9×** |
| EN / Code `1T` | 2.7 / 2.7 MB/s | **25.1 / 32.8 MB/s** | **9.3× / 12.1×** |
| 32-way `Batch` (ZH / EN / Code) | 58.2 / 59.7 / 50.0 MB/s (32-proc fork) | **306.2 / 206.4 / 306.4 MB/s** (32 threads) | **5.3× / 3.5× / 6.1×** |
| 32-thread zero-copy `Flat` (ZH / EN / Code) | Not supported | **649.3 / 346.0 / 657.0 MB/s** | **11.2× / 5.8× / 13.1×** |
| `.model` JSON / `.bpk` `mmap` load time | 141.28 ms / Not supported | **100.55 ms / 1.55 ms** | **1.4× / 91.1×** |
| Cross-engine parity & `pickle` | No `pickle` | **0 mismatches on 600 docs, native `pickle`** | - |

> `0.6.3` sharded Python dicts across 32 `multiprocessing` workers (**41.4 / 86.4 / 164.2 GiB** process-tree RSS across 96/300/900 MB); `0.8.0` switched to single-process shared-memory C++ threads (**0.87 / 1.43 / 3.36 GiB**). On 900 MB (100k), 1T ZH/EN/Code rose from `3.7 / 2.5 / 2.5` to `52.4 / 23.5 / 29.0 MB/s`, and `.bpk` (7.64 MB) loads in `3.07 ms` vs. `282.68 ms` for legacy JSON (**92.1× faster**).

</details>

<details>
<summary>6.3 Legacy BNLM Ablations Archive (0.9.0–0.9.3)</summary>

> **Note**: These three subsections archive ablations from the retired `0.9.0`–`0.9.3` BNLM pipeline for historical reference; the current `0.9.4+` / `1.0.0` zero-BNLM engine removes all of those hyperparameters while outperforming them across all four metrics.

#### Without boundary calibration (`0.9.0` vs `0.9.1`, `--no-boundary-calibration`)

| Mixed Corpus (Vocab, `min_count`) | Version | Train Time | Peak RSS | ZH / EN / Code B/Tok | Mixed B/Tok↑ | Mixed Bit/B↓ |
| :--- | :--- | ---: | ---: | :---: | ---: | ---: |
| **96 MB** (50k, 16) | `0.9.0` | 4.32 s | 949 MiB | 4.359 / 4.106 / 4.667 | 4.365 | 2.9629 |
| | **`0.9.1`** | 4.11 s | 948 MiB | 4.373 / 4.483 / 4.886 | **4.571 (+4.70%)** | **2.7867 (-5.95%)** |
| **300 MB** (50k, 16) | `0.9.0` | 9.19 s | 1,496 MiB | 4.404 / 4.280 / 4.922 | 4.519 | 2.8943 |
| | **`0.9.1`** | 10.40 s | 1,550 MiB | 4.413 / 4.548 / 5.052 | **4.655 (+3.02%)** | **2.7592 (-4.67%)** |
| **900 MB** (100k, 32) | `0.9.0` | 24.48 s | 3,746 MiB | 4.920 / 4.579 / 5.324 | 4.923 | 2.7904 |
| | **`0.9.1`** | 29.79 s | 3,765 MiB | 4.941 / 5.169 / 5.689 | **5.248 (+6.61%)** | **2.5963 (-6.96%)** |

300 MB single domains (50k, `min_count=16`; Code 3.65 GB, `min_count=32`): ZH synthetic `5.895/2.1119 → 6.552/1.9889`, EN web `4.671/2.6128 → 5.578/2.3096`, JA web `6.023/2.0665 → 6.541/1.9514`, RU web `6.319/1.9184 → 7.864/1.6699`, Math `4.343/2.8441 → 4.394/2.6856`, Code `5.702/2.2067 → 5.736/2.1134` (both metrics improve across all 9 settings).

#### Adaptive count threshold (`0.9.2`, `min_count='auto'`)

Parameter-free square-root law $`m = \mathrm{round}(\max(2, \sqrt{N_0/K}))`$ applied only to BNLM N-gram pruning (parentheses show $`m`$; 32 threads, held-out `Bit/B`):

| Corpus (Target Vocab) | Small-Threshold Baseline Bit/B↓* | Reference Grid Optimum Bit/B (`m`)* | **`auto` Bit/B↓ (auto $`m`$)** |
| :--- | ---: | ---: | ---: |
| Mixed 96 MB (50k) | 2.7986 | **2.7480** (24) | 2.7530 (44) |
| Mixed 96 MB (100k) | 2.6922 | **2.6197** (25, new) | 2.6219 (31) |
| Mixed 300 MB (50k) | 2.7551 | **2.7239** (24) | 2.7280 (77) |
| Mixed 300 MB (100k) | 2.6305 | **2.5823** (24) | 2.5878 (55) |
| Mixed 900 MB (50k) | 2.7412 | **2.7019** (128) | 2.7078 (134) |
| Mixed 900 MB (100k) | 2.5979 | 2.5574 (64) | **2.5615** (95) |
| ZH synthetic 300 MB (50k) | 1.9804 | 1.9590 (64) | **1.9568** (77) |
| EN web 300 MB (50k) | 2.2453 | **2.2173** (48) | 2.2247 (77) |
| JA web 300 MB (50k)† | 1.9480 | **1.9428** (32) | 1.9458 (77) |
| RU web 300 MB (50k)† | 1.5893 | **1.5709** (78, new) | **1.5709** (78) |
| Math 300 MB (50k)† | 2.6539 | **2.6448** (48) | 2.6478 (77) |
| Code 3.65 GB (50k) | 2.1016 | **2.0815** (270, new) | **2.0815** (270) |

*Except entries marked "new", the first two columns come from `0.9.1` wide-grid scans († starts at `m=4`). Mean regret across 14 exact runs (incl. 96/900 MB 200k: `2.5363 / 2.4456`) is just **0.040%**; on 10 GB, `auto=222` achieves `2.7264 / 2.5633 / 2.4881 / 2.4414` (34,409 MiB peak) vs. `m=2`'s `2.7398 / 2.5798 / 2.5070 / 2.4619`.*

#### Bidirectional pre-segmentation & deferred fusion (`0.9.3`, L2R / R2L / BI-AM / BI-GM)

| Mixed Corpus (Vocab) | `direction` | Train Time | Peak RSS | ZH / EN / Code B/Tok | Mixed B/Tok↑ | Mixed Bit/B↓ |
| :--- | :--- | ---: | ---: | :---: | ---: | ---: |
| **96 MB** (50k) | `'l2r'` (default) | **6.46 s** | 940 MiB | 4.496 / **4.512** / **5.011** | **4.661** | 2.7530 |
| | `'r2l'` | 6.63 s | **878 MiB** | 4.538 / 4.502 / 4.968 | 4.660 | 2.7434 (-0.35%) |
| | **`'bi-am'`** | 11.71 s | 944 MiB | 4.548 / 4.458 / 4.935 | 4.638 | **2.7369 (-0.58%)** |
| | **`'bi-gm'`** | 11.98 s | 919 MiB | **4.568** / 4.454 / 4.945 | **4.646** | **2.7501 (-0.11%)** |
| **300 MB** (50k) | `'l2r'` (default) | **15.55 s** | 1,459 MiB | 4.496 / **4.492** / **5.030** | **4.659** | 2.7279 |
| | `'r2l'` | 15.84 s | 1,474 MiB | 4.521 / 4.469 / 5.010 | 4.654 | 2.7198 (-0.30%) |
| | **`'bi-am'`** | 28.47 s | **1,427 MiB** | 4.540 / 4.428 / 4.993 | 4.641 | **2.7137 (-0.52%)** |
| | **`'bi-gm'`** | 28.94 s | 1,452 MiB | **4.569** / 4.429 / 4.978 | **4.647** | **2.7265 (-0.05%)** |
| **900 MB** (100k) | `'l2r'` (default) | **48.44 s** | **2,611 MiB** | 5.050 / **5.122** / **5.701** | **5.276** | 2.5615 |
| | `'r2l'` | 48.45 s | 2,610 MiB | 5.050 / 5.105 / 5.676 | 5.262 | 2.5596 (-0.07%) |
| | **`'bi-am'`** | 90.22 s | 2,920 MiB | 5.072 / 5.057 / 5.665 | 5.250 | **2.5534 (-0.32%)** |
| | **`'bi-gm'`** | 89.17 s | 2,904 MiB | **5.108** / 5.029 / 5.619 | 5.239 | 2.5721 (+0.41%) |

300 MB single domains (50k, L2R / BI-AM / BI-GM): ZH Cosmopedia `1.9568 / 1.9548 / 1.9579`, EN Web `2.2247 / 2.2283 / 2.2528`, JA Web `1.9457 / 1.9397 / 1.9500`, RU Web `1.5709 / 1.5633 / 1.5931`, Math `2.6478 / 2.6448 / 2.6671`. Deferred fusion cut 900 MB bidirectional peak RSS from 5,095 MiB (raw-pool merging) to **2,920 MiB**.

</details>

<details>
<summary>6.4 SentencePiece 0.1.99 vs 0.2.3 Evolution</summary>

Training time, peak memory, and single-thread ZH throughput across four scales **under default split flags**:

| Scale (Vocab) | Algorithm | `0.1.99` Train Time / Peak RSS | `0.2.3` Train Time / Peak RSS | `0.1.99` ZH 1T | `0.2.3` ZH 1T |
| :--- | :--- | :---: | :---: | ---: | ---: |
| **24 MB** (16k) | SP-Unigram | 19.41 s / 854 MB | 12.63 s / 523 MB | 10.4 MB/s | 35.5 MB/s |
| | SP-BPE (default) | 42.39 s / 658 MB | **1.63 s** / 516 MB | 7.6 MB/s | 23.4 MB/s |
| **96 MB** (50k) | SP-Unigram | 51.34 s / 3,142 MB | 60.99 s / 1,884 MB | 11.8 MB/s | 31.9 MB/s |
| | SP-BPE (default) | 625.31 s / 2,356 MB | **9.24 s** / 1,683 MB | 6.3 MB/s | 17.6 MB/s |
| | SP-BPE-Raw (no ws split) | Unsupported (`uint16_t` overflow crash) | **22.77 s** / 3,577 MB | - | 17.8 MB/s |
| **300 MB** (50k) | SP-Unigram | 139.63 s / 9,423 MB | 227.44 s / 5,675 MB | 11.7 MB/s | 32.0 MB/s |
| | SP-BPE (default) | Not run | **26.05 s** / 3,933 MB | - | 17.5 MB/s |
| | SP-BPE-Raw (no ws split) | Unsupported | **70.76 s** / 9,945 MB | - | 17.5 MB/s |
| **900 MB** (100k) | SP-Unigram | 394.41 s / 28,201 MB | 201.47 s / 10,035 MB | 9.8 MB/s | 26.1 MB/s |
| | SP-BPE (default) | Not run | **79.12 s** / 11,239 MB | - | 16.1 MB/s |
| | SP-BPE-Raw (no ws split) | Unsupported | **225.18 s** / 28,720 MB | - | 16.4 MB/s |

- `0.2.3` rewrote the BPE trainer (**68× faster** at 96 MB and lifting the 65,535-symbol sentence limit), sped up 900 MB Unigram **2×** while cutting peak RSS from 28.2 GB to **10.0 GB**, and boosted ZH inference ~**2.7×**; meanwhile `tokenizers 0.23.3` sped up BPE batch **2.5–4×** vs. `0.21.1` and `tiktoken 0.14.0` sped up 1T ~**2.8×** vs. `0.9.0`.

</details>

<details>
<summary>6.5 Early-Version Historical Archive (v0.2.0, from the Original Blog)</summary>

The figures below come from BytePiece's initial release (v0.2.0) on non-public corpora against contemporary SentencePiece, kept solely as a historical archive. For current performance, refer to the reproducible open-corpus results in Sections 2–4.

Small-scale comparison (100k WuDao docs, 50k vocab):

| | Train Time↓ | Peak Memory↓ | Compression↑ | Tokenization Speed↑ |
| :----: | :----: | :----: | :----: | :----: |
| SP-BPE | 55.3 min | 5.2 GB | 4.80 | 5.47 |
| SP-Unigram | 1.6 min | 2.5 GB | 4.73 | 7.84 |
| BytePiece | 6.5 min | 4.3 GB | 5.05 | 2.50 |

Large-scale comparison (13 GB ZH/EN mixed corpus, 100k vocab):

| | Train Time↓ | Peak Memory↓ | Compression (in-domain)↑ | Compression (out-of-domain)↑ | Tokenization Speed↑ |
| :----: | :----: | :----: | :----: | :----: | :----: |
| SP-BPE | 19.21 h | 97 GB | 4.52 | 4.46 | 1.27 |
| SP-Unigram | 2.02 h | 384 GB | 4.51 | 4.48 | 5.55 |
| BytePiece | 2.24 h | 51 GB | 5.39 | 4.51 | 1.92 |

See the [original blog post](https://kexue.fm/archives/9752#%E6%95%88%E6%9E%9C%E6%B5%8B%E8%AF%95) (in Chinese) for historical details.

</details>

## 7. Future work

- **Bounded-memory training at very large scales**: Optional disk-backed bucketing / approximate high-frequency pruning so training memory on tens-of-GB+ corpora no longer grows linearly with vocabulary and context size;
- **Incremental training & domain adaptation**: Low-cost adaptation of an existing vocabulary to new domain corpora (see [CHANGELOG_en.md](CHANGELOG_en.md) for release history).
