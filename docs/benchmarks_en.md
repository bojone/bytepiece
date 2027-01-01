[Home](../README_en.md) · [Guide](guide_en.md) · [Algorithm](algorithm_en.md) · [Implementation](implementation_en.md) · **Benchmarks** · [Models](../models/README_en.md) · [Changelog](CHANGELOG_en.md) · [Tests](../tests/README_en.md) &nbsp;|&nbsp; [中文](benchmarks.md)

# Benchmarks

**Are shorter token sequences easier to predict?** With 900 MB each for training and testing, BytePiece 1.0.2 produced the shortest sequences with unigram pruning. With any-gram 0.2.0, `6 + Cache` pruning gave the lowest BPB in both order-six columns. At unbounded order, `∞` pruning scored best without the evaluation cache and `∞ + Cache` with it.

[Across libraries: 900 + 900 MB](#21-higher-order-pruning) · [Scaling and cost](#22-training-time-memory-and-compression) · [Reproduction](#13-commands-and-baseline-settings) · [CSV by domain](assets/tokenizer_900m.csv) · [Archive](#historical-results-and-additional-experiments)

## 1. Benchmark setup

### 1.1 Metrics and comparisons

Suppose the held-out set contains $`L`$ UTF-8 bytes. Deterministic tokenization yields $`N`$ tokens, and a given model spends $`H`$ bits predicting that sequence. For mixed results, sum each quantity across domains before taking ratios.

- **B/Tok ↑** is $`L/N`$. Each token counts once, with no added `<bos>`, `<eos>` or other special tokens. For a fixed text, higher B/Tok means a shorter sequence.
- **BPB ↓** is $`H/L=(H/N)/(L/N)`$, or mean bits per token divided by B/Tok. Even a shorter sequence can cost more bits if its tokens are harder to predict. Some tables label this unit Bit/B. BPB measures prediction cost under the specified statistical model. Downstream neural model quality requires a separate evaluation.
- **MB/s ↑** measures millions of original bytes processed per second. The standard encoding benchmark warms up once and reports the best of three timed runs.

**How to read the tables.** Rows determine how to segment the text; columns determine how to predict the tokens. Read down a column to compare tokenizers, or across a row to compare contexts or cache settings. For each vocabulary we re-encode both splits, fit [any-gram](https://github.com/bojone/any-gram) once on the training sequences and query that model in six settings.

- **Base** uses global frequencies at order one, up to five preceding tokens at order six, and all matching suffixes at unbounded order. A fixed token limit can cover different numbers of bytes across tokenizers.
- **Cache** adds the document-prefix cache to the same base model. Even a unigram query can use frequencies in the current prefix. The cache updates after prediction and resets at each document boundary.
- **BPB-1, BPB-6 and BPB-∞** use `order=1`, `order=6` and `order='inf'`, respectively, with `loo=-1`. Only input tokens are scored, with no extra end-of-document prediction. The default training table in §2.2 separately reports **piece BPB** from the tokenizer itself.

### 1.2 Corpora and splits

Chinese Wikipedia, English Wikipedia and Python code each contribute about a third of the text. In each stream we reserve the first 8 MB, take 300 MB for training, then about 300 MB for testing. Each slice ends at a document boundary, using original UTF-8 bytes for the budget. We normalize to NFC before tokenization and count normalized bytes for the main comparison.

| Split | Documents | Bytes | Use |
| :--- | ---: | ---: | :--- |
| Training | 439,889 | 900,019,621 | Learn vocabularies and fit language models |
| Test | 338,385 | 900,037,370 | §2.1 Cross-library comparison |
| Reserved, deduplicated | 11,496 | 24,013,238 | §2.2 Vary training size on a fixed held-out set |

Training retains duplicates. We deduplicate test documents and check for exact matches after normalization. None occur in the training set, the reserved set or the [any-gram initialization tasks](https://github.com/bojone/any-gram/blob/main/docs/distinction_en.md#4-matched-corpus-results). The test and reserved slices come from different positions in the source streams. Compare methods within a table.

<details>
<summary>Sources, licenses and slicing order</summary>

All three sources allow downloads without signing in. The script reads each domain’s shards in order and takes disjoint slices by original UTF-8 byte count. Training uses a 1:1:1 byte budget across domains and shuffles documents with seed `42`.

| Domain | HuggingFace Dataset & Pinned Shards | License | Available Shard Text | Default Train Slice (32 MB/domain) | Heldout Eval Slice |
| :--- | :--- | :--- | ---: | ---: | ---: |
| Chinese | `wikimedia/wikipedia` (`20231101.zh/train-00002-of-00006.parquet`; automatically continues into `train-00001-of-00006.parquet` when exhausted) | CC BY-SA 3.0 / GFDL | 223.5 MB (624 MB joined) | 31,607 docs / 32.01 MB | 6,961 docs / 8.01 MB |
| English | `wikimedia/wikipedia` (`20231101.en/train-00028-of-00041.parquet`) | CC BY-SA 3.0 / GFDL | 316.1 MB | 13,276 docs / 32.15 MB | 3,685 docs / 8.00 MB |
| Code | `codeparrot/codeparrot-clean` (`file-000000000001.json.gz`, auto-generated files removed, permissive licenses only) | MIT / Apache-2.0 / BSD / ISC / MPL-2.0 | 594.3 MB | 3,035 files / 32.00 MB | 853 files / 8.00 MB |

The 900 MB test set continues into `20231101.en/train-00027-of-00041.parquet` for English and `file-000000000002.json.gz` for code. Within each domain, discard documents already in the reserved, training or test slices until at least 300 MB of test text remains.

</details>

### 1.3 Commands and baseline settings

The main comparison uses Python 3.12.2, NumPy 2.5.5, BytePiece 1.0.2 and any-gram 0.2.0, with 16 worker threads for training and evaluation.

**Upgrading from any-gram 0.1.3.** BytePiece 1.0.2 enables the document-prefix cache by default for higher-order pruning. Set `cache=False` to use the 0.2.0 base model. To reproduce the earlier experiments, pair `bytepiece==1.0.1` with `any-gram==0.1.3`. Unigram pruning uses the built-in scorer.

<details>
<summary>1 · Prepare 900 MB of training data and 900 MB of test data</summary>

Run from the BytePiece 1.0.2 repository root. The training command prepares `benchmarks/data/t300_e8`; every tokenizer uses its `train_mix.jsonl`. The standard script evaluates on the reserved set. Then run the Python block to build the separate `benchmarks/data/eval900` from the same streams.

```bash
pip install -e ".[high-order]" any-gram==0.2.0 pyarrow huggingface_hub requests psutil
pip install sentencepiece==0.2.3 tokenizers==0.23.3 tiktoken==0.14.0
python benchmarks/run_benchmark.py --train-mb 300 --eval-mb 8 --threads 16 \
    --vocab-size 64000 --libs bytepiece --out-dir benchmarks/results/900m-64k
```

```python
from pathlib import Path
from hashlib import sha256
import sys

sys.path.insert(0, 'benchmarks')
from run_benchmark import SOURCES, iter_source, take_bytes, write_jsonl

data = Path('benchmarks/data')
large = data / 'eval900'
large.mkdir(exist_ok=True)
for domain, extra in [('zh', []), ('en', ['20231101.en/train-00027-of-00041.parquet']),
                      ('code', ['file-000000000002.json.gz'])]:
    files = SOURCES[domain][1]
    files.extend(f for f in extra if f not in files)
    stream = iter_source(domain, data)
    seen = set()
    for budget in (8_000_000, 300_000_000):
        docs, _ = take_bytes(stream, budget)
        seen.update(sha256(s.encode()).digest() for s in docs)
    selected, total = [], 0
    for text in stream:
        raw = text.encode()
        key = sha256(raw).digest()
        if key in seen:
            continue
        seen.add(key)
        selected.append(text)
        total += len(raw)
        if total >= 300_000_000:
            break
    assert total >= 300_000_000
    write_jsonl(large / f'eval_{domain}.jsonl', selected)
```

</details>

<details>
<summary>2 · Train tokenizers and set splitting rules</summary>

**BytePiece.** All five tokenizers use the defaults `max_piece_length=36, ensure_unicode=True, isolate_digits=0`. A trailing `c` denotes cached pruning. For the two compression-floor runs, keep only the `order='inf'` configurations and replace `max_vocab_size=64000` with `min_compression=4.0`.

```python
from pathlib import Path
import sys
sys.path.insert(0, 'benchmarks')
from run_benchmark import JsonlCorpus
from bytepiece import Trainer

corpus = JsonlCorpus(Path('benchmarks/data/t300_e8/train_mix.jsonl'))
for name, order, cache in [('bp1', 1, False),
                           ('bp6', 6, False), ('bp6c', 6, True),
                           ('bpinf', 'inf', False), ('bpinfc', 'inf', True)]:
    trainer = Trainer(max_vocab_size=64000, order=order, cache=cache)
    trainer.train(corpus, workers=16, verbose=False).save(name + '.bpk')
```

**Other libraries.** See [`train_worker`](../benchmarks/run_benchmark.py) for the training options. Both SP and HF target 64,000 entries.

**SentencePiece (SP) 0.2.3** receives NFC-normalized training text with newlines preserved. All runs use `normalization_rule_name='identity'`, `byte_fallback=True`, `add_dummy_prefix=False`, `remove_extra_whitespaces=False` and `max_sentence_length=1 << 20`. Version 0.2.3 deprecates and ignores `train_extremely_large_corpus`. By default, the script compares two sets of splitting rules:

- Default: `sp_unigram_default`, `sp_bpe_default`, `sp_bpe_raw_default`.
- Tuned for compression: `sp_unigram`, `sp_bpe`, `sp_bpe_raw`. These set `split_by_unicode_script=False, split_by_number=False, allow_whitespace_only_pieces=True, max_sentencepiece_length=36, treat_whitespace_as_suffix=True` (ablations in §3.2).

In both groups, only Raw disables whitespace splitting (`split_by_whitespace=False`).

For this comparison, SP BPE trains on whole documents. To avoid EM underflow on long strings, SP Unigram trains on consecutive chunks of at most 2,048 bytes, ending at UTF-8 character boundaries. Chunking starts fresh in each document and preserves newlines. Only SP Unigram vocabulary learning uses these chunks. The standard script’s retry path also enforces a 32-line limit.

**Hugging Face (HF) `tokenizers 0.23.3`** uses `NFC` and `ByteLevel(add_prefix_space=False, use_regex=True)` with all 256 bytes in the alphabet. Both BPE and Unigram use the GPT-2 regex for pre-tokenization. BPE uses `min_frequency=16` and Unigram uses `unk_token='<pad>'`.

HF reserves `<pad>`, `<bos>` and `<eos>`. With `add_special_tokens=False` and the default `encode_special_tokens=False`, encoding inserts no special tokens and scores literal occurrences of those strings as their reserved IDs. Decoding uses `skip_special_tokens=False`. Tie breaking and parallel reductions can cause small variations across runs.

**tiktoken 0.14.0** uses `encode_ordinary` with the pretrained `o200k_base` vocabulary.

</details>

<details>
<summary>3 · Score with one evaluator and recompute the columns</summary>

**Evaluate BytePiece.** The commands below use the 900 MB test set. For §2.2, set `--eval-dir` to `benchmarks/data/t300_e8` and `--orders` to `1,3,6,inf`. At 96 and 300 MB, use `t32_e8` and `t100_e8`, respectively, for both tokenizer training and language model fitting. Evaluate only `bp1`, `bpinf` and `bpinfc` at those two scales.

```bash
for name in bp1 bp6 bp6c bpinf bpinfc; do
    python benchmarks/eval_high_order.py --model "$name.bpk" \
        --train benchmarks/data/t300_e8/train_mix.jsonl \
        --eval-dir benchmarks/data/eval900 --orders 1,6,inf --dedup-eval --threads 16 \
        --output "$name.json"
done
```

**Evaluate third-party tokenizers.** `--train-for-lm` learns each vocabulary from the same `train_mix.jsonl` and applies the per-document chunking described above to SP Unigram. `--reference` loads the resulting model and checks decoding document by document. `tiktoken_o200k` uses `o200k_base` directly and downloads the vocabulary on first use.

```bash
set -e
data=benchmarks/data
out=benchmarks/results/900m-64k
for name in sp_unigram_default sp_unigram sp_bpe_default sp_bpe \
            sp_bpe_raw_default sp_bpe_raw hf_bpe hf_unigram tiktoken_o200k; do
    if [ "$name" != tiktoken_o200k ]; then
        python benchmarks/run_benchmark.py --train-for-lm "$name" \
            --slice-dir "$data/t300_e8" --out-dir "$out" --vocab-size 64000 --threads 16
    fi
    python benchmarks/eval_high_order.py --reference "$name" --model-dir "$out" \
        --train "$data/t300_e8/train_mix.jsonl" --eval-dir "$data/eval900" \
        --orders 1,6,inf --dedup-eval --threads 16 --output "$out/$name.scores.json"
done
```

**One evaluator.** For every tokenizer, encode whole documents deterministically and verify that decoding each one recovers its NFC text. SP uses `▁` to mark spaces. Three test code files each contain one literal `▁`. Encode the spans on either side separately and emit the three byte-fallback IDs for that character (`E2 96 81`), retaining the original document boundary.

Pack the ID sequences into contiguous `uint32` arrays `(flat, lengths)`. Fit `AnyGram(n_threads=16).fit(train, vocab_size=V)` with the actual vocabulary size `V`. For each domain call `lm.bits(test, order=[1, 6, 'inf'], cache=flag, loo=-1)` with `flag` set to `False` and `True`. The following code recovers each column from the per-domain bit totals in the [CSV](assets/tokenizer_900m.csv).

```python
import csv
from math import isclose
from pathlib import Path

with Path('docs/assets/tokenizer_900m.csv').open(encoding='utf-8') as f:
    rows = list(csv.DictReader(f))
for mix in (r for r in rows if r['domain'] == 'mix'):
    name = mix['tokenizer']
    parts = [r for r in rows if r['tokenizer'] == name and r['domain'] != 'mix']
    size = sum(int(r['eval_bytes']) for r in parts)
    count = sum(int(r['eval_tokens']) for r in parts)
    assert size == 900_037_370 and count == int(mix['eval_tokens'])
    scores = []
    for mode in ('base', 'cache'):
        for order in ('1', '6', 'inf'):
            bits = sum(float(r[f'{mode}_bits_{order}']) for r in parts)
            assert isclose(bits / size, float(mix[f'{mode}_bpb_{order}']), rel_tol=1e-12)
            scores.append(f'{bits / size:.6f}')
    print(name, f'{size / count:.4f}', *scores)
```

`model_sha256` identifies each trained tokenizer file. The pretrained reference uses a library version and encoding name. For text hashes, feed SHA-256 each document’s NFC UTF-8 byte count as an unsigned 8-byte little-endian integer followed by its bytes, in order. Test hashes are listed per domain.

</details>

## 2. Training and tokenization results

### 2.1 Higher-order pruning

#### Across libraries: 900 MB for training, 900 MB for testing

We train **13 tokenizers on the same documents**. BytePiece has a vocabulary cap of 64,000; SentencePiece (SP) and Hugging Face (HF) target 64,000. The table reports actual sizes. SP Raw disables whitespace splitting. Tuned SP uses the five compression settings in §1.3.

**Rows specify pruning; columns specify evaluation.** BytePiece grows the vocabulary using unigram gains, then prunes at order one (`1`), order six (`6`) or unbounded order (`∞`). A row marked `+ Cache` uses the cache during pruning. For example, in the `6 + Cache` row, `Base ∞` evaluates the resulting vocabulary with an unbounded model without the cache. Bold marks the highest B/Tok and the lowest BPB in each column. Differences below use unrounded values.

| Tokenizer · pruning | Vocab | B/Tok ↑ | Base 1 | Base 6 | Base ∞ | Cache 1 | Cache 6 | Cache ∞ |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| BytePiece · 1 | 63,999 | **4.9849** | **2.734582** | 1.712635 | 1.704286 | **2.256868** | 1.344051 | 1.331083 |
| BytePiece · 6 | 25,429 | 3.2568 | 3.290226 | 1.638958 | 1.607702 | 2.715918 | 1.287248 | 1.253873 |
| BytePiece · 6 + Cache | 39,470 | 3.6262 | 3.070843 | **1.638502** | 1.613386 | 2.520299 | **1.278775** | 1.250708 |
| BytePiece · ∞ | 15,835 | 2.5886 | 3.673636 | 1.667660 | **1.596769** | 3.075900 | 1.311852 | 1.249228 |
| BytePiece · ∞ + Cache | 30,204 | 3.1481 | 3.269227 | 1.649887 | 1.603518 | 2.706362 | 1.289192 | **1.244630** |
| SP Unigram | 64,000 | 3.2920 | 3.117194 | 1.710283 | 1.647877 | 2.557915 | 1.348268 | 1.285935 |
| SP Unigram · Tuned | 64,000 | 4.5185 | 2.888098 | 1.693412 | 1.679119 | 2.379814 | 1.329721 | 1.311074 |
| SP BPE | 64,000 | 3.4189 | 3.202452 | 1.712416 | 1.653357 | 2.616329 | 1.353819 | 1.294358 |
| SP BPE · Tuned | 64,000 | 4.5407 | 2.979175 | 1.701316 | 1.687621 | 2.468662 | 1.345156 | 1.327116 |
| SP BPE Raw | 64,000 | 4.1841 | 3.071585 | 1.701854 | 1.679308 | 2.537632 | 1.344082 | 1.318242 |
| SP BPE Raw · Tuned | 64,000 | 4.9673 | 2.871211 | 1.725991 | 1.717869 | 2.391243 | 1.366387 | 1.354337 |
| HF BPE | 64,000 | 3.9387 | 3.074500 | 1.673108 | 1.646562 | 2.529344 | 1.309477 | 1.280712 |
| HF Unigram | 64,000 | 3.0841 | 3.380857 | 1.696035 | 1.639310 | 2.841007 | 1.331382 | 1.278979 |

**Order-six prediction.** Switching from `6` to `6 + Cache` pruning changed the vocabulary size from 25,429 to 39,470. The test token count fell by 10.19%. Base 6 fell by 0.000456 and Cache 6 fell by 0.008474.

**Switching from unbounded to order-six pruning.**

- Cache off for both pruning and evaluation: Base 6 fell by 0.028702 and Base ∞ rose by 0.010933.
- Cache on for both pruning and evaluation: Cache 6 fell by 0.010418 and Cache ∞ rose by 0.006078.

**Unbounded pruning and prediction.** Compared with base pruning, cached pruning yields 17.77% fewer test tokens, raises base BPB by 0.006750 and lowers cached BPB by 0.004599. HF Unigram has the lowest BPB-∞ in both settings among the third-party tokenizers trained here. Relative to it, BytePiece with base pruning scores 2.60% lower in Base ∞, and BytePiece with cached pruning scores 2.69% lower in Cache ∞.

**By domain.** In both order-six columns, `∞ + Cache` scores best on Chinese and `6 + Cache` on English and code. For Cache ∞ on code, `∞` scores lowest (0.675069). The [per-domain CSV](assets/tokenizer_900m.csv) gives BPB and bit totals for all three orders.

<details>
<summary>BPB-6 by domain: Chinese, English and code</summary>

| Tokenizer · pruning | Base · ZH | Base · EN | Base · Code | Cache · ZH | Cache · EN | Cache · Code |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| BytePiece · 1 | 2.106394 | 1.722845 | 1.308705 | 1.743845 | 1.503881 | 0.784482 |
| BytePiece · 6 | 2.022769 | 1.622992 | 1.271150 | 1.689851 | 1.402495 | 0.769451 |
| BytePiece · 6 + Cache | 2.023429 | **1.622070** | **1.270045** | 1.680044 | **1.397955** | **0.758377** |
| BytePiece · ∞ | 2.020753 | 1.637580 | 1.344678 | 1.700215 | 1.412874 | 0.822516 |
| BytePiece · ∞ + Cache | **2.016880** | 1.627867 | 1.304950 | **1.679516** | 1.399303 | 0.788808 |
| SP Unigram | 2.070071 | 1.648353 | 1.412454 | 1.721887 | 1.420690 | 0.902272 |
| SP Unigram · Tuned | 2.100751 | 1.678385 | 1.301139 | 1.749821 | 1.454820 | 0.784575 |
| SP BPE | 2.079586 | 1.649048 | 1.408645 | 1.734017 | 1.424792 | 0.902695 |
| SP BPE · Tuned | 2.105809 | 1.691294 | 1.306885 | 1.763566 | 1.473155 | 0.798800 |
| SP BPE Raw | 2.089657 | 1.690344 | 1.325599 | 1.736109 | 1.474671 | 0.821518 |
| SP BPE Raw · Tuned | 2.115917 | 1.739677 | 1.322419 | 1.767200 | 1.525065 | 0.806954 |
| HF BPE | 2.074513 | 1.644639 | 1.300208 | 1.727725 | 1.417028 | 0.783731 |
| HF Unigram | 2.061982 | 1.660626 | 1.365531 | 1.722083 | 1.437978 | 0.834133 |

</details>

<details>
<summary>BPB-∞ by domain: Chinese, English and code</summary>

| Tokenizer · pruning | Base · ZH | Base · EN | Base · Code | Cache · ZH | Cache · EN | Cache · Code |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| BytePiece · 1 | 2.105568 | 1.722236 | 1.285095 | 1.742630 | 1.503091 | 0.747587 |
| BytePiece · 6 | 2.016489 | 1.611467 | 1.195191 | 1.683791 | 1.392044 | 0.685841 |
| BytePiece · 6 + Cache | 2.019644 | 1.614626 | 1.205928 | 1.676576 | 1.391036 | 0.684567 |
| BytePiece · ∞ | **2.007344** | **1.602661** | **1.180343** | 1.688604 | 1.384070 | **0.675069** |
| BytePiece · ∞ + Cache | 2.011459 | 1.609570 | 1.189568 | **1.674594** | **1.383918** | 0.675434 |
| SP Unigram | 2.068192 | 1.644607 | 1.230874 | 1.719669 | 1.417068 | 0.721125 |
| SP Unigram · Tuned | 2.099887 | 1.676898 | 1.260614 | 1.748567 | 1.453119 | 0.731593 |
| SP BPE | 2.078073 | 1.646177 | 1.235862 | 1.732088 | 1.421951 | 0.729091 |
| SP BPE · Tuned | 2.104755 | 1.689933 | 1.268216 | 1.762210 | 1.471602 | 0.747593 |
| SP BPE Raw | 2.088473 | 1.688715 | 1.260779 | 1.734148 | 1.472906 | 0.747727 |
| SP BPE Raw · Tuned | 2.115144 | 1.739172 | 1.299334 | 1.766139 | 1.524407 | 0.772523 |
| HF BPE | 2.072571 | 1.641169 | 1.225988 | 1.725398 | 1.413609 | 0.703187 |
| HF Unigram | 2.059996 | 1.643027 | 1.214950 | 1.718669 | 1.422351 | 0.695974 |

</details>

<details>
<summary>Pretrained reference: tiktoken 0.14.0</summary>

`o200k_base` uses a pretrained vocabulary and `encode_ordinary`. Only any-gram is fitted on this 900 MB training set. The test set and scoring protocol match the main table.

| Tokenizer · pruning | Vocab | B/Tok ↑ | Base 1 | Base 6 | Base ∞ | Cache 1 | Cache 6 | Cache ∞ |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| tiktoken · `o200k_base` | 200,019 | 3.7728 | 3.265377 | 1.675958 | 1.652625 | 2.669226 | 1.313852 | 1.287597 |

</details>

#### Minimum training compression only

On the same 900 + 900 MB split, `Trainer(min_compression=4.0, order='inf', cache=...)` lets training determine the vocabulary size. Here `C` is a lower bound on training B/Tok. We report these runs separately because the constraint differs.

| Tokenizer · pruning | Vocab | B/Tok ↑ | Base 1 | Base 6 | Base ∞ | Cache 1 | Cache 6 | Cache ∞ |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| BytePiece · ∞, C = 4 | 34,238 | 3.8655 | 3.019231 | 1.641962 | 1.620472 | 2.476296 | 1.287022 | 1.261579 |
| BytePiece · ∞ + Cache, C = 4 | 36,827 | 3.8790 | 3.003395 | 1.645714 | 1.624331 | 2.467794 | 1.284250 | 1.258903 |

Training B/Tok reaches 4.0454 with base pruning and 4.0484 with cached pruning. Both meet the floor. Piece frequencies can change on new text, so test B/Tok can fall below four. Relative to `∞ + Cache` in the main table, switching to the compression floor reduces the test token count by a further 18.84% and lowers Cache 6 by 0.004942, but raises Cache ∞ by 0.014274.

<details>
<summary>Stopping with a compression floor</summary>

**When does Grow stop?** With only a compression floor specified, once the target is met, Grow monitors the LOO cost of the corresponding base model at unbounded order, even when Prune uses the cache. Let $`M`$ be the vocabulary size at the start of the round in which the cost first rises. The export threshold is $`\min(\lceil 2.25 M\rceil,2^{20}-1)`$. This allows about two rounds at full growth. Fewer candidates can mean more rounds, or an early stop if candidates run out.

</details>

### 2.2 Training time, memory, and compression

#### Vary training size on a fixed 24 MB held-out set

All three training sizes use the same held-out documents and a vocabulary cap of 64,000. Both BPB columns use unbounded evaluation. The five 900 MB tokenizer files have the same SHA-256 digests as in §2.1. On this held-out set, the Cache ∞ score for `∞ + Cache` changes from 1.244630 to 1.166264.

**Corpora.** The three training sets use 32, 100 and 300 MB of whole documents per domain. After NFC normalization, they contain 47,918, 172,439 and 439,889 documents totaling 96,151,981, 300,005,400 and 900,019,621 bytes, respectively. Duplicates within each training set are retained.

All three share a held-out set. Comparing whole documents after normalization found no matches between the held-out set and any training set. Removing three duplicate English documents left 11,496 documents and 24,013,238 bytes for evaluation.

Each training run used 16 workers on an Intel Xeon Platinum 8575C. The four higher-order runs at 900 MB ran in two parallel streams on disjoint sets of physical cores. Timing covers JSONL input, normalization, Grow and Prune. Peak memory is the process high-water RSS when `train()` returned. Compilation, saving and evaluation are timed separately. Bold marks the lowest BPB in each column at each training size.

| Training set | Pruning | Vocab | Time (s) | Peak (GiB) | Held-out B/Tok | Base ∞ | Cache ∞ |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| 96 MB | 1 | 63,999 | 4.34 | 0.53 | 5.0914 | 2.016961 | 1.518093 |
| 96 MB | ∞ | 18,356 | 14.20 | 1.07 | 2.1694 | **1.828983** | 1.376786 |
| 96 MB | ∞ + Cache | 26,462 | 15.84 | 1.06 | 2.7653 | 1.839128 | **1.370220** |
| 300 MB | 1 | 64,000 | 11.34 | 0.92 | 5.1540 | 1.799595 | 1.390590 |
| 300 MB | ∞ | 15,157 | 45.36 | 2.84 | 2.3696 | **1.653622** | 1.280166 |
| 300 MB | ∞ + Cache | 27,173 | 49.15 | 2.57 | 2.9755 | 1.662557 | **1.274630** |
| 900 MB | 1 | 63,999 | 32.11 | 1.83 | 5.1724 | 1.571255 | 1.253233 |
| 900 MB | 6 | 25,429 | 171.69 | 7.71 | 3.3207 | 1.477640 | 1.175412 |
| 900 MB | 6 + Cache | 39,470 | 205.86 | 6.99 | 3.6731 | 1.484036 | 1.172042 |
| 900 MB | ∞ | 15,835 | 152.76 | 8.32 | 2.5944 | **1.467771** | 1.170006 |
| 900 MB | ∞ + Cache | 30,204 | 165.42 | 7.29 | 3.1407 | 1.474282 | **1.166264** |

With 900 MB of training data, `∞` scores best in Base ∞ and `∞ + Cache` in Cache ∞. Between the two order-six pruning runs, Cache ∞ fell by 0.003370 when pruning used the cache. The [per-vocabulary CSV](assets/pruning_comparison.csv) gives BPB by order and domain, timings and file digests.

<details>
<summary>900 MB: split scoring by round and the compression constraint</summary>

All four higher-order runs scored 96,890 split rules in round one. Each run then re-encoded the corpus with its remaining vocabulary, changing the candidate count for round two. The table below reports split scoring alone. These runs timed fitting and scoring separately. The training times above include fitting, re-encoding and piece selection. The current `ag_bp_splits_v1` callback fits and scores in one call, so its full duration is not directly comparable to the times below.

| Pruning | Round 1 candidates | Round 1 (s) | Round 2 candidates | Round 2 (s) |
| :--- | ---: | ---: | ---: | ---: |
| 6 | 96,890 | 30.41 | 30,940 | 80.60 |
| 6 + Cache | 96,890 | 48.07 | 45,563 | 98.94 |
| ∞ | 96,890 | 24.52 | 26,008 | 64.53 |
| ∞ + Cache | 96,890 | 35.91 | 39,848 | 68.22 |

**Unbounded pruning: effect of the cache.** Compared with 0.2.0 base pruning, cached pruning retained more pieces and reduced held-out token counts by **21.55%, 20.36% and 17.39%** on 96, 300 and 900 MB, respectively. Differences computed from unrounded BPB scores were as follows:

- Cached evaluator: BPB fell by 0.006566, 0.005537 and 0.003742.
- Base evaluator: BPB rose by 0.010145, 0.008935 and 0.006511.

On code alone at 900 MB, `∞` gives the lowest Cache ∞ (0.674849).

With `min_compression=4.0` as the only constraint, both runs scored 64,310 rules in round one and 43,948 and 45,971 rules, respectively, in round two. The two runs trained concurrently, each using 16 workers pinned to disjoint sets of physical cores. Training costs and results on the 24 MB held-out set follow.

| Pruning | Vocab | Time (s) | Train B/Tok | Held-out B/Tok | Base ∞ | Cache ∞ |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| ∞ | 34,238 | 148.29 | 4.0454 | 3.9705 | 1.492434 | 1.185055 |
| ∞ + Cache | 36,827 | 176.49 | 4.0484 | 3.9568 | 1.494261 | 1.181169 |

</details>

#### BytePiece 1.0.2: default unigram pruning

Run `python benchmarks/run_benchmark.py --libs bytepiece --threads 32 --vocab-size 50000` with `--train-mb` set to 32, 100 and 300 in turn. Timing includes training and saving. The last column gives single-thread encoding throughput for Chinese, English and code, in that order.

**This table uses unigram piece BPB.** The script scores each full 8 MB held-out slice with the tokenizer’s own piece scores, keeps duplicate documents and divides by the original UTF-8 byte count. The evaluator, deduplication policy, vocabulary cap and thread count all differ from the preceding scaling experiment.

| Training set | Vocab | Time (s) | Peak (MiB) | Mixed B/Tok | Piece BPB | Encoding (MB/s) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| 96 MB | 49,995 | 4.32 | 646.8 | 4.887 | 2.7197 | 48.1 / 23.6 / 30.2 |
| 300 MB | 49,995 | 8.68 | 1,040.6 | 4.932 | 2.7049 | 53.1 / 24.6 / 32.7 |
| 900 MB | 49,995 | 20.47 | 1,985.4 | 4.948 | 2.7003 | 54.9 / 25.0 / 32.9 |

Across the three scales, the vocabulary stayed at 49,995 entries. From 96 MB to 900 MB, mixed B/Tok rose from 4.887 to 4.948 and piece BPB fell from 2.7197 to 2.7003. Training and saving took 4.32 and 20.47 s, respectively, with peak RSS rising from 646.8 to 1,985.4 MiB.

## Historical results and additional experiments

Each entry retains its original tokenizer, evaluator and data split. Section numbers are preserved for earlier references.

<details>
<summary>§2.1 · BytePiece 1.0.1 → 1.0.2: pruning and evaluator versions</summary>

#### Vocabulary cap of 64,000

**The cap is fixed; the actual vocabulary size can vary.** Each scale has four tokenizers. **Unigram** uses the BytePiece 1.0.2 default, `order=1`. The other three use `order='inf'`: Grow still ranks merges by unigram gain, while Prune uses any-gram to estimate split costs. Higher-order pruning allows up to two scoring rounds, and these runs used both. See [Algorithm §3.4](algorithm_en.md#34-higher-order-prune-the-cost-of-a-split-in-context).

- **0.1.3 Base**: BytePiece 1.0.1 with any-gram 0.1.3.
- **0.2.0 Base**: BytePiece 1.0.2 with any-gram 0.2.0 and `cache=False`.
- **0.2.0 + Cache**: the same versions with the default document-prefix cache (`cache=True`).

**Corpora.** The three training sets use 32, 100 and 300 MB of whole documents per domain. After NFC normalization, they contain 47,918, 172,439 and 439,889 documents totaling 96,151,981, 300,005,400 and 900,019,621 bytes, respectively. Duplicates within each training set are retained.

All three share a held-out set. Comparing whole documents after normalization found no matches between the held-out set and any training set. Removing three duplicate English documents left 11,496 documents and 24,013,238 bytes for evaluation.

**Training resources.** The runs used Linux x86-64, Python 3.12.2, NumPy 2.5.5 and 16 workers. This section compares 12 runs with a vocabulary cap and three with a compression target. Section 2.2 also reports two order-six runs. Each time covers one run, including JSONL input, normalization, Grow and Prune. Initial compilation, saving and evaluation ran separately. Peak memory is the process’s maximum RSS in GiB recorded when `train()` returned.

**Cross-evaluation.** Each tokenizer re-encodes the training and held-out sets. Both versions of any-gram fit the training sequences using the actual vocabulary size and predict the held-out set using all training counts (`loo=-1`). The last three columns give mixed BPB at unbounded order (BPB-∞) for the 0.1.3 base, the 0.2.0 base and 0.2.0 with the document-prefix cache. Bold marks the minimum per scoring column at each scale.

- **Read down a column to compare pruning methods.** Fix the corpus size and evaluator. Compare the two 0.2.0 rows to isolate the cache setting during pruning. Comparisons with 0.1.3 also change both software versions.
- **Read across a row to compare evaluators.** The last two columns hold the tokenizer fixed and toggle the cache at evaluation time. Training uses leave-one-document-out (LOO) statistics to select pieces. Held-out scoring disables LOO.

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
| 900 MB | 0.2.0 Base | 15,835 | 152.76 | 8.32 | 2.5944 | **1.473614** | **1.467771** | 1.170006 |
| 900 MB | 0.2.0 + Cache | 30,204 | 165.42 | 7.29 | 3.1407 | 1.478854 | 1.474282 | **1.166264** |

![Bits saved per 1,000 bytes relative to 0.1.3 base pruning, evaluated without the cache on the left and with it on the right](assets/pruning_comparison.svg)

**Reading the chart.** Within each evaluation column, subtract the BPB of the tokenizer being compared from that of the 0.1.3 base-pruned tokenizer and multiply by 1,000. Positive values are bits saved per 1,000 bytes. On the right at 900 MB, the three higher-order rows score 1.169013, 1.170006 and 1.166264 BPB, giving savings of 0, −0.99 and +2.75 bits per 1,000 bytes.

**Trade-offs when pruning with the cache.** Compared with 0.2.0 base pruning, cached pruning retained more pieces and reduced held-out token counts by **21.55%, 20.36% and 17.39%** on 96, 300 and 900 MB, respectively. Differences computed from unrounded BPB scores were as follows:

- Cached evaluator: BPB fell by 0.006566, 0.005537 and 0.003742.
- Base evaluator: BPB rose by 0.010145, 0.008935 and 0.006511.

On 900 MB, base and cached pruning took 152.76 and 165.42 s and peaked at 8.32 and 7.29 GiB, respectively.

**Results by domain.** On 900 MB, cached pruning had the lowest mixed BPB with the cache enabled at evaluation. On code alone, 0.2.0 base pruning scored 0.674849, slightly below the 0.674874 for cached pruning. The CSV below gives the scores for each domain.

**Same corpus, different tokenizers.** The [any-gram benchmarks, §3](https://github.com/bojone/any-gram/blob/main/docs/benchmarks_en.md#3-held-out-scoring) vary the amount of language model training data while using a fixed 29,814-entry vocabulary trained by BytePiece 1.0.1.

At 900 MB, that vocabulary scores **1.165945** cached BPB-∞. The **1.166264** here uses the 30,204-entry vocabulary from BytePiece 1.0.2 with cached pruning. The two models predict different token sequences on the same held-out text.

**Split scoring time on 900 MB.** With a cap of 64,000, all three higher-order runs start with the same token stream and candidates. The pieces retained in round one determine the inputs to round two, so changes in the token stream also affect timing. The table reports only the split scoring times recorded for each version. Those measurements timed fitting, re-tokenization and vocabulary selection separately. The current `ag_bp_splits_v1` callback also includes fitting.

| Pruning | Round 1 candidates | Round 1 (s) | Round 2 candidates | Round 2 (s) |
| :--- | ---: | ---: | ---: | ---: |
| 0.1.3 Base | 96,890 | 22.35 | 39,316 | 44.33 |
| 0.2.0 Base | 96,890 | 24.52 | 26,008 | 64.53 |
| 0.2.0 + Cache | 96,890 | 35.91 | 39,848 | 68.22 |

#### Minimum training compression only

On 900 MB, `Trainer(min_compression=4.0, order='inf')` sets a floor on training B/Tok and lets training determine the vocabulary size. All three runs scored 64,310 split rules in the first round. The last three columns use the same BPB-∞ evaluators as above.

**When does Grow stop?** Once the target is met, Grow monitors the LOO cost of the corresponding base model at unbounded order, even when Prune uses the cache. Let $`M`$ be the vocabulary size at the start of the round in which the cost first rises. The export threshold is $`\min(\lceil 2.25 M\rceil,2^{20}-1)`$. This allows about two rounds at full growth. Fewer candidates can mean more rounds, or an early stop if candidates run out.

| Pruning | Vocab | Time (s) | Train B/Tok | Held-out B/Tok | 0.1.3 | 0.2.0 | 0.2.0 + Cache |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.1.3 Base | 35,467 | 138.21 | 4.0481 | 3.9654 | 1.497010 | 1.492809 | 1.185800 |
| 0.2.0 Base | 34,238 | 148.29 | 4.0454 | 3.9705 | **1.496846** | **1.492434** | 1.185055 |
| 0.2.0 + Cache | 36,827 | 176.49 | 4.0484 | 3.9568 | 1.498279 | 1.494261 | **1.181169** |

Re-encoding the training set with each exported vocabulary confirmed that all three met the 4.0 B/Tok target. The default cached run yielded 36,827 entries and 4.0484 training B/Tok versus 3.9568 held-out B/Tok. The floor applies only to the training set; the frequencies of the pieces can change in new documents.

- **Unigram control:** use `Trainer(max_vocab_size=64000)`.
- **Earlier pruning method:** install `bytepiece==1.0.1` and `any-gram==0.1.3` in a separate environment and train with `Trainer(max_vocab_size=64000, order='inf')`. Score all `.bpk` files in the 0.2.0 environment above. The `inf` entries in `bpb` and `bpb_cache` in the JSON output correspond to the last two columns.
- **Earlier evaluator:** for each tokenizer, fit the training sequences with `AnyGram(order='inf').fit(train, vocab_size=tok.vocab_size, compact=False)` in the 0.1.3 environment. Call `score(docs, order='inf', loo=-1)` on the deduplicated held-out sequences for each domain. Sum the first return value (bits) across domains and divide by total held-out bytes.

The [per-vocabulary CSV](assets/pruning_comparison.csv) records settings, times, peak memory, candidate counts, `.bpk` SHA-256 digests, training and held-out token counts, BPB at orders 1, 3, 6 and ∞ with each evaluator, and BPB at unbounded order by domain for all 17 runs.

- `prune_cache` is a training option. The prefixes `ag013`, `ag020` and `ag020_cache` identify evaluators.
- `round1_delta_s` and `round2_delta_s` give split scoring times for the two rounds, excluding fitting. Both fields are empty for unigram pruning.
- `eval_bytes / eval_tokens` gives held-out B/Tok.

</details>

<details>
<summary>§2.1 · BytePiece 1.0.0 by order, library and compression target</summary>

**Historical protocol.** These runs used BytePiece 1.0.0 with any-gram 0.1.3 in isolated training processes. Both the 300 MB and 900 MB runs used a **900 MB held-out set** (300 MB per domain). The 10 GB run held out 24 MB. The `order` columns give the pruning order, while BPB-n rows give the order used for evaluation by any-gram. `32T` and `64T` denote 32 and 64 threads.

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

Relative to `order=1`, pruning at unbounded order reduced mixed BPB-∞ by **5.04%, 5.81% and 3.22%** on 300 MB, 900 MB and 10 GB, respectively. BPB-1 and BPB-3 rose at all three scales, and the sequences grew longer. The language model index required extra memory. Training at order 6 or unbounded order took 3.3–3.5 times as long as unigram training in the two smaller runs and 4.2–4.6 times as long on 10 GB.

<details>
<summary>30 GB WuDao · Chinese scaling check</summary>

With a 50k cap, `order=1` took 367.4 s and peaked at 6.25 GB. Pruning at unbounded order yielded 41,505 pieces and lowered BPB-∞ from 1.2860 with unigram pruning to 1.2650 (a 1.63% reduction).

</details>

#### Across libraries: 900 MB, 64k cap

For each tokenizer, any-gram was fitted on the same 900 MB training corpus and scored on the same 900 MB held-out set. The tokenizers also used this training corpus, except for the pretrained tiktoken reference (about 200k entries). Each line connects one configuration’s BPB-1 and BPB-∞ ranks. Lower BPB ranks higher.

![BPB-1 and BPB-∞ ranks for 13 configurations](assets/bpb_rank_inversion.svg)

The BytePiece labels give the pruning order. `C = 4` adds a floor of 4 training B/Tok. The first four rows have 63,999, 38,776, 29,188 and about 45,000 entries, respectively. SP means SentencePiece; Raw disables whitespace splitting. HF uses the GPT-2 regex for pre-tokenization.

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

The figures below give relative reductions from unigram pruning to pruning at unbounded order, in the order mixed BPB-6, mixed BPB-∞ and code BPB-∞:

- Trained on 300 MB with a 32k cap, transferred to a disjoint 900 MB corpus: 2.33%, 3.41% and 4.64%.
- Trained on 900 MB with a 64k cap, transferred in the opposite direction to 300 MB: 4.60%, 4.94% and 6.13%.

</details>

#### Minimum training compression only

These runs set `min_compression=C` and omit `max_vocab_size`. At 900 MB and C = 4, unigram pruning retained 920,902 entries and pruning at unbounded order retained 35,467. The same floor on training B/Tok allows different vocabulary sizes, and held-out B/Tok can fall below the floor.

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

In this 300 MB experiment, the order-6 evaluator gave a slightly lower BPB-6 to pruning at unbounded order (1.8265) than to pruning at order 6 (1.8278).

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

Points farther right have shorter sequences; points lower down have lower prediction cost at unbounded order. The dashed line connects the eight **nondominated points** among the 15 shown. For each such point, no other plotted configuration matches or improves both metrics while strictly improving at least one. The line is a visual guide; only the points are measurements. The uncapped unigram run with C = 4 (7.116 B/Tok, 1.8348 BPB-∞) falls outside the plot.

Consider the two almost overlapping points for `order='inf'`, C = 4. With a 64k cap the result is 3.875 B/Tok and 1.6235 BPB-∞; without a cap it is 3.878 B/Tok and 1.6257 BPB-∞. The two settings use different export thresholds in Grow. The capped run has a slightly lower prediction cost; the uncapped run produces slightly shorter sequences.

</details>

<details>
<summary>§2.2 · Training time, memory and compression (1.0.0)</summary>

#### Historical comparison: BytePiece 1.0.0 and other libraries

The following results and §§2.3–2.4 cover BytePiece 1.0.0 and the libraries evaluated alongside it. The first two columns of the chart show training time and peak memory on 96 MB. The last column gives single-thread Chinese encoding throughput for those models.

![BytePiece 1.0.0 Training Efficiency and Encoding Throughput](assets/performance_overview.svg)

Within each group, tokenizers trained from scratch share the training corpus and vocabulary target. The tiktoken row is a pretrained reference. The runs use a 24 MB held-out set and 32 threads (64 for 10 GB). ZH, EN, Code and Mix report B/Tok; the last column reports unigram piece BPB. The default SP Unigram row at 900 MB combines two input methods, as detailed below.

##### 96 MB · 50k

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

**900 MB, 100k.** BytePiece and tuned SP BPE Raw scored 5.561 and 5.544 mixed B/Tok. Training took 28.91 s for BytePiece and 250.18 s for SP BPE Raw, a ratio of about 1:8.7. BytePiece used 6.2% of the peak memory of SP BPE Raw.

BytePiece adds pieces in batches over multiple passes, avoiding updates to a corpus-wide occurrence index after each merge. Pre-tokenization, parallelism and implementation choices also affect these ratios.

<details>
<summary>900 MB · SentencePiece scoring protocol</summary>

- **Default SP Unigram 0.2.3:** time, memory and B/Tok come from native `input=file` training. This mode strips `\n`, giving 3.7722 BPB on evaluation text with newlines. The reported 2.9795 BPB comes from a separate model trained on streamed groups of 32 lines with internal newlines preserved. Its vocabulary includes 2,020 pieces containing newlines.
- **Tuned SP Unigram:** training streamed 2 KB chunks (528.03 s, 11,286 MB). Chinese, English, code and mixed BPB were `2.9108 / 2.7062 / 2.5706 / 2.7293`, compared with `2.7873 / 2.5418 / 2.2861 / 2.5386` for BytePiece 1.0.0 (`order=1`).

</details>

</details>

<details>
<summary>§2.3 · Single-domain corpora: compression and piece BPB</summary>

### 2.3 Single-domain corpora: compression and piece BPB

**Historical comparison, 32 MB for training and 4 MB held out.** Each of six public datasets has its own training run with a 50k vocabulary target and 32 threads. Each cell gives B/Tok followed by unigram piece BPB. The final column includes training time in parentheses. BytePiece 1.0.0 uses `order=1`; SP uses the compression settings in §3.2, including whitespace as a suffix.

| Domain (Dataset) | Legacy `0.8.3` B/Tok / Bit/B (vocab) | Legacy `0.9.0` B/Tok / Bit/B | SP-Unigram B/Tok / Bit/B | SP-BPE-Raw B/Tok / Bit/B | **BytePiece `1.0.0` B/Tok / Bit/B (Time)** |
| :--- | ---: | ---: | ---: | ---: | ---: |
| ZH synthetic (`chinese-cosmopedia`) | 5.463 / 2.2194 (35k) | 6.225 / 2.0629 | 6.433 / 2.0347 | **6.754** / 2.0469 | 6.616 / **1.9876** (1.52 s) |
| EN web (`fineweb-edu`) | 4.243 / 2.7272 (28k) | 5.283 / 2.3526 | 5.073 / 2.3303 | **5.922** / 2.3597 | 5.862 / **2.2278** (2.74 s) |
| Contest code (`code_contests`) | 5.211 / 2.1540 (18k) | 6.545 / 1.8434 | 4.654 / 2.2117 | 7.836 / 1.7450 | **7.838** / **1.6027** (1.87 s) |
| Math (`finemath`) | 3.760 / 3.3101 (50k) | 4.496 / 2.7536 | 5.097 / **2.4020** | **5.681** / 2.4047 | 4.923 / 2.4394 (3.35 s) |
| JA web (`fineweb-2 jpn`) | 5.533 / 2.1812 (40k) | 6.356 / 1.9858 | 6.769 / 1.9256 | **6.950** / 1.9849 | 6.779 / **1.9086** (1.96 s) |
| RU web (`fineweb-2 rus`) | 5.666 / 2.0288 (19k) | 7.507 / 1.7544 | 8.065 / 1.5566 | **8.754** / 1.5972 | 8.630 / **1.4940** (5.87 s) |

BytePiece 1.0.0 had the lowest BPB on Chinese, English, contest code, Japanese and Russian. Math was the exception: SP Unigram scored 2.4020 and BytePiece 2.4394. By B/Tok, tuned SP BPE Raw led in five domains. On contest code, BytePiece scored 7.838, slightly above the 7.836 for tuned SP BPE Raw.

**Separate experiment, 300 MB for training and 32 MB held out.** With a 50k target, BytePiece 1.0.0 took about 6.5–16.3 s to train in each of the five non-code domains. The figures below give B/Tok, piece BPB and training time:

- Synthetic Chinese: `6.797 / 1.9477`, 6.45 s.
- English web: `5.885 / 2.2320`, 10.31 s.
- Japanese web: `6.732 / 1.9277`, 6.95 s.
- Russian web: `8.668 / 1.4888`, 16.31 s.
- Math: `4.668 / 2.6245`, 10.86 s.

Relative to BytePiece 0.9.3 with `bi-am` at the same scale, B/Tok rose by 2.7%–11.8% across the five domains. Compared with the single-domain results in §6.3, BPB was lower on Chinese, Japanese, Russian and math, and slightly higher on English (2.2320 vs. 2.2283). The math comparison here is with 0.9.3 (2.6448). The SP results in the table use different training and held-out set sizes.

</details>

<details>
<summary>§2.4 · Encoding and decoding throughput</summary>

### 2.4 Encoding and decoding throughput

**Historical comparison.** The main deterministic and randomized encoding tables cover BytePiece 1.0.0 and contemporary libraries. They use 96 MB / 50k models, except for the pretrained tiktoken reference. Throughput is in MB/s. Triples give Chinese, English and code, in that order. See the default training table in [§2.2](#22-training-time-memory-and-compression) for BytePiece 1.0.2 single-thread results.

#### Deterministic tokenization: single-thread and batch encoding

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

**Compare like output formats.** `Batch` returns nested lists, while `Flat` returns contiguous arrays. On Chinese, the same BytePiece model reached 292.9 and 606.4 MB/s, respectively. The `Flat` result includes the savings from avoiding Python list construction. Use `Batch` for cross-library comparisons of list-based interfaces.

<details>
<summary>Other scales, backtracking and long-string stress test</summary>

- **Other scales.** At 300 MB / 50k, single-thread throughput was `62.0 / 26.6 / 34.2` and `Flat` throughput was `622 / 338 / 666` MB/s. At 900 MB / 100k the corresponding figures were `53.4 / 23.3 / 30.0` and `607 / 328 / 617` MB/s.
- **Backtracking.** For inputs of $`n\le 65536`$ bytes, 0.9.4 used `best_node` for constant-time lookup of each predecessor. A fixed-vocabulary comparison at 96 MB / 50k recorded 61.2 MB/s on Chinese, 80.4 MB/s on long Chinese documents and `660.9 / 343.6 / 674.5` MB/s with `Flat`. The 56.2 MB/s for 1.0.0 above used a different vocabulary with more long pieces and denser prefixes, so the difference does not isolate backtracking costs.
- **Normalization calls.** Version 1.0.0 used `PyObject_Vectorcall` (Python 3.9+) for NFC normalization of non-ASCII text. On Chinese with a 64k vocabulary, single-thread throughput rose from 52.7 to 55.1 MB/s (+4.6%) and 32-thread `Flat` throughput from 578.3 to 595.8 MB/s (+3.0%).
- **Newline-free input.** A 0.8.2 stress test used a single string of about 64 MiB and 67.1 million tokens. A 512-byte score ring buffer and one byte of backpointer length per input byte reduced the Viterbi workspace from about 768 MiB to 64 MiB (1/12). The single-thread run reached 126.4 MB/s, about 30% faster than sliding-window chunking, while finding the best path over the whole string.

</details>

#### Batch decoding: integer buffers and lists

Decoding used 5,000 Chinese, English and code documents. BytePiece and SP shared a 16k vocabulary exported to SP. The tiktoken run used its own pretrained vocabulary and 32 threads. Compare the first two rows to isolate the input format: `decode` and `decode_batch` read contiguous one-dimensional native integer buffers directly, including `np.int32` arrays from `encode_batch_flat`.

| Library / API | Threads | Batch Decode Throughput↑ |
| :--- | ---: | ---: |
| **BytePiece `1.0.0` `decode_batch(np.int32)`** | 1 | **271.1 MB/s** |
| BytePiece `1.0.0` `decode_batch(list)` | 1 | 221.0 MB/s |
| SP-Unigram `0.2.3` `decode` | 1 | 88.2 MB/s |
| tiktoken `o200k_base` `decode_batch` | 32 | 78.6 MB/s |

#### Randomized tokenization: throughput, reproducibility and sampling distributions

**Throughput and reproducibility.** The table uses 96 MB / 50k models. BytePiece and the other Unigram models use `alpha=0.2`; the set of candidate paths depends on the implementation and `nbest`. SP BPE and HF BPE use BPE-Dropout (`dropout=0.1`) to skip merges at random. `tiktoken` 0.14.0 has no randomized mode. The last three columns check repeatability at one thread, at 32 threads and across the two thread counts with the seed fixed.

| Library / Randomized Mode | 1T ZH / EN / Code↑ | 32-Thread Batch ZH / EN / Code↑ | 1T Same-Seed Reproducible | 32T Same-Seed Reproducible | 1T == 32T |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **BytePiece `1.0.0` perfect sampling (`alpha=0.2`)** | **31.3 / 11.1 / 11.0** | **216.0 / 101.6 / 109.8** (Flat **478.0 / 218.5 / 211.1**) | **Yes** | **Yes** | **Token-identical** |
| SP-Unigram `0.2.3` full lattice (`nbest=-1`) | 5.0 / 2.4 / 2.2 | 64.5 / 36.3 / 26.5 | Yes | **No** | **No** |
| SP-Unigram `0.2.3` Top-k (`nbest=64`) | 1.0 / 0.6 / 0.7 | 18.8 / 18.8 / 15.2 | Yes | **No** | **No** |
| HF-Unigram `0.23.3` (`nbest=0`) | 1.1 / 0.9 / 0.9 | 19.7 / 17.0 / 14.9 | No seed API | **No** | **No** |
| SP-BPE `0.2.3` (`dropout=0.1`) | 13.1 / 3.4 / 3.4 | 112.5 / 59.5 / 35.1 | Yes | **No** | **No** |
| HF-BPE `0.23.3` (`dropout=0.1`) | 3.0 / 2.2 / 2.1 | 33.6 / 29.1 / 29.0 | No seed API | **No** | **No** |
| tiktoken `0.14.0` | Unsupported | Unsupported | - | - | - |

Across the three domains, single-thread BytePiece throughput was 4.6–6.3 times that of full-lattice SP Unigram. With 32 threads, the ratio of BytePiece `Flat` to the SP batch list interface was 6.0–8.0, including the difference in output formats.

BytePiece derives a seed from each document’s index within the batch. With the seed, batch and document order fixed, the two thread counts produced identical token sequences.

**Distribution check.** Enumerating the segmentations of a 10-byte string gave $`K=251`$ valid paths. For a path $`s`$, let $`S(s)`$ be the sum of the log probabilities of its pieces. The target distribution is $`p(s)\propto\exp(\alpha S(s))`$.

Each setting used $`N=100{,}000`$ samples to form an empirical distribution $`\hat p`$. The comparison uses total variation distance $`\mathrm{TVD}=\tfrac12\sum_s |\hat p(s)-p(s)|`$ and KL divergence $`D_{\mathrm{KL}}(\hat p\Vert p)`$. KL uses natural logarithms and is measured in nats.

- **BytePiece 1.0.0:** at each of $`\alpha=0, 0.2, 1.0`$, the sample covered 251/251 paths. TVD ranged from 0.015 to 0.019 and KL was about 0.0011.
- **SP Unigram 0.2.3:** full-lattice sampling (`nbest=-1`) gave a KL of about 0.0013. Multithreaded OpenMP runs produced different outputs even with a fixed seed. At `nbest=16`, samples covered 16/251 paths and KL ranged from 0.98 to 2.75. In separate trials on long sentences, `nbest=64` sometimes reported `NBest search exceeded max shrink count` and fell back to deterministic Viterbi tokenization.
- **HF Unigram 0.23.3:** these runs required `unk_token`. With `nbest_size=0`, the samples contained 16 paths and TVD ranged from 0.63 to 0.90. At `alpha=0`, the samples contained one path and TVD was 0.996.

**How large should KL be?** Suppose the samples are independent draws from the target distribution $`p`$, with a fixed number $`K`$ of paths, each of positive probability. When all expected counts $`Np(s)`$ are sufficiently large, a second-order expansion of KL around $`p`$ and the multinomial variance formula give

$$
\mathbb E[D_{\mathrm{KL}}(\hat p\Vert p)]
\approx \frac{1}{2}\sum_s\frac{\mathrm{Var}[\hat p(s)]}{p(s)}
=\frac{1}{2N}\sum_s[1-p(s)]
=\frac{K-1}{2N}.
$$

At $`K=251`$ and $`N=10^5`$, the estimated asymptotic mean is 0.00125 nats. A single observation can fall below this value. The approximation can be less accurate when rare paths have small expected counts.

</details>

<details>
<summary>§3 · Vocabulary size and scoring</summary>

## 3. Vocabulary size and scoring

This section uses unigram piece BPB from the historical comparison in §2.2. It first compares domains at one vocabulary target, then varies the target on a fixed corpus. The final comparisons examine splitting rules and the cost assigned to unknown characters.

### 3.1 Domain results and vocabulary size

#### 96 MB: fixed 50k target

The table breaks down mixed BPB from §2.2 by domain. For BytePiece 1.0.0, Chinese, English and code score 2.9773, 2.7189 and 2.4623, respectively. Mixed BPB weights each domain by its original byte count.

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

**Sequence length and prediction cost.** At 96 MB, tuned SP BPE Raw exceeded BytePiece by 0.005 mixed B/Tok (4.892 vs. 4.887), yet cost more bits per byte (2.8583 vs. 2.7197). On the 300 MB and 900 MB runs in §2.2, BytePiece had both higher mixed B/Tok and lower mixed BPB.

Tuned SP BPE and SP Unigram illustrate the same distinction. On 96 MB and 300 MB, mixed BPB was 2.9543 and 2.9465 for the former, compared with 2.8675 and 2.8461 for the latter. In a separate hard EM experiment on a fixed 50k vocabulary, re-estimating piece frequencies gradually lowered BPB from 2.9798 to 2.9724 (about −0.25%) with little change in B/Tok.

#### 10 GB: four vocabulary sizes from one training run

The training mix included the full 2.62 GB of Chinese Wikipedia, 3.65 GB of English Wikipedia and 3.65 GB of GitHub Python code passing the license filter. All versions used the same 24 MB held-out set. Each run exported `[200k, 150k, 100k, 50k]`. The table lists the sizes in ascending order, giving BPB followed by B/Tok in parentheses.

| Version (10 GB single-run 4-tier export) | Train Time / Peak RSS | 50k Bit/B↓ (B/Tok↑) | 100k Bit/B↓ (B/Tok↑) | 150k Bit/B↓ (B/Tok↑) | 200k Bit/B↓ (B/Tok↑) |
| :--- | :---: | ---: | ---: | ---: | ---: |
| `0.8.3` (legacy BNLM) | - | 2.8103 (4.591) | 2.7078 (5.119) | 2.6647 (5.394) | 2.6428 (5.558) |
| `0.9.0` (`m=32`, 32T) | 376.4 s / ~38 GB | 2.7458 (4.602) | 2.6020 (5.205) | 2.5371 (5.549) | 2.4954 (5.837) |
| `0.9.1` (`m=32`, 32T) | 527.4 s / 39.0 GB | 2.7304 (4.611) | 2.5705 (5.222) | 2.4940 (5.577) | 2.4479 (5.838) |
| `0.9.2` (`auto=222`, 32T) | - / 33.6 GB | 2.7264 (4.618) | 2.5633 (5.230) | 2.4881 (5.585) | 2.4414 (5.854) |
| `0.9.4` (`order=1` MLE, 64T) | 213.9 s / 6.19 GB | 2.7223 (4.927) | 2.5554 (5.540) | 2.4778 (5.898) | 2.4268 (6.191) |
| **`1.0.0` (`order=1`, $`\Phi_{\text{LOO}}`$, 64T)** | **240.5 s / 5.25 GB** | **2.7213 (4.927)** | **2.5548 (5.540)** | **2.4763 (5.900)** | **2.4264 (6.189)** |

**Diminishing gains.** Along the 1.0.0 row, successive increases of 50k in the vocabulary target reduced BPB by about 0.167, 0.079 and 0.050. At 200k, mixed B/Tok reached 6.189. Chinese, English and code averaged `5.589 / 6.279 / 6.824` B/Tok with corresponding BPB of `2.7224 / 2.3928 / 2.1635`. Each increase in size yielded a smaller reduction in BPB.

**Training resources.** With 64 threads, 1.0.0 scored slightly lower BPB than 0.9.4 at all four sizes. Peak memory fell from 6.19 to 5.25 GB (−15.2%), while training time rose from 213.9 to 240.5 s. Peak memory was 84.4% lower than the 33.6 GB for 0.9.2, a comparison that also changes the thread count from 32 to 64.

**Single and multiple targets.** Unigram training shares Grow across targets. Let $`K_i`$ be one target’s budget for ordinary pieces. The usual per-round growth factor is capped at 1.5. When the vocabulary first reaches $`\lceil1.5 K_i\rceil`$, the trainer prunes a snapshot for that target. This reuses the corpus scans during growth while keeping pruning separate for each target.

In this 1.0.0 comparison, all four exports matched their standalone counterparts bit for bit. For example, both 50k runs produced 49,994 entries and 4.927 B/Tok. In 0.9.1, the standalone and multi-target 50k runs gave `4.604 / 2.7364` and `4.611 / 2.7304` (B/Tok / BPB), respectively.

### 3.2 Splitting rules and scoring conventions

#### SentencePiece splitting ablation (96 MB, 50k)

SP defaults to `split_by_unicode_script=True`, `split_by_number=True`, `allow_whitespace_only_pieces=False`, `max_sentencepiece_length=16` and `treat_whitespace_as_suffix=False`. The table varies these settings individually and in combination, keeping `identity` normalization and `byte_fallback=True` fixed. “All 4” refers to the first four tuning settings in §1.3; “whitespace suffix” refers to the fifth.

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

- **Whitespace pieces.** Setting only `allow_whitespace_only_pieces=True` lets SP BPE group indentation into pieces. Code B/Tok rose from 2.473 to 3.712.
- **Scripts and digits.** Turning off both `split_by_unicode_script` and `split_by_number` allows pieces to span script boundaries and combine letters with digits. Chinese B/Tok rose from 4.266 to 4.609. This row measures the two changes together.
- **Length and space placement.** Changing only `max_sentencepiece_length=36` moved mixed B/Tok from 3.431 to 3.432. Adding `treat_whitespace_as_suffix=True` to the four tuned settings raised mixed B/Tok from 4.488 to 4.507 and lowered BPB from 2.9586 to 2.9543. English B/Tok fell from 4.403 to 4.382.
- **SP Unigram training iterations.** Separate trials with `num_sub_iterations=4` or `shrinking_factor=0.85` added 35%–43% to training time and changed BPB by less than 0.0014.

#### Normalizing ordinary pieces and scoring unknown characters

**Ordinary pieces.** SP Unigram assigns no probability to `<unk>` during EM. Pruning and truncation after the last EM iteration left a probability mass of $`Z=\sum_{w\in V_{\text{normal}}}p(w)`$ ranging from 0.980 to 0.995 in these runs. Subtracting $`\ln Z`$ from the surviving log scores divides each probability by $`Z`$, renormalizing over the retained pieces.

**Uncovered characters.** The table compares three conventions for tuned SP Unigram: charge nothing, spread $`1-Z`$ over about 150,000 Unicode code points, or apply the native `<unk>` rule. The script uses the third convention. It decodes consecutive fallback bytes as UTF-8 and assigns the lowest ordinary log score minus 10 once per character. B/Tok still counts the actual output tokens.

Uncovered characters accounted for 0.106%–0.140% of held-out bytes across the three scales. Even with no charge for those characters, SP had higher mixed BPB than BytePiece 1.0.0 at all three scales.

| Train Size | SP Uncovered Bytes | SP (`<unk>` free, normal only) | SP ($`1 - Z`$ over Unicode) | SP (native `<unk>`) | **BytePiece `1.0.0` (`order=1`)** |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **96 MB** | 0.123% | 2.8511 | 2.8605 | 2.8675 | **2.7197** |
| **300 MB** | 0.140% | 2.8265 | 2.8381 | 2.8461 | **2.7049** |
| **900 MB** | 0.106% | 2.7146 | 2.7227 | 2.7293 | **2.5386** |

**Zero-count BPE pieces.** Later merges can leave a piece with no occurrences in the final training sequences. Such entries accounted for 0.39%–2.05% of the measured vocabularies and occurred about 1,300–2,200 times on the held-out set. The script assigns them `min_logprob - 10`, where `min_logprob` is the lowest log probability among pieces observed in training. Reported BPB includes this fallback cost.

</details>

<details>
<summary>§4 · Pretrained vocabularies</summary>

## 4. Pretrained vocabularies

These public vocabularies share the three-domain held-out set from §1.2. The `1T` and `32T` columns report encoding throughput in MB/s. The remaining performance columns report B/Tok. Asterisks mark the `zh.id.eu` series trained on Chinese WuDao data. See the [model catalog](../models/README_en.md) for corpus proportions and segmentation constraints. Training data, vocabulary sizes and inference implementations vary across families.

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

- **Compression.** `eu.plus.240k` had the highest B/Tok in the table on English (5.361), code (4.280) and the full mix (4.212). Its Chinese Wikipedia result was close to Qwen3’s (3.424 vs. 3.406).
- **Throughput.** On Chinese, single-thread throughput for `eu.plus.240k` was about 3.9 times that of `o200k_base` (54.7 vs. 14.2 MB/s). On English, `o200k_base` was faster (23.5 vs. 17.2 MB/s). The Chinese batch throughput ratio of about 14.6 compares `Flat` for BytePiece with list output for tiktoken.
- **Training domain.** The in-domain BytePiece 1.0.0 runs in §2.2 reached 5.561 mixed B/Tok at 900 MB / 100k and 6.189 at 10 GB / 200k. A smaller in-domain vocabulary can yield shorter sequences. These comparisons vary training data, vocabulary budget and model settings together, so they cannot isolate the contribution of each.
- **Versions.** Mistral Small 3.2 `tekken v11` and Nemo `v3` both have 131,072 core BPE entries. Qwen3 and Qwen2.5 have matching `vocab.json` hashes. `o200k_harmony` adds conversation control tokens to `o200k_base`; their B/Tok values here are identical.

</details>

<details>
<summary>§5 · Performance analysis</summary>

## 5. Performance analysis

### 5.1 How do byte prefixes and document length affect throughput?

The table uses one instrumented BytePiece 0.8.x model with a 50k vocabulary. Trie probes and dynamic programming (DP) updates per byte help explain why throughput varies by domain. For version-specific measurements, see the default training table in §2.2 for 1.0.2 and §2.4 for 1.0.0.

| Eval Set (same open 50k model) | Avg Doc Length | Trie Steps / Byte `steps/B` | DP Updates / Byte `upd/B` | 1-Thread Throughput |
| :--- | ---: | ---: | ---: | ---: |
| Chinese Wikipedia | 1,151 B | 1.76 | 1.03 | 58.6 MB/s |
| Chinese Long Docs (50-doc concat) | 51,482 B | 1.76 | 1.03 | **79.5 MB/s** |
| English Wikipedia | 2,171 B | **3.61** | 1.36 | 26.6 MB/s |
| GitHub Python Code | 9,379 B | **4.30** | 1.25 | 32.2 MB/s |

- **Work per byte.** Common Chinese characters occupy three UTF-8 bytes. The two continuation bytes rarely start long pieces. English and code have many shared prefixes such as `t/th/the` and `s/se/sel/self.`. Their trie probes per byte were about 2.1 and 2.4 times the Chinese figure, respectively.
- **Fixed cost per document.** Short Chinese articles (about 1.15 KB on average) and concatenated documents (about 51 KB) had the same two counts per byte, yet throughput rose from 58.6 to 79.5 MB/s (+36%). Longer documents spread call and setup costs over more bytes. Code required more probes per byte than English but also had longer documents on average and higher measured throughput.

### 5.2 How does pre-tokenization affect B/Tok on code?

Whitespace, including indentation and newlines, accounted for 27.1% of bytes in the code evaluation set. Whether a run of whitespace can form a single piece depends on which boundaries the trainer permits pieces to cross.

- **Regex boundaries.** The GPT-2 regex in HF BPE separates letters, digits and punctuation, treating `_` as punctuation. As a result, `__init__`, `self.` and `=None` all span pre-tokenization boundaries.
- **Whitespace boundaries.** SP represents spaces as `▁`. With default splitting, a 12-space indent can become 12 separate `▁` tokens. In the first 200 code files, whitespace-only tokens accounted for 38.7% of tokens with SP BPE, 42.5% with SP Unigram, 9.1% with HF BPE and 7.9% with BytePiece. The denominator here is the token count.
- **Pieces spanning lines.** By default, BytePiece allows sequences such as `:\n    ` and `\n    return ` to form single pieces. See §3.2 to isolate the effects of SP splitting rules.

In §2.2, code B/Tok on 300 MB and 900 MB was 5.384 and 6.066 for 1.0.0, compared with 5.347 and 6.059 for tuned SP BPE Raw. At 96 MB, the latter scored slightly higher (5.280 vs. 5.265). On code, BytePiece’s unigram piece BPB was 2.4623 at 96 MB and 2.2861 at 900 MB.

</details>

<details>
<summary>§6 · Historical results</summary>

## 6. Historical results

These selected experiments cover BytePiece 0.2.0 through 1.0.0. §6.1 compares training algorithms, §6.2 compares two engines and §6.3 examines options for the earlier byte-level n-gram language model (BNLM). §6.4 covers third-party library versions and §6.5 reports results on the early corpora. The chart shows 1.0.0 unigram training costs on the left and each release’s unigram piece BPB and B/Tok at 96 MB / 50k on the right.

![Order-1 training costs and results by release on 96 MB](assets/scaling_evolution.svg)

For 96, 300 and 900 MB in §6.1, mixed BPB with 1.0.0 (`order=1`) was 9.84%, 8.76% and 10.13% lower than with 0.8.0, respectively. Relative to 0.9.4, mixed B/Tok rose by 0.47%, 0.14% and 0.20%, and mixed BPB fell by 0.29%, 0.09% and 0.08%. Training took longer at every scale. At 900 MB, for example, BPB fell from 2.5407 to 2.5386 while training time rose from 24.27 to 28.91 s.

<details>
<summary>6.1 Training algorithms by release (0.8.0–1.0.0)</summary>

**0.8.x: byte coverage and deletion costs**

- `0.8.0` was the C++17 engine baseline. `0.8.1` changed the score for missing n-grams from $`-\infty`$ to a finite penalty of $`-1000`$, keeping paths through rare characters viable with `ensure_unicode` enabled.
- `0.8.2` allowed pieces to span newlines (`\n`) and used a score ring buffer with one-byte length backpointers to find the best path over the entire input.
- `0.8.3` ranked pieces by the increase in negative log-likelihood $`\Delta\mathrm{NLL}(w)`$ after deleting one piece, retaining the largest increases first. The delta describes the count changes for a given replacement segmentation.

**0.9.0–0.9.3: BNLM candidates and pruning**

- `0.9.0` used the initial vocabulary to estimate end-of-word probabilities $`q(h)`$ with hierarchical suffix backoff and a word-initial distribution $`p_{\text{bow}}(c)`$. The trainer then segmented the corpus again with these calibrated boundary scores (BOW/EOW) to generate candidates.
- `0.9.1` combined frequency filtering and $`\Delta\mathrm{NLL}`$ ranking, halving the candidate pool in successive rounds and redistributing counts to replacement pieces.
- `0.9.2` introduced the square-root rule for `min_count='auto'` (§6.3) and removed the hard frequency cutoff once the candidate pool reached $`4K`$.
- `0.9.3` added `'r2l'`, `'bi-am'` and `'bi-gm'` alongside the default `direction='l2r'` to compare scan directions and deferred bidirectional fusion.

**0.9.4–1.0.0: Grow and Prune**

- `0.9.4` replaced the BNLM with bottom-up growth and pruning. Starting with 256 single-byte pieces, the trainer typically ran about 12–15 rounds of whole-document Viterbi tokenization, adding pieces in batches with a growth factor capped at about 1.5. Multiple vocabulary targets shared the growth phase. MLE in the table stands for maximum likelihood estimation.
- `1.0.0` introduced leave-one-document-out scoring and `Trainer(order=..., min_compression=...)`. Default unigram pruning corrects the deleted piece’s contribution to a split cost computed from aggregate counts. The table labels this correction $`\Phi_{\text{LOO}}`$. Replacement pieces and total length still use aggregate statistics, so the score approximates the change in the full leave-one-document-out loss. See [Algorithm](algorithm_en.md) §3.3 for the derivation.
- Higher-order training reuses unigram Grow. The `anygram_prune` routine calls any-gram to select pieces by leave-one-document-out split cost in up to two rounds. A training compression floor can be used alone or combined with a vocabulary cap. The historical comparison in §2.1 evaluates those choices with held-out BPB-n and BPB-∞.

**Table settings.** At each scale, all releases used the same public splits, `ensure_unicode=True` and 32 threads. Releases through 0.9.1 used `min_count=16` on 96 and 300 MB and `min_count=32` on 900 MB. Versions 0.9.2 and 0.9.3 used `'auto'`; 0.9.4 and 1.0.0 used the default `order=1`. A release comparison can change the training algorithm, defaults and implementation together.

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
<summary>6.2 BytePiece 0.6.3 and 0.8.0: engine comparison</summary>

Both versions used the same public splits and 32-way parallelism with `order=6, max_piece_length=36, ensure_unicode=True`. The 96 and 300 MB runs used `min_count=16`; the 900 MB run used `min_count=32`. Here `order=6` specifies the n-gram order in the earlier byte-level model.

Main and Tree report peak RSS. The three domain columns and Mix report B/Tok. Time and memory ratios divide the 0.6.3 value by the 0.8.0 value. B/Tok agrees at the precision shown; the actual vocabulary sizes differ by one entry at 96 MB.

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

**Encoding and loading at 96 MB / 50k.** The `Flat` row uses 0.6.3 `Batch` as its reference. Both load-time ratios use the 0.6.3 JSON loader as the reference. The cross-engine encoding check compares the outputs of the two engines on the same legacy vocabulary.

| Metric | `0.6.3` (Aho-Corasick + Cython) | `0.8.0` (C++17 Double-Array Trie) | Improvement |
| :--- | ---: | ---: | ---: |
| ZH `1T` / ZH long docs (~51 KB) | 3.9 / 4.2 MB/s | **57.1 / 79.3 MB/s** | **14.6× / 18.9×** |
| EN / Code `1T` | 2.7 / 2.7 MB/s | **25.1 / 32.8 MB/s** | **9.3× / 12.1×** |
| 32-way `Batch` (ZH / EN / Code) | 58.2 / 59.7 / 50.0 MB/s (32-proc fork) | **306.2 / 206.4 / 306.4 MB/s** (32 threads) | **5.3× / 3.5× / 6.1×** |
| 32-thread zero-copy `Flat` (ZH / EN / Code) | Not supported | **649.3 / 346.0 / 657.0 MB/s** | **11.2× / 5.8× / 13.1×** |
| `.model` JSON / `.bpk` `mmap` load time | 141.28 ms / Not supported | **100.55 ms / 1.55 ms** | **1.4× / 91.1×** |
| Cross-engine parity & `pickle` | No `pickle` | **0 mismatches on 600 docs, native `pickle`** | - |

**Memory.** Version 0.6.3 distributed Python dictionaries to 32 child processes with `multiprocessing`. Version 0.8.0 shared memory among C++ threads in one process. At 96, 300 and 900 MB, peak process-tree RSS fell from `41.4 / 86.4 / 164.2` to `0.87 / 1.43 / 3.36` GiB, respectively. Summing RSS across processes can count shared pages more than once.

**900 MB, 100k.** Single-thread throughput on Chinese, English and code rose from `3.7 / 2.5 / 2.5` to `52.4 / 23.5 / 29.0` MB/s. Loading the legacy JSON took 282.68 ms, compared with 3.07 ms for the 7.64 MB `.bpk` file, a time ratio of about 92.1.

</details>

<details>
<summary>6.3 BNLM training options (0.9.0–0.9.3)</summary>

These experiments compare releases with boundary calibration disabled, then examine count thresholds and scan directions. The options apply to the BNLM training pipeline in 0.9.0–0.9.3. Version 0.9.4 introduced the Grow and Prune procedure described in §6.1.

#### Boundary calibration disabled: 0.9.0 and 0.9.1

Both versions use `--no-boundary-calibration`. Percentages refer to 0.9.0. To compare settings with and without boundary calibration for a given release, use the matching version and scale in §6.1.

| Mixed Corpus (Vocab, `min_count`) | Version | Train Time | Peak RSS | ZH / EN / Code B/Tok | Mixed B/Tok↑ | Mixed Bit/B↓ |
| :--- | :--- | ---: | ---: | :---: | ---: | ---: |
| **96 MB** (50k, 16) | `0.9.0` | 4.32 s | 949 MiB | 4.359 / 4.106 / 4.667 | 4.365 | 2.9629 |
| | **`0.9.1`** | 4.11 s | 948 MiB | 4.373 / 4.483 / 4.886 | **4.571 (+4.70%)** | **2.7867 (-5.95%)** |
| **300 MB** (50k, 16) | `0.9.0` | 9.19 s | 1,496 MiB | 4.404 / 4.280 / 4.922 | 4.519 | 2.8943 |
| | **`0.9.1`** | 10.40 s | 1,550 MiB | 4.413 / 4.548 / 5.052 | **4.655 (+3.02%)** | **2.7592 (-4.67%)** |
| **900 MB** (100k, 32) | `0.9.0` | 24.48 s | 3,746 MiB | 4.920 / 4.579 / 5.324 | 4.923 | 2.7904 |
| | **`0.9.1`** | 29.79 s | 3,765 MiB | 4.941 / 5.169 / 5.689 | **5.248 (+6.61%)** | **2.5963 (-6.96%)** |

**Single-domain results.** All runs used a 50k target. Each domain used 300 MB and `min_count=16`, except code, which used 3.65 GB and `min_count=32`. The pairs below give B/Tok / BPB, with arrows from 0.9.0 to 0.9.1:

- Synthetic Chinese: `5.895/2.1119 → 6.552/1.9889`.
- English web: `4.671/2.6128 → 5.578/2.3096`.
- Japanese web: `6.023/2.0665 → 6.541/1.9514`.
- Russian web: `6.319/1.9184 → 7.864/1.6699`.
- Math: `4.343/2.8441 → 4.394/2.6856`.
- Code: `5.702/2.2067 → 5.736/2.1134`.

B/Tok rose and BPB fell on all three mixed and six single-domain corpora. Training time fell on the 96 MB mix but rose on 300 MB and 900 MB.

#### Adaptive count threshold (`0.9.2`, `min_count='auto'`)

Let $`N_0`$ be the training corpus size in bytes and $`K`$ the vocabulary target. The automatic threshold $`m=\mathrm{round}(\max(2,\sqrt{N_0/K}))`$ applies only to BNLM n-gram pruning. For example, at 96 MB / 50k, $`\sqrt{96{,}000{,}000/50{,}000}\approx43.8`$ rounds to 44. The table reports held-out BPB with 32 threads and gives $`m`$ in parentheses.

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

**Table notes.** Starred columns use grid searches with 0.9.1, except entries marked “new”, which use 0.9.2. A dagger (†) marks searches starting at `m=4`. The `auto` column uses 0.9.2, so comparisons with the first two numeric columns can reflect changes in both version and threshold.

A separate summary of 14 runs included the 200k targets on 96 and 900 MB, with BPB of `2.5363 / 2.4456`. It reported a mean relative gap of 0.040% between `auto` and the best measured value for each task. The cross-version reference column above is insufficient to reconstruct that summary.

On 10 GB, in order of increasing target size (50k, 100k, 150k, 200k), `auto=222` scored `2.7264 / 2.5633 / 2.4881 / 2.4414` BPB (34,409 MiB peak), compared with `2.7398 / 2.5798 / 2.5070 / 2.4619` for `m=2`.

#### Scan direction and deferred fusion (0.9.3)

`l2r` and `r2l` scan left to right and right to left, respectively. `bi-am` and `bi-gm` combine both directions using arithmetic and geometric means. Percentages use `l2r` at the same scale as the reference.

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

On the three mixed corpora, `bi-am` lowered BPB by 0.32%–0.58% relative to `l2r`, at the cost of longer training and lower mixed B/Tok. On 900 MB, `bi-gm` raised BPB by 0.41% relative to `l2r`. In a separate 900 MB bidirectional comparison, deferring fusion instead of merging the raw candidate pools reduced peak RSS from 5,095 to 2,920 MiB.

**Single-domain BPB (300 MB, 50k).** Values are in L2R, BI-AM, BI-GM order:

- Synthetic Chinese: `1.9568 / 1.9548 / 1.9579`.
- English web: `2.2247 / 2.2283 / 2.2528`.
- Japanese web: `1.9457 / 1.9397 / 1.9500`.
- Russian web: `1.5709 / 1.5633 / 1.5931`.
- Math: `2.6478 / 2.6448 / 2.6671`.

</details>

<details>
<summary>6.4 SentencePiece 0.1.99 and 0.2.3</summary>

This separate version comparison records training time, peak memory and single-thread Chinese encoding throughput. SP Unigram and SP BPE use the default splitting rules. SP BPE Raw additionally disables whitespace splitting. §§2.2 and 2.4 include measurements from other runs at the same scales.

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

- **SP BPE.** Version 0.2.3 rewrote the trainer and lifted the limit of 65,535 symbols per sentence. At 96 MB with default settings, training time fell from 625.31 to 9.24 s, a ratio of about 68:1.
- **SP Unigram.** On 900 MB, training time fell from 394.41 to 201.47 s (roughly 2:1) and peak memory from about 28.2 to 10.0 GB. Single-thread Chinese throughput was about 2.7 times the earlier figure. On 96 MB and 300 MB, however, 0.2.3 took longer to train.
- **Other libraries.** Separate measurements found that BPE batch throughput in `tokenizers 0.23.3` was 2.5–4 times that of `0.21.1`. Single-thread throughput in `tiktoken 0.14.0` was about 2.8 times that of `0.9.0`.

</details>

<details>
<summary>6.5 Early corpus comparisons (BytePiece 0.2.0)</summary>

The following tables retain the early measurements. Compression is in B/Tok. The original blog post reports training time, peak memory and compression. The historical tokenization speed column has no recorded unit, so read it separately from §2.4.

**WuDao, 50k.** The sample used 100,000 randomly selected records for training (about 330 MB) and a further 1,000 for evaluation.

| | Train Time↓ | Peak Memory↓ | Compression↑ | Tokenization Speed↑ |
| :----: | :----: | :----: | :----: | :----: |
| SP-BPE | 55.3 min | 5.2 GB | 4.80 | 5.47 |
| SP-Unigram | 1.6 min | 2.5 GB | 4.73 | 7.84 |
| BytePiece | 6.5 min | 4.3 GB | 5.05 | 2.50 |

**Chinese and English mix, 100k.** Training used 100,000 records (13 GB) from a corpus with a Chinese-to-English ratio of about 3:5. In-domain evaluation used another 1,000 records from that source. Out-of-domain evaluation used the 1,000 WuDao records above.

| | Train Time↓ | Peak Memory↓ | Compression (in-domain)↑ | Compression (out-of-domain)↑ | Tokenization Speed↑ |
| :----: | :----: | :----: | :----: | :----: | :----: |
| SP-BPE | 19.21 h | 97 GB | 4.52 | 4.46 | 1.27 |
| SP-Unigram | 2.02 h | 384 GB | 4.51 | 4.48 | 5.55 |
| BytePiece | 2.24 h | 51 GB | 5.39 | 4.51 | 1.92 |

See the [original blog post](https://kexue.fm/archives/9752#%E6%95%88%E6%9E%9C%E6%B5%8B%E8%AF%95) (in Chinese) for historical details.

</details>

</details>

<details>
<summary>Appendix · Standard benchmarks, environments and earlier commands</summary>

<details>
<summary>Scoring, timing and memory</summary>

- **any-gram:** the base model uses global frequencies at order 1, up to five preceding tokens at order 6 and all matching suffixes at unbounded order. The document-prefix cache also uses statistics from the observed prefix of the current document. It updates after each prediction and resets at each document boundary.
- **Piece scores:** when each piece has a unigram probability, $`H=-\sum_{i=1}^{N}\log_2 p(w_i)`$. For Unigram models, exclude sentinel scores and subtract $`\ln Z`$ from the log scores of ordinary pieces. For BPE, re-encode the training set after the timer stops and estimate probabilities from relative frequencies.
- **Special cases:** §3.2 covers penalties for uncovered characters and zero-count pieces. The standard script reports B/Tok for the pretrained `o200k_base` but does not fit piece probabilities for it.
- **Throughput interfaces:** `1T` encodes one document at a time on one thread. `Batch` returns `list[list[int]]` with 32-way parallelism. `Flat` uses BytePiece’s 32-thread `encode_batch_flat` to return contiguous IDs and offsets as zero-copy NumPy arrays.
- **Training resources:** each run uses a fresh process. The main experiment in §2.1 measures `train()` wall time and peak process resident set size (RSS). §2.2 includes saving time. With `psutil` installed, the standard script also samples the sum of RSS across the process tree every 10 ms.
- **Units and variation:** corpus sizes use decimal MB ($`10^6`$ bytes). The standard script divides RSS by $`2^{20}`$ bytes; historical tables and charts retain the original MB labels. Load on the shared host affects timings. The order of floating-point reductions in higher-order scoring can change close rankings. Record the thread count and vocabulary file when repeating a run.

</details>

<details>
<summary>Hardware and software versions</summary>

- Intel Xeon Platinum 8575C (192 vCPUs, all cores at 3.2 GHz, no single-core turbo), Python 3.12.
- BytePiece 1.0.2 with any-gram 0.2.0; BytePiece 1.0.1 and the historical 1.0.0 runs in §2.1 with any-gram 0.1.3.
- `sentencepiece 0.2.3` (C++), `tokenizers 0.23.3` and `tiktoken 0.14.0` (Rust). §6.4 compares them with `0.1.99`, `0.21.1` and `0.9.0`, respectively.
- `mistral-common 1.13.1` (`tekken v11`, Rust) and public Qwen3 / Qwen2.5 vocabularies. The `PreTrainedTokenizerFast` adapter was tested with `transformers 5.24.1`.

</details>

For long-text throughput, the script takes the first 500 held-out Chinese articles and joins groups of 50 with newlines. This gives 10 documents averaging about 51.5 KB each.

Run these commands from the repository root. Use `--quick` to check the environment. The other training commands prepare the splits in §1.2 and run the standard benchmark. §2.1 reuses these splits with separate training and scoring commands. The installation commands specify minimum versions; pin the versions in §1.1 to match the reported runs.

Choose the runs you need. Use a separate `--out-dir` for each scale to avoid overwriting models. With `--skip-train --sampling`, select the directory containing the trained models and reuse the original split settings. In mainland China, you can set `HF_ENDPOINT=https://hf-mirror.com`. With `numpy < 2.0`, first run `pip install "pyarrow<18"`.

```bash
pip install . pyarrow huggingface_hub requests psutil
pip install "sentencepiece>=0.2.3" "tokenizers>=0.23.3,<1" "tiktoken>=0.14.0"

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

**Standard script options**

- Splits and size: `--train-mb` and `--eval-mb` set training and held-out MB per domain (32 and 8 by default). `--vocab-size` defaults to 50000. `--quick` uses 8 MB for training and 2 MB for evaluation per domain, a 16k vocabulary and `--min-count 4`.
- Parallelism and libraries: `--threads` defaults to `min(32, CPU cores)` and also sets the HF Rayon thread count. `--libs` selects a subset of libraries. The script reports and skips missing dependencies and failed training runs.
- Earlier releases: `--legacy-repo` points to an older checkout (`0.6.3` in the example). When both engines are available, the script compares token IDs on the first 200 documents per domain (600 in total) using the same legacy vocabulary.
- Storage and reuse: `--data-dir` and `--out-dir` default to `benchmarks/data` and `benchmarks/results`, both listed in `.gitignore`. Use `--data-dir docs/data --out-dir docs/results` for the earlier directory layout. `--skip-train` evaluates existing models only.

**BytePiece** uses `max_piece_length=36, ensure_unicode=True, isolate_digits=0`. The 64k comparisons in §2.1 and §2.2 cover `order=1`, `order=6` and `order='inf'`. The standard 50k benchmark uses the default `order=1`. See §6 for the earlier BNLM settings.

**SentencePiece (SP) 0.2.3** receives NFC-normalized training text with newlines preserved. All runs use `normalization_rule_name='identity'`, `byte_fallback=True`, `add_dummy_prefix=False`, `remove_extra_whitespaces=False` and `max_sentence_length=1 << 20`. Version 0.2.3 deprecates and ignores `train_extremely_large_corpus`. By default, the script compares two sets of splitting rules:

- Default: `sp_unigram_default`, `sp_bpe_default`, `sp_bpe_raw_default`.
- Tuned for compression: `sp_unigram`, `sp_bpe`, `sp_bpe_raw`. These set `split_by_unicode_script=False, split_by_number=False, allow_whitespace_only_pieces=True, max_sentencepiece_length=36, treat_whitespace_as_suffix=True` (ablations in §3.2).

In both groups, only Raw disables whitespace splitting (`split_by_whitespace=False`). Disabling it for SP Unigram triggered an `isfinite` error in these experiments.

In runs of 900 MB or more, very long unbroken strings in whole documents could also cause the EM forward pass to underflow in probability space. On a `RuntimeError`, the script restarts the timer and retries with streamed chunks of at most 32 lines and 2,048 bytes, splitting at UTF-8 character boundaries and preserving internal newlines.

**Hugging Face (HF) `tokenizers 0.23.3`** uses `NFC` and `ByteLevel(add_prefix_space=False, use_regex=True)` with all 256 bytes in the alphabet. On long paragraphs without pre-tokenization, Unigram EM in probability space raised `likelihood is NAN`. Both BPE and Unigram therefore use the GPT-2 regex for pre-tokenization. BPE defaults to `min_frequency=16` here; Unigram uses `unk_token='<pad>'`.

**tiktoken `o200k_base`** uses the official pretrained vocabulary as an inference baseline with `encode_ordinary`.

</details>

</details>

<details>
<summary>§7 · Future work</summary>

## 7. Future work

- **Memory budgets for large corpora.** On corpora of tens of gigabytes or more, compare disk-backed bucketing with approximate frequent-piece selection. Measure peak memory, additional I/O, training time and held-out BPB.
- **Incremental training and domain adaptation.** Compare extending an existing vocabulary with domain-specific pieces against training from scratch. Track B/Tok and BPB in both domains, along with retention of existing piece IDs.

</details>

For released changes, see the [changelog](CHANGELOG_en.md).
