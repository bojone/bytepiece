[Home](../README_en.md) · **User Guide** · [Algorithm](algorithm_en.md) · [Implementation](implementation_en.md) · [Benchmarks](benchmarks_en.md) · [Changelog](CHANGELOG_en.md) &nbsp;|&nbsp; [中文](guide.md) / **English**

# BytePiece User Guide

This guide covers everyday usage of BytePiece by task: training, tokenization, special tokens, downstream training pipelines, model saving, and ecosystem export.
For mathematical derivations see [algorithm_en.md](algorithm_en.md), for the source-code walkthrough see [implementation_en.md](implementation_en.md), and for performance comparisons see [benchmarks_en.md](benchmarks_en.md).

## Table of Contents

1. [Installation & Quickstart](#1-installation--quickstart)
2. [Training Guide (`Trainer`)](#2-training-guide-trainer)
3. [Tokenization & Batching (`Tokenizer`)](#3-tokenization--batching-tokenizer)
4. [Complete Guide to Special Tokens](#4-complete-guide-to-special-tokens)
5. [Downstream Training Pipelines](#5-downstream-training-pipelines)
6. [Model Saving & Ecosystem Integration](#6-model-saving--ecosystem-integration)
7. [Public API Cheat Sheet](#7-public-api-cheat-sheet)

---

## 1. Installation & Quickstart

Install via pip (Python 3.8+; the only runtime dependency is `numpy`; building from source requires only a C++17 compiler):

```bash
pip install -U bytepiece
```

Optional dependencies: `any-gram>=0.1.3` for high-order training (`order >= 2` or `'inf'`), `jinja2` for Jinja2 chat templates (you can also pass a Python callable template), `tokenizers` for exporting HuggingFace `tokenizer.json`, `transformers` for the `PreTrainedTokenizerFast` adapter, and `sentencepiece` + `protobuf` for exporting SentencePiece models (`pip install sentencepiece protobuf`; the official SP wheel does not declare `protobuf` automatically).

Minimal end-to-end training and tokenization:

```python
from bytepiece import Trainer

corpus = [
    '今天天气还行',
    '今天的天气真好！',
    '这是一家不错的餐厅',
    '这个主意不错，大家都觉得可行。',
]
tokenizer = Trainer(max_vocab_size=1000).train(corpus, workers=4, verbose=False)
ids = tokenizer.encode('今天天气不错')
print(ids)
print(tokenizer.decode(ids))
print(tokenizer.ids_to_pieces(ids))
```

Output (even with just 4 sentences, it segments the phrase into 3 complete words `['今天', '天气', '不错']`):

```text
[264, 265, 263]
今天天气不错
[b'\xe4\xbb\x8a\xe5\xa4\xa9', b'\xe5\xa4\xa9\xe6\xb0\x94', b'\xe4\xb8\x8d\xe9\x94\x99']
```

> **Note**: Vocabulary quality depends on corpus **diversity and scale**. Never duplicate a few identical sentences (e.g. `* 50`) to pad training data—repetition adds no new contexts and causes the model to glue whole sentences into oversized fragments instead of reusable words. For real vocabularies, use sufficiently large text (several MB or more).

> **Upgrading from `0.9.x` to `1.0.0`**:
> - **Model files are fully compatible**: `1.0.0` loads all `.model` / `.json` / `.bpk` files from `0.6.3`–`0.9.4`, and `.bpk` / `.json` files saved by `1.0.0` load in `0.9.4` with token-for-token identical output; inference APIs have no breaking changes.
> - **Two parameter changes**: `Trainer.train()` drops `batch_size` (batching is automatic), and `Tokenizer(..., prune=True)` is renamed to `Tokenizer(..., drop_dead=True)`.
> - **`order` semantics**: `Trainer(order=...)` sets the language-model order optimized during Prune (`1` by default for 1st-order LOO; `>= 2` / `'inf'` requires `any-gram>=0.1.3`)—unrelated to the legacy BNLM `order` removed in `0.9.4`. With `order=1`, `1.0.0` uses document-level LOO, so retraining on the same corpus produces a different (and better on held-out compression and `BPB-1`) vocabulary than `0.9.4`.

---

## 2. Training Guide (`Trainer`)

### 1. Corpus Format: Must Be Re-iterable

BytePiece uses bottom-up **Grow-and-Prune** minimum-entropy training. For corpora up to 4 GB, Round 0 reads and NFC-normalizes the corpus once into compact memory slabs so subsequent rounds run purely in memory; corpora above 4 GB automatically spill to an anonymous temporary file read sequentially with bounded memory. For consistent API behavior and streaming fallback, **`texts` cannot be a one-shot generator**—pass a `list` or a streaming class implementing `__iter__`:

```python
import json

class JsonlCorpus:
    def __init__(self, path):
        self.path = path

    def __iter__(self):
        with open(self.path, encoding='utf-8') as f:
            for line in f:
                yield json.loads(line)['text']
```

### 2. Core Parameters

`Trainer` unifies training as a single constrained optimization problem:

$$\min_V \text{BPB-}n(V)\qquad\text{s.t.}\qquad |V|\leq K,\quad B/\text{tok}(V)\geq C$$

Here $`V`$ is the vocabulary to learn, and the objective $`\text{BPB-}n(V)`$ is the document-level leave-one-out (LOO) cross-entropy per byte on the training corpus at order $`n`$ set by `order` ($`n = 1`$ by default; `'inf'` gives $`n = \infty`$). $`B`$ is the total UTF-8 byte count of the training corpus and $`\text{tok}(V)`$ is the total token count after segmentation. The three core parameters map directly to the formula: `order` chooses which order to optimize, `max_vocab_size` sets the vocabulary cap $`K`$ (controlling vocabulary and embedding size), and `min_compression` sets the compression floor $`C`$ (controlling the total token count, i.e., downstream training compute). Omitting `min_compression` leaves compression unconstrained; passing `min_compression` without `max_vocab_size` leaves vocabulary size unbounded; passing both applies dual constraints. See Sections 3.4–3.5 of [algorithm_en.md](algorithm_en.md) for the full derivation.

| Parameter | Default | Description |
| :--- | :--- | :--- |
| `max_vocab_size` | `10000`* | Vocabulary upper bound $`K`$ ($`\lvert V \rvert \le K`$); pass a list (e.g. `[50000, 100000]`) to export multiple sizes in one run—each bit-identical to standalone training. When only `min_compression` is passed, defaults to unbounded (up to the engine's $`2^{20} - 1`$ structural cap) |
| `min_compression` | `None` | Target minimum training compression ratio $`C`$ in UTF-8 bytes/token (must be $`\ge 1.0`$; accepts a list for multi-tier export). Minimizes $`\text{BPB-}n`$ subject to $`B/\text{tok}(V) \geq C`$ while automatically determining optimal vocabulary size; combine with `max_vocab_size` for dual constraints (preserving $`\lvert V \rvert \le K`$ and maximizing compression if infeasible) |
| `max_piece_length` | `36` | Maximum candidate piece length in bytes; `None` or `math.inf` means unlimited |
| `isolate_digits` | `False` | When `True`, forces every Unicode decimal digit into a single-character chunk (LOO statistics then use non-digit chunks as boundaries) |
| `ensure_unicode` | `True` | When `True`, guarantees every multi-byte piece decodes as valid standalone Unicode (no broken half-characters) |
| `special_tokens` | `None` | Special tokens reserved during training (see below) |
| `order` | `1` | Language-model order to optimize: `1` (default) uses standalone 1st-order mode (zero extra dependencies, fastest training, highest compression); an integer $`\ge 2`$ or `'inf'` (requires `any-gram>=0.1.3`) minimizes higher-order $`\text{BPB-}n`$ / $`\text{BPB-}\infty`$ aligned with downstream LLMs |
| `workers` | `1` | Number of shared-memory C++ worker threads (results are strictly deterministic and independent of thread count) |
| `verbose` | `True` | When `True`, prints stage progress logs to `stderr` (each Grow round and Prune stage timings, plus one progress line every 30 s for long-running stages); `False` is completely silent |

*\*`max_vocab_size` defaults to `10000` only when both `max_vocab_size` and `min_compression` are omitted; when only `min_compression` is passed, `max_vocab_size` defaults to unbounded.*

> [!NOTE]
> Because document-level LOO pruning automatically clears overfit/harmful pieces whose removal lowers NLL and iteratively removes dead pieces (`drop_dead`) with zero re-tokenized count, the final vocabulary may be smaller than `max_vocab_size`. Meanwhile, `Trainer` always retains all 256 single-byte fallbacks (an effective floor of `259 + reserved special tokens`), guaranteeing `<unk>`-free lossless encoding of arbitrary text. If you construct a `Tokenizer` directly from a custom vocabulary missing single bytes, unsegmentable input raises a `ValueError` identifying the batch index rather than silently dropping text.

### 3. Reserving Special Token IDs During Training

If you plan to add Chat/FIM control tokens, declare them directly in `Trainer(special_tokens=...)`:

```python
from bytepiece import Trainer, AddedToken

corpus = ['今天天气不错', 'Hello world!']
tokenizer = Trainer(
    max_vocab_size=1000,
    special_tokens=['<|im_start|>', '<|im_end|>', AddedToken('<|endoftext|>', atomic=False)],
).train(corpus, workers=4, verbose=False)

print(tokenizer.special_tokens['<|im_start|>'])  # 3 (fixed right after <pad>/<bos>/<eos>)
```

This has two benefits:
- **Strict vocabulary cap**: Reserved tokens count toward `max_vocab_size` ($`\lvert V \rvert \le K`$), so the final vocabulary won't balloon to `100003+` after registration;
- **Stable IDs across sizes**: When exporting `[100000, 50000]` in one run, control tokens always keep IDs `3, 4, 5...`.

### 4. High-Order Training & Fixed Minimum Compression (`order` / `min_compression`)

The default `order=1` minimizes 1st-order document-level LOO cross-entropy ($`\text{BPB-1}`$) with zero extra dependencies. To align the vocabulary with downstream conditional language modeling (lowering higher-order $`\text{BPB-}n`$ and $`\text{BPB-}\infty`$), install `pip install -U "any-gram>=0.1.3"` and pass `order=6` or `order='inf'` to `Trainer`; `min_compression` works with both `order=1` and high-order modes and accepts lists for multi-tier export:

```python
from bytepiece import Trainer

corpus = [
    '今天天气还行，我们出去散步吧。',
    '今天的天气真好，适合出去散步！',
    '这是一家不错的餐厅，推荐给大家。',
    '这个主意不错，大家都觉得很可行。',
]
tokenizer = Trainer(max_vocab_size=300, order='inf').train(corpus, workers=4, verbose=False)
assert tokenizer.decode(tokenizer.encode('今天天气不错')) == '今天天气不错'
# Or fix minimum compression ratio directly (automatically determining optimal vocab size)
tok_c = Trainer(min_compression=2.0, order='inf').train(corpus, workers=4, verbose=False)
assert tok_c.decode(tok_c.encode('今天天气不错')) == '今天天气不错'
```

Choosing the right mode for your use case:

| Goal | Recommended Call | Behavior |
| :--- | :--- | :--- |
| Fastest training, highest compression, zero extra deps | `Trainer(max_vocab_size=64000)` | Default `order=1`; minimizes $`\text{BPB-1}`$ within $`\lvert V \rvert \le K`$ while clearing single-document overfit pieces |
| Best alignment with downstream LLMs (lowest high-order BPB) | `Trainer(max_vocab_size=64000, order='inf')` | Automatically removes over-glued pieces that hurt context sharing, converging to the optimal subset within $`\lvert V \rvert \le K`$ |
| Fixed training compression (matching LLM token compute budget) | `Trainer(min_compression=4.0, order='inf')` | Minimizes high-order BPB subject to $`B/\text{tok}(V) \geq C`$ while auto-determining vocab size; add `max_vocab_size` for dual constraints |

Every mode outputs the exact same standard BytePiece Unigram tokenizer with unchanged inference speed, file format, and perfect sampling (see [algorithm_en.md](algorithm_en.md) Section 3 for mathematical details).

### 5. Importing an External Frequency Dictionary

If you already have a `{word: count}` dictionary with positive integer counts, pass `drop_dead=True` to `Tokenizer` to eliminate dead Unigram pieces and add all 256 single-byte fallbacks automatically—returning a ready-to-use `Tokenizer` without retraining:

```python
from bytepiece import Tokenizer
import tempfile, os

tok = Tokenizer({'你好': 100, '世界': 80, 'hello': 50}, drop_dead=True)
assert tok.decode(tok.encode('你好世界')) == '你好世界'

with tempfile.TemporaryDirectory() as d:
    path = os.path.join(d, 'external.bpk')
    tok.save(path)
    assert Tokenizer(path).encode('你好世界') == tok.encode('你好世界')
```

---

## 3. Tokenization & Batching (`Tokenizer`)

### 1. Basic Interfaces

```python
from bytepiece import Tokenizer

tok = Tokenizer()  # without arguments, creates a tokenizer containing all 256 single bytes
text = '今天天气不错'

pieces = tok.tokenize(text)          # bytes for normal pieces, original str for registered AddedTokens
ids = tok.encode(text)               # list[int]
ids_iter = tok.encode(text, iter=True)  # lazy iterator
assert tok.decode(ids) == text

first_id = tok.piece_to_id(pieces[0])
assert first_id == ids[0]
assert tok.id_to_piece(first_id) == pieces[0]
assert tok.pieces_to_ids(pieces) == ids
assert tok.ids_to_pieces(ids) == pieces
print(tok.piece_score(pieces[0]))    # log-probability log(p) of the piece
```

Encoding accepts either `str` (normalized to NFC and encoded as UTF-8 automatically) or raw `bytes`. Building a `Tokenizer` directly from an in-memory vocabulary requires a `{piece: count}` dict (`str` or `bytes` keys, positive finite values), and passing an empty dict `{}` yields a tokenizer with only the three built-in meta tokens `0/1/2`.

### 2. Deterministic Viterbi vs. Stochastic Sampling (`alpha`)

- `alpha=-1` (default, or any negative value): deterministic maximum-probability Viterbi path;
- `alpha>=0`: **perfect sampling (Subword Regularization)**—samples strictly from the posterior Boltzmann distribution $`P(w) \propto \exp(\alpha S(w))`$ over all valid segmentations. `alpha=0` samples uniformly over valid segmentations; larger `alpha` concentrates probability on higher-scoring (typically longer/fewer-token) segmentations, useful for data augmentation. `alpha` must be finite; passing `NaN` or `±inf` raises `ValueError`.

```python
from bytepiece import Tokenizer

tok = Tokenizer({b'ab': 10, b'bc': 10, **{bytes([i]): 1 for i in range(256)}})
tok.set_seed(42)
a = tok.encode('abcabc', alpha=0.5)
tok.set_seed(42)
b = tok.encode('abcabc', alpha=0.5)
assert a == b  # reproducible with the same seed
```

### 3. Multithreaded Batching & Zero-Copy Output

```python
from bytepiece import Tokenizer

tok = Tokenizer()
texts = ['今天天气不错', 'Hello world!']

batch_ids = tok.encode_batch(texts, num_threads=4)
batch_pieces = tok.tokenize_batch(texts, num_threads=4)
assert tok.decode_batch(batch_ids) == texts

# Zero-copy NumPy API: avoids creating millions of Python int/list objects
flat_ids, offsets = tok.encode_batch_flat(texts, num_threads=4)
first_doc_ids = flat_ids[offsets[0]:offsets[1]]
assert first_doc_ids.tolist() == batch_ids[0]
```

With `num_threads <= 0` (default `-1`), BytePiece uses all CPU cores and automatically scales down the actual worker count based on total input bytes (small batches incur no idle-thread overhead). In sampling mode, each document derives an independent sub-seed from its batch index, so **batch results are independent of thread count**.

---

## 4. Complete Guide to Special Tokens

### 1. Built-in Meta Tokens & Orthogonal Flags

BytePiece reserves `0=<pad>`, `1=<bos>`, `2=<eos>`. They are **never inserted automatically and never matched literally in input text**; they appear only when you pass `add_bos=True / add_eos=True` or insert them via a template.

Additional registered tokens are governed by two orthogonal switches:
- **`atomic`**: whether the token is matched as an indivisible unit in raw input text;
- **`special`**: whether it is a control token (skipped by `decode(skip_special_tokens=True)` and included in `special_tokens` / `all_special_ids`).

In `AddedToken`, `content`, `lstrip`, `rstrip`, `atomic`, and `special` control actual behavior; `single_word` and `normalized` are accepted solely for signature compatibility with HuggingFace's `AddedToken` and do not alter byte-level matching (input text is always NFC-normalized first).

| `atomic` | `special` | Semantics | Registration |
| :--- | :--- | :--- | :--- |
| `True` | `True` | **Control token**: matched atomically in text, skipped on decode | `add_special_tokens(['<\|im_start\|>'])` |
| `True` | `False` | **Atomic word**: matched atomically in text, kept on decode | `add_tokens(['OpenAI o3'])` |
| `False` | `True` | **Pure structural token**: never matched in text (zero-overhead injection immunity), inserted by ID only, skipped on decode | `add_special_tokens(['<\|eot\|>'], atomic=False)` |
| `False` | `False` | Regular Unigram piece | Learned during training |

```python
from bytepiece import Tokenizer, AddedToken

tok = Tokenizer()
tok.add_special_tokens(['<|im_start|>'])
tok.add_tokens(['OpenAI o3'])
tok.add_special_tokens([AddedToken('<|eot|>', atomic=False)])

c_id = tok.piece_to_id('<|im_start|>')
w_id = tok.piece_to_id('OpenAI o3')
e_id = tok.piece_to_id('<|eot|>')

ids = tok.encode('<|im_start|>OpenAI o3<|eot|>')
assert c_id in ids and w_id in ids and e_id not in ids
assert tok.decode([c_id, w_id, e_id]) == 'OpenAI o3'
assert tok.decode([c_id, w_id, e_id], skip_special_tokens=False) == '<|im_start|>OpenAI o3<|eot|>'
```

### 2. Adding & Updating Rules

- **Accepted inputs**: A single `str` / `AddedToken`, a list (auto-assigns free IDs starting from current `vocab_size`), or a dict `{'<|sp|>': 1000}` (explicit IDs).
- **Whitespace stripping**: `AddedToken('<|sp|>', lstrip=True, rstrip=True)` consumes adjacent ASCII whitespace on the specified side(s) when matched.
- **Idempotency & overwriting**: Re-adding an existing name via a list is a no-op (preserving existing attributes); specifying an existing name in a dict overwrites its ID and attributes. Empty strings or negative IDs raise `ValueError`.
- **ID safety checks**: An explicit ID that is already used by a normal piece, conflicts with a different built-in `0/1/2` token, or is shared by multiple distinct tokens raises `ValueError` without mutating tokenizer state.

### 3. Allowlists, Blocklists & Injection Defense During Encoding

```python
from bytepiece import Tokenizer

tok = Tokenizer()
tok.add_special_tokens(['<a>', '<b>'])
a_id = tok.piece_to_id('<a>')

# 1. Encode as ordinary text (ignore all registered tokens):
assert a_id not in tok.encode('x<a>y', split_special_tokens=True)

# 2. Allowlist: treat only <a> as special; encode <b> as ordinary text:
ids = tok.encode('x<a>y<b>z', allowed_special={'<a>'})
assert a_id in ids

# 3. Blocklist: encountering <b> raises ValueError with token name, byte offset (and batch index):
try:
    tok.encode('x<b>y', disallowed_special={'<b>'})
except ValueError as e:
    print(e)

# 4. Strict anti-injection mode for pretraining corpus cleaning (tiktoken's default behavior):
try:
    tok.encode('x<a>y', allowed_special=set(), disallowed_special='all')
except ValueError:
    print('blocked!')
```

### 4. Default Behavior Compared with Mainstream Libraries

| Behavior | BytePiece | tiktoken | HF `tokenizers` | SentencePiece |
| :--- | :--- | :--- | :--- | :--- |
| Registered control token in input text | Matched atomically by default | **Raises error by default** | Matched atomically | `USER_DEFINED` matched; `CONTROL` not matched |
| Disable atomic matching | `split_special_tokens=True` | `encode_ordinary()` | **Cannot disable** via `add_special_tokens=False` | No runtime switch |
| Default decoding | Skips control tokens | Keeps all literals | Skips control tokens | Drops `CONTROL`, keeps `USER_DEFINED` |

---

## 5. Downstream Training Pipelines

### 1. Pair Templates (`TemplateProcessor`)

In templates, `$A` (or `$0`) denotes the first sequence and `$B` (or `$1`) the second; appending `:1` to a special token assigns it `token_type_ids=1`:

```python
from bytepiece import Tokenizer, TemplateProcessor

tok = Tokenizer()
tok.post_processor = TemplateProcessor(
    single='<bos> $A <eos>',
    pair='<bos> $A <eos> <eos> $B:1 <eos>:1',
)
ids, type_ids = tok.encode_pair('你好', '世界', return_token_type_ids=True)
assert ids[0] == 1 and ids[-1] == 2
assert type_ids[-2] == 1 and type_ids[-1] == 1
```

### 2. Structured Outputs: Truncation, Padding, Offsets & Tensors

Calling `tokenizer(...)` directly enables HuggingFace-style structured outputs:

```python
from bytepiece import Tokenizer

tok = Tokenizer()
batch = tok(
    ['你好', '今天天气真不错呀我们出去玩吧'],
    padding='max_length',
    pad_to_multiple_of=8,
    truncation=True,
    max_length=16,
    return_offsets=True,
    return_tensors='np',  # 'np' or 'pt'
)
print(batch['input_ids'].shape)      # (2, 16)
print(batch['attention_mask'][0])    # '你好' is 6 single-byte tokens: six 1s followed by padding 0s
print(batch['offset_mapping'][0][0]) # [0 1]: char span (0, 1) of the first char (char-level by default, NFC-aligned)
```

- **Truncation switch & side**: Controlled by `Tokenizer(truncation_side='right' | 'left')`. Passing `max_length` directly enables truncation by default; passing `truncation=False` explicitly uses `max_length` only as a padding target without truncating; passing `truncation=True` requires `max_length`.
- **`max_length` includes special tokens**: The length cap includes tokens added by `add_bos/add_eos` and `TemplateProcessor`. Right truncation keeps all special tokens when `max_length >= number of special tokens` and truncates the body; left truncation always keeps the last `max_length` tokens of the full sequence. When `max_length` is smaller than the number of special tokens, both sides strictly take the first/last `max_length` tokens.
- **Sliding-window overflow**: Pass `return_overflowing_tokens=True, stride=4` (requires `0 <= stride < max_length`) to get overlapping windows. With right truncation, the main sequence is the first window and overflow windows advance rightward; with left truncation (matching HuggingFace), the main sequence is the final window and overflow windows step backward.
- **Padding side & pad ID**: Controlled by `Tokenizer(padding_side='right' | 'left', pad_token_id=0)`. Built-in `bos_token_id` / `eos_token_id` are fixed at `1` / `2`; passing any other value raises `ValueError`.
- **Offset type**: `offset_type='char'` (default, spans in the original string) or `'byte'` (UTF-8 byte spans after NFC); any other value raises `ValueError`.

### 3. Fill-in-the-Middle (FIM)

```python
from bytepiece import Tokenizer, FIMProcessor

tok = Tokenizer()
fim = FIMProcessor(format='psm').register(tok)  # also supports format='spm'
ids = tok.encode_fim('def add(a, b):\n    ', 'return c', middle='a + b\n', fim_processor=fim)
print(tok.decode(ids, skip_special_tokens=False))
```

> If `fim_processor` is omitted, `encode_fim` creates a default `FIMProcessor()` and registers `<|fim_prefix|>`, `<|fim_suffix|>`, and `<|fim_middle|>` on the tokenizer (the first call increases `vocab_size` by 3).

### 4. Chat Templates & SFT Assistant Masks (`apply_chat_template`)

Supports HuggingFace-style Jinja2 templates (requires `pip install jinja2`) or Python callables. For SFT training, wrap assistant responses in the native `{% generation %}...{% endgeneration %}` tags to obtain `assistant_masks` that compute loss only on response tokens:

```python
from bytepiece import Tokenizer

tok = Tokenizer()
tok.add_special_tokens(['<|im_start|>', '<|im_end|>'])
tok.chat_template = (
    "{% for m in messages %}<|im_start|>{{ m['role'] }}\n"
    "{% if m['role'] == 'assistant' %}{% generation %}{{ m['content'] }}<|im_end|>\n{% endgeneration %}"
    "{% else %}{{ m['content'] }}<|im_end|>\n{% endif %}{% endfor %}"
    "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}"
)
messages = [
    {'role': 'user', 'content': '你好'},
    {'role': 'assistant', 'content': 'hello'},
]

# Inference: render only up to the start of the assistant turn
prompt_ids = tok.apply_chat_template(messages[:1], add_generation_prompt=True)

# Training: returns input_ids, attention_mask, assistant_masks
out = tok.apply_chat_template(messages, return_assistant_tokens_mask=True)
assert len(out['input_ids']) == len(out['assistant_masks'])
assert sum(out['assistant_masks']) > 0

# If the conversation has only user/system turns (no assistant reply yet), the mask is all zeros;
# ValueError is raised only when the template itself lacks {% generation %} tags.
prompt_out = tok.apply_chat_template(messages[:1], add_generation_prompt=True,
                                     return_assistant_tokens_mask=True)
assert sum(prompt_out['assistant_masks']) == 0
```

### 5. Streaming Incremental Decoding

During autoregressive generation, a multi-byte character may be emitted across several tokens. `IncrementalDecoder` buffers incomplete UTF-8 bytes and emits text only once a full character is available:

```python
from bytepiece import Tokenizer

tok = Tokenizer()
ids = tok.encode('你好世界')
chunks = list(tok.decode_stream(ids))
assert ''.join(chunks) == '你好世界'
```

---

## 6. Model Saving & Ecosystem Integration

### 1. Three Saving Formats

| Method | Contents | Load Speed | Best For |
| :--- | :--- | :--- | :--- |
| `tok.save('x.bpk')` | Vocabulary + raw counts + prebuilt Double-Array Trie + all added tokens (native binary, bit-exact) | **Millisecond (zero-copy `mmap` by default)** | Single-file deployment, large vocabularies |
| `tok.save('x.json')` | Human-readable JSON: `{base64_piece: [id, text, raw_count]}` (vocabulary only; no added/special-token metadata) | Slower (rebuilds Trie on load) | **Inspecting learned pieces and counts in a text editor** (legacy `.model` files remain readable) |
| `tok.save_pretrained(dir, save_hf=True)` | `bytepiece.bpk` + config / post-processor / chat template (optional `tokenizer.json` export) | **Millisecond** | Full distribution & HF ecosystem integration (**recommended**) |

```python
from bytepiece import Tokenizer, TemplateProcessor
import tempfile, os, pickle

tok = Tokenizer({'今天': 100, '天气': 80, '不错': 60}, drop_dead=True)

with tempfile.TemporaryDirectory() as d:
    bpk = os.path.join(d, 'model.bpk')
    tok.save(bpk)
    assert Tokenizer(bpk).to_bytes() == tok.to_bytes()

    js = os.path.join(d, 'model.json')
    tok.save(js)  # open in any text editor to inspect pieces, IDs, and raw counts
    assert Tokenizer(js).to_bytes() == tok.to_bytes()  # lossless count roundtrip, bit-identical scores

    tok.add_special_tokens(['<|im_start|>'])
    tok.post_processor = TemplateProcessor('<bos> $A <eos>')
    tok.save_pretrained(d, save_hf=True)
    loaded = Tokenizer.from_pretrained(d)
    assert loaded.encode('你好') == tok.encode('你好')

# Pickle support: pass directly to multiprocessing DataLoaders / spawn subprocesses
cloned = pickle.loads(pickle.dumps(tok))
assert cloned.encode('你好') == tok.encode('你好')
```

> `.bpk` files are loaded via read-only `mmap` by default (sharing physical pages across processes). Pass `Tokenizer('x.bpk', mmap=False)` to load into regular heap memory instead. Both `.bpk` and JSON preserve the vocabulary's **exact raw integer counts** (queryable via `piece_count()`), so exporting JSON from a `Trainer`, `.bpk`, `pickle`, or JSON yields the exact same file, and deterministic log-score normalization on load keeps pieces, IDs, counts, and log-scores **strictly bit-identical** across `JSON ↔ BPK` round-trips. JSON uses a **one-entry-per-line** layout and stores only the Unigram vocabulary (excluding added tokens and post-processors; use `.bpk` or `save_pretrained` for full checkpoints). When built from float weights or legacy `.bpk` files without counts, the third column falls back to normalized probabilities $`p_w`$, which load seamlessly.

### 2. Exporting to HuggingFace & SentencePiece

```python
from bytepiece import Tokenizer
import tempfile, os

tok = Tokenizer()
tok.add_special_tokens(['<|im_start|>'])
tok.add_tokens(['OpenAI o3'])

hf_tok = tok.to_hf_tokenizer()       # tokenizers.Tokenizer (Unigram + NFC + ByteLevel)
hf_fast = tok.to_transformers()      # transformers.PreTrainedTokenizerFast

with tempfile.TemporaryDirectory() as d:
    hf_path = os.path.join(d, 'tokenizer.json')
    sp_path = os.path.join(d, 'sp.model')
    tok.convert_to_hf(hf_path)
    tok.convert_to_sentencepiece(sp_path)
```

Semantic mapping on export:
- **HuggingFace**: `special=True` becomes `HFAddedToken(special=True)`; `special=False` becomes a regular added token. The main vocabulary maps losslessly via GPT-2 byte-to-Unicode mapping with regex-free `ByteLevel` (newlines are treated as ordinary bytes without extra regex pre-tokenization).
- **SentencePiece**: `atomic=True` maps to `USER_DEFINED`; `atomic=False` maps to `CONTROL`. Exported models enable `byte_fallback` and `split_by_whitespace=False`, so pieces spanning spaces still match atomically (spaces appear as `▁` in the SP vocabulary). Export automatically fills in any missing `<0xXX>` byte pieces up to all 256; non-UTF-8 pieces or pieces whose names collide with `▁` / `<0xXX>` are written as `<unused_i>` placeholders to preserve ID alignment (valid UTF-8 text still round-trips losslessly; note that SP's own engine replaces invalid UTF-8 input bytes with the replacement character `U+FFFD`). Added tokens colliding with reserved names (`<unk>`, `<s>`, `</s>`, `<0xXX>`) raise `ValueError`.

---

## 7. Public API Cheat Sheet

| Name | Purpose |
| :--- | :--- |
| `Trainer(...)` / `train()` | Train a vocabulary and return a `Tokenizer` directly (`list[Tokenizer]` for multiple sizes) |
| `Tokenizer(pieces, drop_dead=...)` / `from_bytes()` / `load_mmap()` / `from_pretrained()` | Load from a count dict (optional dead-piece removal), JSON, binary buffer, or directory |
| `save()` / `to_bytes()` / `save_pretrained()` | Save `.bpk` binary, inspectable JSON vocabularies, or full config directories |
| `encode()` / `encode_pair()` / `encode_batch()` / `encode_batch_flat()` / `set_seed()` | Single, pair, multithreaded batch, and zero-copy NumPy encoding, plus stochastic sampling seed control |
| `tokenize()` / `tokenize_batch()` | Return piece sequences (`bytes` for normal pieces, `str` for Added Tokens) |
| `decode()` / `decode_batch()` / `stream_decoder()` / `decode_stream()` | Batch or streaming incremental decoding |
| `piece_to_id()` / `id_to_piece()` / `pieces_to_ids()` / `ids_to_pieces()` / `piece_score()` / `piece_count()` | Piece/ID lookup, log-probability, and raw-count inspection (`0` if unavailable) |
| `add_special_tokens()` / `add_tokens()` / `get_special_tokens()` / `get_added_tokens()` | Register and query special tokens / atomic words |
| `special_tokens` / `all_special_ids` / `is_special_token_id()` / `vocab_size` | Vocabulary and special-token property queries |
| `AddedToken` / `TemplateProcessor` / `FIMProcessor` | Token flag definitions, single/pair templates, FIM assembly |
| `encode_fim()` / `apply_chat_template()` | FIM encoding, chat rendering, and `assistant_masks` |
| `to_hf_tokenizer()` / `to_transformers()` / `convert_to_hf()` / `convert_to_sentencepiece()` | Export to HuggingFace / SentencePiece ecosystems |
