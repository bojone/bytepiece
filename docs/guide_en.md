[Home](../README_en.md) · **Guide** · [Algorithm](algorithm_en.md) · [Code](implementation_en.md) · [Benchmarks](benchmarks_en.md) · [Models](../models/README_en.md) · [Changelog](CHANGELOG_en.md) · [Tests](../tests/README_en.md) &nbsp;|&nbsp; [中文](guide.md)

# BytePiece User Guide

[Install](#1-installation--quickstart) · [Train](#2-training-guide-trainer) · [Tokenize](#3-tokenization--batching-tokenizer) · [Special-tokens](#4-complete-guide-to-special-tokens) · [Pipelines](#5-downstream-training-pipelines) · [Export](#6-model-saving--ecosystem-integration) · [API](#7-public-api-cheat-sheet)

## 1. Installation & Quickstart

Install via pip (Python 3.8+; the only runtime dependency is `numpy`; building from source requires only a C++17 compiler):

```bash
pip install -U bytepiece
```

<details>
<summary>Optional dependencies and source builds</summary>

| Feature | Installation |
| :--- | :--- |
| Higher-order pruning | `pip install -U "bytepiece[high-order]"` (includes `any-gram>=0.2.0`) |
| Jinja chat templates | `pip install jinja2` |
| Hugging Face JSON | `pip install tokenizers` |
| Transformers adapter | `pip install transformers` |
| SentencePiece export | `pip install sentencepiece protobuf` |

To build from source, run `pip install .` in the repository root. Python callable templates do not require Jinja2.

</details>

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
print([p.decode() for p in tokenizer.ids_to_pieces(ids)])
```

Output (even with just 4 sentences, it segments the phrase into 3 complete words `['今天', '天气', '不错']`):

```text
[264, 265, 263]
今天天气不错
['今天', '天气', '不错']
```

> Train on distinct documents. Repeating the same sentences can turn whole sentences into pieces without adding new contexts. You can also [load a pretrained model](../models/README_en.md).

<details>
<summary>Upgrading from 0.9.x to 1.0.0</summary>

- **Model files are fully compatible**: `1.0.0` loads all `.model` / `.json` / `.bpk` files from `0.6.3`–`0.9.4`, and `.bpk` / `.json` files saved by `1.0.0` load in `0.9.4` with token-for-token identical output; inference APIs have no breaking changes.
- **Two parameter changes**: `Trainer.train()` drops `batch_size` (batching is automatic), and `Tokenizer(..., prune=True)` is renamed to `Tokenizer(..., drop_dead=True)`.
- `order` now selects the language model for pruning, not the old BNLM order. Document-level leave-one-out scoring in 1.0.0 can change training results relative to 0.9.4.

</details>

## 2. Training Guide (`Trainer`)

### 1. Corpus Format: Must Be Re-iterable

Each Grow round reads the corpus. Pass a list or a re-iterable object like the one below, not a one-shot generator. The engine caches normalized text in memory and spills to a temporary file above 4 GB.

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

`max_vocab_size` and `min_compression` set the training budget. `order` and `cache` select the scoring model for pruning. The training objective is:

$$
\min_V \text{BPB-}n(V)\qquad\text{s.t.}\qquad |V|\leq K,\quad B/\text{tok}(V)\geq C
$$

$`V`$ is the vocabulary, $`B`$ the number of UTF-8 bytes in the training text, and $`\text{tok}(V)`$ the resulting token count. Training estimates bits per byte by leaving out one document at a time.

| Parameter | Symbol | Meaning |
| :--- | :--- | :--- |
| `order` | $`n`$ | Default `1` uses the built-in unigram leave-one-out scorer. An integer above 1 or `'inf'` selects any-gram. |
| `cache` | — | Default `True` enables the document-prefix cache for higher-order pruning. Set `False` for the base model of the same version. Ignored at `order=1`. |
| `max_vocab_size` | $`K`$ | Vocabulary cap, including built-in and reserved tokens. The result can be smaller. |
| `min_compression` | $`C`$ | Minimum training B/Tok. Use a finite number of at least 1. This does not constrain held-out text. |

- **Neither set:** the vocabulary cap defaults to 10,000. Setting only `min_compression` removes this default cap, subject to the engine limit of $`2^{20}-1`$.
- **Both set:** if the constraints conflict, the vocabulary cap takes priority. Allow room for 256 bytes, three built-in tokens, and all reserved tokens.
- **Multiple outputs:** two lists pair by position, not by Cartesian product. A scalar or one-element list broadcasts; otherwise the lists must have equal lengths. Passing a list returns a `list[Tokenizer]` in input order.

For example, `max_vocab_size=[32000, 64000]` with `min_compression=[3.5, 4.0]` yields two pairs: `(32000, 3.5)` and `(64000, 4.0)`. See [Algorithm](algorithm_en.md), Section 3.

#### Other training options

| Parameter | Default | Description |
| :--- | :--- | :--- |
| `max_piece_length` | `36` | Maximum candidate piece length in bytes; positive integer or `'inf'` (`'inf'` means unlimited) |
| `isolate_digits` | `0` | `0` imposes no constraint. A positive integer `k` separates ASCII digits `0`–`9` from other characters and caps each digit piece at `k` digits. `'inf'` keeps them separate with only `max_piece_length` limiting piece length. |
| `ensure_unicode` | `True` | When `True`, guarantees every multi-byte piece decodes as valid standalone Unicode (no broken half-characters) |
| `special_tokens` | `None` | Special tokens reserved during training (see below) |
| `workers` | `1` | C++ worker threads. Floating-point reduction order in higher-order scoring can affect close rankings. |
| `verbose` | `True` | When `True`, prints stage progress logs to `stderr` (each Grow round and Prune stage timings, plus one progress line every 30 s for long-running stages); `False` is completely silent |

Pass `workers` and `verbose` to `train()` and the other arguments to `Trainer()`. Each call to `train()` rereads and validates `max_piece_length`, `isolate_digits`, `order` and `cache`.

**Digit chunks and leave-one-out scoring.** For `abc12345def`, `isolate_digits=1` yields `abc / 1 / 2 / 3 / 4 / 5 / def`. Both `2` and `'inf'` yield `abc / 12345 / def`. Leave-one-out (LOO) scoring treats each digit or non-digit chunk as a separate document. With `2`, the trainer learns where to split the digit run, allowing at most two digits per piece.

`max_piece_length`, `isolate_digits` and `order` accept integers in the specified range or the string `'inf'`. `cache` accepts only the booleans `True` and `False`. Invalid values raise `ValueError`.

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

### 4. Choosing a pruning order and budget

Higher-order pruning requires `any-gram>=0.2.0`. On Linux and macOS, any-gram builds its native core with a local C++17 compiler on first use. Install with `pip install -U "bytepiece[high-order]"` or run `pip install ".[high-order]"` from the source directory.

`Trainer(order='inf')` scores deletions with the unbounded-order model and its document-prefix cache by default. Leave-one-out scoring removes the current document from the base counts. The cache can still use frequencies and suffix matches from the observed prefix. It updates after prediction and resets at each document boundary. Set `cache=False` to score with the base model alone.

```python
from bytepiece import Trainer

corpus = [
    '今天天气还行，我们出去散步吧。',
    '今天的天气真好，适合出去散步！',
    '这是一家不错的餐厅，推荐给大家。',
    '这个主意不错，大家都觉得很可行。',
]
trainer = Trainer(max_vocab_size=300, order='inf')
tokenizer = trainer.train(corpus, workers=4, verbose=False)
assert tokenizer.decode(tokenizer.encode('今天天气不错')) == '今天天气不错'
base = Trainer(max_vocab_size=300, order='inf', cache=False)
tok_base = base.train(corpus, workers=4, verbose=False)
assert tok_base.decode(tok_base.encode('今天天气不错')) == '今天天气不错'

trainer = Trainer(min_compression=2.0, order='inf')
tok_c = trainer.train(corpus, workers=4, verbose=False)
assert tok_c.decode(tok_c.encode('今天天气不错')) == '今天天气不错'
```

All three configurations rank merges by unigram gain. With only `min_compression` set, once the compression target is reached the stopping probe uses the base leave-one-out cost at the requested order. `cache` affects only the subsequent higher-order deletion scores, for up to two pruning rounds. The trainer’s in-memory buffer for rereading the corpus is independent of this option.

Each run returns a standard `Tokenizer`. The `.bpk` file stores the final vocabulary. Tokenization, sampling and decoding require only BytePiece. The pruning and evaluation cache settings can be chosen independently; see the [pruning comparison](benchmarks_en.md#21-higher-order-pruning).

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

## 3. Tokenization & Batching (`Tokenizer`)

### 1. Basic Interfaces

```python
from bytepiece import Tokenizer

tok = Tokenizer()  # without arguments, creates a tokenizer containing all 256 single bytes
text = '今天天气不错'

pieces = tok.tokenize(text)  # bytes for normal pieces, str for added tokens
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

`alpha` is inverse temperature. During sampling the probability of a path $`w`$ is proportional to $`\exp(\alpha S(w))`$, where $`S(w)`$ is its log score.

| `alpha` | Behavior |
| :--- | :--- |
| Negative (default `-1`) | Deterministic Viterbi decoding: choose a highest-scoring path. |
| `0` | Sample uniformly over all valid segmentations. |
| Positive | Sample by score. Larger values favor higher-scoring paths. |

`alpha` must be finite. `NaN` and `±inf` raise `ValueError`.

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

## 4. Complete Guide to Special Tokens

### 1. Built-in Meta Tokens & Orthogonal Flags

BytePiece reserves `0=<pad>`, `1=<bos>`, `2=<eos>`. They are **never inserted automatically and never matched literally in input text**; they appear only when you pass `add_bos=True / add_eos=True` or insert them via a template.

Additional registered tokens are governed by two orthogonal switches:
- **`atomic`**: whether the token is matched as an indivisible unit in raw input text;
- **`special`**: whether it is a control token (skipped by `decode(skip_special_tokens=True)` and included in `special_tokens` / `all_special_ids`).

In `AddedToken`, `content`, `lstrip`, `rstrip`, `atomic`, and `special` control actual behavior; `single_word` and `normalized` are accepted solely for signature compatibility with HuggingFace's `AddedToken` and do not alter byte-level matching (input text is always NFC-normalized first).

| `atomic` | `special` | Match in text | Default decode | Use |
| :--- | :--- | :--- | :--- | :--- |
| `True` | `True` | Yes | Skip | Control token |
| `True` | `False` | Yes | Keep | Atomic piece |
| `False` | `True` | No | Skip | ID-only control token |
| `False` | `False` | No | Keep | Ordinary model piece |

For an end marker that only the template can insert, use `atomic=False, special=True`. Typing the literal marker in user text will not produce its control ID.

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
literal = tok.decode([c_id, w_id, e_id], skip_special_tokens=False)
assert literal == '<|im_start|>OpenAI o3<|eot|>'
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

# 3. Errors identify the blocked token, byte offset and batch index.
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

| Library | Control token in text | Disable atomic matching | Default decode |
| :--- | :--- | :--- | :--- |
| BytePiece | Matched atomically by default | `split_special_tokens=True` | Skips control tokens |
| tiktoken | **Raises error by default** | `encode_ordinary()` | Keeps all literals |
| HF `tokenizers` | Matched atomically | **Cannot disable** via `add_special_tokens=False` | Skips control tokens |
| SentencePiece | `USER_DEFINED` matched; `CONTROL` not matched | No runtime switch | Drops `CONTROL`, keeps `USER_DEFINED` |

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
print(batch['attention_mask'][0])     # Six ones, then padding zeros
print(batch['offset_mapping'][0][0])  # [0 1]: first character span
```

- **Truncation switch & side**: Controlled by `Tokenizer(truncation_side='right' | 'left')`. Passing `max_length` directly enables truncation by default; passing `truncation=False` explicitly uses `max_length` only as a padding target without truncating; passing `truncation=True` requires `max_length`.
- **`max_length` includes special tokens**: The length cap includes tokens added by `add_bos/add_eos` and `TemplateProcessor`. Right truncation keeps all special tokens when `max_length >= number of special tokens` and truncates the body; left truncation always keeps the last `max_length` tokens of the full sequence. When `max_length` is smaller than the number of special tokens, both sides strictly take the first/last `max_length` tokens.
- **Sliding-window overflow**: Pass `return_overflowing_tokens=True, stride=4` (requires `0 <= stride < max_length`) to get overlapping windows. With right truncation, the main sequence is the first window and overflow windows advance rightward; with left truncation (matching HuggingFace), the main sequence is the final window and overflow windows step backward.
- **Padding and masks**: `padding_side` selects left or right padding. The default `pad_token_id` is `0`. Each `attention_mask` row matches the corresponding `input_ids` row, with `1` for actual tokens and `0` for padding. Unpadded rows can differ in length, and an empty sequence has mask `[]`. The built-in `bos_token_id` and `eos_token_id` are fixed at `1` and `2`.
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
    "{% if m['role'] == 'assistant' %}"
    "{% generation %}{{ m['content'] }}<|im_end|>\n{% endgeneration %}"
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

# Without an assistant reply, the mask contains only zeros.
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

## 6. Model Saving & Ecosystem Integration

### 1. Three Saving Formats

| Format | Contents | Use |
| :--- | :--- | :--- |
| `.bpk` | Vocabulary, counts, prebuilt Trie, and added tokens. | Single-file deployment with `mmap`. |
| `.json` | Readable vocabulary and counts, without added-token metadata. | Inspect pieces; loading rebuilds the Trie. |
| `save_pretrained()` | Binary model, configuration, post-processor, and chat template. | Distribute the directory. Use `save_hf=True` to include HF JSON. |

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
    assert Tokenizer(js).to_bytes() == tok.to_bytes()

    tok.add_special_tokens(['<|im_start|>'])
    tok.post_processor = TemplateProcessor('<bos> $A <eos>')
    tok.save_pretrained(d, save_hf=True)
    loaded = Tokenizer.from_pretrained(d)
    assert loaded.encode('你好') == tok.encode('你好')

# Pickle support: pass directly to multiprocessing DataLoaders / spawn subprocesses
cloned = pickle.loads(pickle.dumps(tok))
assert cloned.encode('你好') == tok.encode('你好')
```

**Mapping and memory.** `Tokenizer('x.bpk')` maps the file read-only by default, allowing processes to share physical pages. Use `Tokenizer('x.bpk', mmap=False)` to read it into regular memory. If you pass your own `mmap` object to `Tokenizer.from_bytes()`, release the tokenizers using it before closing the mapping.

**Counts and scores.** Both `.bpk` and JSON preserve the original integer training counts, available via `piece_count()`. JSON stores one entry per line and reconstructs log scores from counts on load. For floating-point weights and older models without counts, the third column stores the normalized probability $`p_w`$. JSON contains only the Unigram vocabulary. Use `.bpk` to include added tokens, or `save_pretrained()` to include the post-processor configuration as well.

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
