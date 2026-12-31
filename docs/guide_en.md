[Home](../README_en.md) · **Guide** · [Algorithm](algorithm_en.md) · [Implementation](implementation_en.md) · [Benchmarks](benchmarks_en.md) · [Models](../models/README_en.md) · [Changelog](CHANGELOG_en.md) · [Tests](../tests/README_en.md) &nbsp;|&nbsp; [中文](guide.md)

# BytePiece User Guide

[Install](#1-installation-and-quickstart) · [Train](#2-training-a-vocabulary-trainer) · [Tokenize](#3-tokenization-and-batching-tokenizer) · [Special tokens](#4-special-and-added-tokens) · [Pipelines](#5-downstream-training-pipelines) · [Save and export](#6-saving-loading-and-exporting) · [API](#7-api-reference)

## 1. Installation and quickstart

BytePiece 1.0.2 requires Python 3.8 or later. The only runtime dependency for the core features is `numpy`. Install with pip:

```bash
pip install -U bytepiece
```

<details>
<summary>Optional dependencies and source builds</summary>

| Feature | Installation |
| :--- | :--- |
| Higher-order pruning | `pip install -U "bytepiece[high-order]"` (includes `any-gram>=0.2.0`) |
| Jinja2 chat templates | `pip install jinja2` |
| Hugging Face JSON export | `pip install "tokenizers<1"` |
| Transformers adapter | `pip install transformers "tokenizers<1"` |
| SentencePiece model export | `pip install sentencepiece protobuf` |

To build from source, install a C++17 compiler and run `pip install .` in the repository root. You can skip Jinja2 if you write your chat template as a Python function.

</details>

Train a tokenizer on four sentences, then use it to encode a new sentence. `encode()` returns token IDs, `decode()` converts the IDs back to text, and `ids_to_pieces()` shows the piece for each ID:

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

The three lines show the token IDs, the decoded sentence, and the text of each of the three pieces:

```text
[264, 265, 263]
今天天气不错
['今天', '天气', '不错']
```

> Choose documents that cover a variety of contexts. Duplicating sentences increases their counts without adding new contexts, so the model may learn entire sentences as single pieces. You can also [load a pretrained model](../models/README_en.md).

<details>
<summary>Upgrading from 0.9.x to 1.0.0</summary>

- **Loading models:** `1.0.0` can read `.model`, `.json`, and `.bpk` files from `0.6.3` through `0.9.4`. Version `0.9.4` can also read `.bpk` and `.json` files saved by `1.0.0` and produce the same token IDs. The inference API is backward compatible.
- **Updating calls:** Remove `batch_size` from calls to `Trainer.train()`. The trainer batches documents automatically. Replace `Tokenizer(..., prune=True)` with `Tokenizer(..., drop_dead=True)`.
- **Retraining:** `order` now specifies the language model order for pruning. It has a different meaning from the old BNLM parameter of the same name. Version `1.0.0` uses leave-one-document-out scoring by default, so training results may differ from those in `0.9.4`.

</details>

## 2. Training a vocabulary (`Trainer`)

### 2.1 Re-iterable corpora

Pass `train()` a list or another re-iterable collection, one document per item. BytePiece normalizes `str` to NFC before encoding it as UTF-8 and uses `bytes` as supplied. By default, pieces can span spaces and line breaks but cannot cross document boundaries.

Each round of Grow scans the corpus. The trainer caches up to 4 GiB of input bytes in memory, then tries to move the cache to a temporary file. If that fails, it rereads the input. Every pass must therefore yield the same corpus from the beginning. A one-shot generator raises `TypeError`. Here, `JsonlCorpus.__iter__()` reopens the file on each pass and yields the `text` field from each line:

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

### 2.2 Training budgets and parameters

Choose a budget for your application. `max_vocab_size` caps the vocabulary size. `min_compression` limits training sequence length through the average number of bytes per token (B/Tok). Suppose vocabulary $`V`$ encodes the $`B`$ bytes of the processed training corpus as $`T`$ tokens. The two budgets are

$$
|V|\le K,\qquad \left(\frac{B}{T}\ge C\iff T\le\frac{B}{C}\right).
$$

For example, a target of at least 4 B/Tok on 12 million bytes corresponds to at most 3 million tokens. For a fixed input, a higher B/Tok means a shorter sequence. Bits per byte (BPB) measures prediction cost, where lower is better. Pruning uses leave-one-document-out (LOO) statistics to estimate deletion costs. Evaluate the final vocabulary on an independent held-out set to measure generalization.

| Parameter | Symbol | Meaning |
| :--- | :--- | :--- |
| `max_vocab_size` | $`K`$ | A positive integer that caps the vocabulary size, including built-in and reserved tokens. The final vocabulary can be smaller. |
| `min_compression` | $`C`$ | Target minimum B/Tok on the training corpus. Use a finite number of at least 1. The corresponding token budget, $`B/C`$, applies only to the training corpus. |
| `order` | $`n`$ | The default, `1`, uses the built-in unigram LOO scorer. An integer from `2` through `2**31 - 1` selects a finite order and `'inf'` selects unbounded order. Both use any-gram. |
| `cache` | — | The default, `True`, enables the document-prefix cache for higher-order pruning. Set `False` to use only the base model from the same version. This setting has no effect at `order=1`. |

- **Default budget:** Omitting both parameters sets a vocabulary cap of 10,000. With only `min_compression` set, the trainer chooses the vocabulary size. Grow can hold up to $`2^{20}-1`$ ordinary pieces.
- **Conflicting budgets:** The trainer prioritizes the vocabulary cap, then tries to meet the B/Tok target. It keeps all 256 single-byte pieces, three built-in tokens, and all reserved tokens even if the cap is smaller. Pruning estimates the change in token count. To measure the actual B/Tok, retokenize whole documents.
- **Multiple budgets:** Lists pair by position and must have equal lengths unless one argument is a scalar or a one-element list, which applies to every budget. With a list or tuple, `train()` returns a `list[Tokenizer]` in input order, even for one budget. Scalars yield a single `Tokenizer`.

For example, `max_vocab_size=[32000, 64000]` and `min_compression=[3.5, 4.0]` specify two budgets: `(32000, 3.5)` and `(64000, 4.0)`. See [Algorithm §3](algorithm_en.md#3-grow-and-prune).

#### Other training options

| Parameter | Default | Description |
| :--- | :--- | :--- |
| `max_piece_length` | `36` | Maximum candidate piece length in bytes. Use a positive integer or `'inf'` for no limit. |
| `isolate_digits` | `0` | `0` treats digits like any other input. A positive integer `k` separates ASCII digits `0`–`9` from the rest of the text and limits each digit piece to `k` digits. `'inf'` keeps digits separate but leaves `max_piece_length` as the only length limit. |
| `ensure_unicode` | `True` | When enabled, every multibyte piece in the final vocabulary is valid UTF-8 on its own. A single-byte piece can still represent part of a character. |
| `special_tokens` | `None` | Special tokens to reserve during training. See the next section. |
| `workers` | `1` | Number of C++ worker threads, capped at 64. A nonpositive value uses the logical CPU count, subject to the same cap. In higher-order scoring, the order of floating-point additions can affect the ranking of candidates with similar scores. |
| `verbose` | `True` | Report elapsed time to `stderr` after each round of Grow and each budget's Prune stage. Longer stages report progress about every 30 seconds. Set `False` to disable logging. |

Pass `workers` and `verbose` to `train()` and the remaining arguments to `Trainer()`. Each call to `train()` rechecks `max_piece_length`, `isolate_digits`, `order`, and `cache`. The first three accept integers in the ranges above or the string `'inf'`. `cache` accepts only the booleans `True` and `False`. Invalid values raise `ValueError`.

**Digit runs and LOO scoring.** Chunk boundaries determine where the trainer must split the input. Length limits determine which pieces it can learn within a chunk. For `abc12345def`, `isolate_digits=1` yields `abc / 1 / 2 / 3 / 4 / 5 / def`. Both `2` and `'inf'` yield `abc / 12345 / def`. With `2`, the trainer learns where to split `12345`, allowing up to two digits per piece. LOO scoring treats each chunk as a separate document.

### 2.3 Reserving special token IDs

If your chat template or fill-in-the-middle (FIM) task needs control tokens, reserve their IDs with `Trainer(special_tokens=...)`:

```python
from bytepiece import Trainer, AddedToken

corpus = ['今天天气不错', 'Hello world!']
tokenizer = Trainer(
    max_vocab_size=1000,
    special_tokens=['<|im_start|>', '<|im_end|>', AddedToken('<|endoftext|>', atomic=False)],
).train(corpus, workers=4, verbose=False)

print(tokenizer.special_tokens['<|im_start|>'])  # 3 (fixed right after <pad>/<bos>/<eos>)
```

The trainer deducts the reserved slots from `max_vocab_size` before assigning IDs to ordinary pieces. The three tokens in the list above receive IDs `3`, `4`, and `5` in order. They keep those IDs across both vocabularies if you request `[100000, 50000]` in one run. Registering the same three new tokens after the vocabulary already has `100000` entries would bring the total to `100003`.

Reservation affects only the budget and ID assignments. During training, the trainer treats literal occurrences of these tokens as ordinary text. At encoding time, `atomic` controls whether they match as a unit (see [Section 4](#4-special-and-added-tokens)).

### 2.4 Choosing a pruning order and budget

The default, `order=1`, scores pieces using their counts in each document. To account for context, install `any-gram>=0.2.0` with `pip install -U "bytepiece[high-order]"` or run `pip install ".[high-order]"` in the source directory. On Linux, Windows and macOS, install a matching any-gram wheel to use the prebuilt engine. Building from source requires a C++17 compiler.

For higher-order pruning, a finite-order base model uses up to $`n-1`$ preceding tokens. At unbounded order (`order='inf'`), it considers all matching suffixes of the context. Leave-one-document-out scoring removes the current document's contribution to the base counts. By default, `cache=True` also uses token frequencies and suffix matches from the observed prefix. The document-prefix cache updates after each prediction and resets between documents. Set `cache=False` to use the base model alone.

If any-gram fitting or scoring fails, `train()` raises a `RuntimeError` identifying the growth probe or pruning stage. `verbose=False` suppresses only progress messages.

The first two runs below use the same vocabulary cap, first with the cache enabled and then with it disabled. The third sets only a minimum B/Tok and lets the trainer choose the vocabulary size:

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

- **Grow:** All three runs rank adjacent pairs by the unigram gain from merging them. `max_vocab_size` sets the threshold for moving to Prune. With only `min_compression` set, once B/Tok reaches the target, the trainer compares the base model's LOO cost at the requested order across rounds to decide when to stop growing.
- **Prune:** The trainer estimates how splitting each candidate would change prediction cost and token count, then selects pieces to remove within the budget. `cache` affects only higher-order deletion scoring (up to two rounds). Corpus caching is independent of this setting.

All three runs return a standard `Tokenizer`. The `.bpk` file stores the final unigram vocabulary. Tokenization, sampling, and decoding require only BytePiece.

**How should I choose `cache` for higher-order pruning?** For shorter token sequences, start with the default `cache=True`. For lower BPB under the uncached base model, start with `cache=False`. The pruning and evaluation settings are independent. When comparing vocabularies, keep the held-out set, evaluation order and evaluation cache setting fixed. See the [pruning comparison](benchmarks_en.md#21-higher-order-pruning). For a downstream model, compare the two vocabularies under the same training budget.

### 2.5 Importing an external frequency table

You can build a `Tokenizer` directly from a `{piece: count}` dictionary. Use `str` or `bytes` keys and positive finite values. BytePiece encodes `str` keys directly as UTF-8 and sums the counts for keys with identical bytes.

If all counts are positive integers, you can set `drop_dead=True`. The tokenizer fills in all 256 single-byte pieces and removes multibyte pieces with a count of 1. It then repeatedly applies Viterbi to each vocabulary entry, removing unused pieces and redistributing their counts to the shorter pieces that replace them:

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

## 3. Tokenization and batching (`Tokenizer`)

### 3.1 Pieces, IDs and text

`Tokenizer()` provides all 256 single-byte pieces in addition to the three built-in tokens. If you pass a dictionary, the tokenizer uses only the ordinary pieces you supply by default. Thus `Tokenizer({})` has only the three built-in tokens. Encoding raises `ValueError` if the vocabulary cannot cover the input.

`tokenize()` returns a sequence of pieces, and `encode()` returns the corresponding list of token IDs. With `iter=True`, you get an iterator over the encoded result. The following example checks that the two representations agree:

```python
from bytepiece import Tokenizer

tok = Tokenizer()  # without arguments, creates a tokenizer containing all 256 single bytes
text = '今天天气不错'

pieces = tok.tokenize(text)  # bytes for normal pieces, str for added tokens
ids = tok.encode(text)               # list[int]
ids_iter = tok.encode(text, iter=True)  # iterator over the encoded IDs
assert tok.decode(ids) == text

first_id = tok.piece_to_id(pieces[0])
assert first_id == ids[0]
assert tok.id_to_piece(first_id) == pieces[0]
assert tok.pieces_to_ids(pieces) == ids
assert tok.ids_to_pieces(ids) == pieces
print(tok.piece_score(pieces[0]))    # log-probability log(p) of the piece
```

- **Encoding:** BytePiece normalizes `str` to NFC and encodes it as UTF-8. It uses `bytes` as supplied. Each matched atomic token creates a boundary: the tokenizer segments ordinary text on either side separately. Spaces and line breaks alone do not create boundaries.
- **Lookup:** Ordinary pieces are `bytes`; built-in and registered tokens are `str`. `piece_to_id()` distinguishes them by type. `piece_score()` and `piece_count()` accept only ordinary pieces and return the log probability and original count, respectively.
- **Decoding:** By default, `decode()` skips special tokens, joins the remaining bytes, and decodes them as UTF-8 into a `str`. Ordinary strings round-trip to their NFC form. Invalid bytes are ignored by default (`errors='ignore'`). To preserve arbitrary input bytes, use `pieces = tok.tokenize(data, split_special_tokens=True)` followed by `b''.join(pieces)`.

### 3.2 Deterministic tokenization and sampling (`alpha`)

A negative `alpha` selects deterministic Viterbi segmentation. A nonnegative value sets the inverse temperature for sampling. The probability of sampling a path $`w`$ is proportional to $`\exp(\alpha S(w))`$, where $`S(w)`$ is the sum of the log probabilities of its pieces.

| `alpha` | Behavior |
| :--- | :--- |
| Negative (default `-1`) | Choose a highest-scoring path deterministically. |
| `0` | Sample uniformly over all valid segmentations. |
| Positive | Sample by path score. Larger values concentrate more probability on high-scoring paths. |

`alpha` must be finite. `NaN` and `±inf` raise `ValueError`. To reproduce a sample, reset the seed with `set_seed()` and use the same input and parameters:

```python
from bytepiece import Tokenizer

tok = Tokenizer({b'ab': 10, b'bc': 10, **{bytes([i]): 1 for i in range(256)}})
tok.set_seed(42)
a = tok.encode('abcabc', alpha=0.5)
tok.set_seed(42)
b = tok.encode('abcabc', alpha=0.5)
assert a == b  # reproducible with the same seed
```

### 3.3 Multithreaded batches and zero-copy output

`encode_batch()` returns a list of token IDs per input, and `tokenize_batch()` returns a list of pieces per input. Both preserve input order. For NumPy, `encode_batch_flat()` returns two array views directly over the output buffers:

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

`flat_ids` contains the concatenated token IDs (`int32`). `offsets` (`int64`) gives the starting index of each input in that array, followed by the total number of tokens. Input `i` corresponds to `flat_ids[offsets[i]:offsets[i+1]]`. These offsets count tokens. For character or byte spans in the text, see [Section 5](#5-downstream-training-pipelines).

With `num_threads <= 0` (default `-1`), the CPU core count sets the thread limit. The number of inputs and their total size in bytes also limit how many threads run. For sampling, BytePiece derives a seed for each input from its index in the batch. With the same seed and input order, changing the thread count yields the same results.

## 4. Special and added tokens

### 4.1 Built-in tokens and two independent flags

BytePiece reserves `0=<pad>`, `1=<bos>`, and `2=<eos>`. By default, encoding neither inserts these tokens nor matches their literal text. To add sequence boundaries, use `add_bos=True`, `add_eos=True`, or a template. Batch padding uses `<pad>` by default.

For additional registered tokens, `atomic` and `special` control matching and decoding independently:

- **`atomic=True`:** Match the UTF-8 bytes of `content` as a unit during encoding. If several allowed tokens match at the same position, the longest match wins.
- **`special=True`:** Include the token in `special_tokens` and `all_special_ids`. `decode()` skips it by default. Pass `skip_special_tokens=False` to keep its literal text.

| `atomic` | `special` | Match as a unit | Default decoding | Use |
| :--- | :--- | :--- | :--- | :--- |
| `True` | `True` | Yes | Skip | Control token recognized in text |
| `True` | `False` | Yes | Keep | Name or phrase to keep intact |
| `False` | `True` | No | Skip | Control token inserted by ID only |
| `False` | `False` | No | Keep | Token inserted by ID only and kept on decoding |

For an end marker that only a template should insert, use `atomic=False, special=True`. If a user types the marker, the tokenizer segments it into ordinary pieces without producing the control token's ID. The following example compares three ways to register tokens:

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

### 4.2 Adding and updating rules

- **Flags:** For strings, `add_special_tokens()` defaults to `atomic=True, special=True`, and `add_tokens()` to `atomic=True, special=False`. An `AddedToken` instance supplies its own flags. `single_word` and `normalized` are accepted for Hugging Face compatibility and have no effect on byte matching.
- **IDs:** For a single `str`, an `AddedToken`, or a list, BytePiece assigns free IDs starting at the current `vocab_size` and skips names already registered. A dictionary such as `{'<|sp|>': 1000}` sets IDs explicitly and replaces the ID and attributes of any token with the same name.
- **Whitespace:** `AddedToken('<|sp|>', lstrip=True, rstrip=True)` strips adjacent ASCII whitespace on the left and right of a match. Stripped whitespace falls outside the token's span and is lost on decoding.
- **Conflicts:** Names must be nonempty. IDs must be nonnegative and unique across ordinary pieces and registered tokens. Only the corresponding built-ins may use IDs `0`, `1`, and `2`. Violations raise `ValueError` and leave existing registrations intact.

### 4.3 Allowing, blocking or treating a symbol as text

These options apply to all registered tokens with `atomic=True`, including those with `special=False`. Use `split_special_tokens=True` to treat literals as ordinary text, `allowed_special` to recognize only selected tokens, or `disallowed_special` to reject input on a match. At a given position, a blocked match takes precedence.

The exception identifies the token and its zero-based byte offset. Batch calls also report the input's index in the batch. For `str`, offsets count UTF-8 bytes after NFC normalization. For `bytes`, they count the original bytes.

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

# 3. Errors identify the blocked token and byte offset. Batch calls also report the input index.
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

### 4.4 Defaults across tokenizers

| Library | Registered token in the input | Control over atomic matching | Default decoding |
| :--- | :--- | :--- | :--- |
| BytePiece | Matches tokens with `atomic=True` as units | `split_special_tokens=True` disables matching | Skips special tokens |
| tiktoken | Raises an exception for a special token | `encode_ordinary()` treats input as ordinary text | Keeps the literal text |
| Hugging Face `tokenizers` | Matches registered tokens as units | `add_special_tokens=False` only disables insertion during post-processing | Skips special tokens |
| SentencePiece | Matches `USER_DEFINED` but not `CONTROL` | No runtime switch | Skips `CONTROL`, keeps `USER_DEFINED` |

## 5. Downstream training pipelines

### 5.1 Pair templates (`TemplateProcessor`)

`single` and `pair` specify how to assemble one sequence or a pair of sequences. `$A` (or `$0`) stands for the first sequence and `$B` (or `$1`) for the second. Each sequence or special token has type ID `0` by default. Append `:1` to assign type ID `1`. Here the second sequence and the final `<eos>` have type ID `1`. Pass `return_token_type_ids=True` to get both token IDs and type IDs:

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

### 5.2 Truncation, padding, offsets and tensors

Pass a list of texts to `tokenizer(...)` to get a dictionary with `input_ids` and `attention_mask` by default. This example truncates or pads each row to 16 tokens and requests the input span of each token with `return_offsets=True`. Use `return_tensors='np'` for NumPy arrays or `'pt'` for PyTorch tensors:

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

**Reading offsets.** Each entry in `offset_mapping` corresponds to one token ID in `input_ids`. Spans are zero-based and include the start but exclude the end. Tokens inserted by a template, added sequence markers, and padding positions all have the span `(0, 0)`.

| Input | `offset_type='char'` (default) | `offset_type='byte'` |
| :--- | :--- | :--- |
| `str` | Character span in the original string | UTF-8 byte span after NFC normalization |
| `bytes` | Original byte span | Original byte span |

In the example, `Tokenizer()` encodes each of the three UTF-8 bytes of `你` separately. All three tokens have the character span `(0, 1)`. Their byte spans are `(0, 1)`, `(1, 2)`, and `(2, 3)`. Other values of `offset_type` raise `ValueError`. When NFC composes several characters into one, the character span covers the entire source range. Reordered combining marks in the same alignment block share a span.

For offsets or response masks, use `TemplateProcessor` or omit post-processing. A custom function returns IDs alone, with no information about their origins. Requesting offsets in this case raises `ValueError`. A custom function processes the full sequence before truncation to `max_length`.

**Controlling sequence length.**

- **Truncation:** Passing `max_length` enables truncation by default. `truncation=True` requires `max_length`. With `truncation=False`, you can still use `max_length` as a padding target.
- **Direction and markers:** `max_length` includes markers inserted by `add_bos`, `add_eos`, and `TemplateProcessor`. For single sequences without sliding windows, right truncation (the default, `truncation_side='right'`) reserves space for these markers first. If the markers alone exceed the limit, it keeps the first `max_length` tokens of the full sequence. Left truncation (`'left'`) always keeps the last `max_length` tokens.
- **Sliding windows:** `return_overflowing_tokens=True, stride=4` splits the full sequence into windows that overlap by 4 tokens. This requires `0 <= stride < max_length`. Right truncation moves forward from the first window; left truncation moves backward from the last. The starting window becomes the main sequence. `overflowing_tokens` holds the IDs for the remaining windows.
- **Padding and masks:** `padding_side` selects left or right padding. `pad_token_id` defaults to `0`; `bos_token_id` and `eos_token_id` are fixed at `1` and `2`. In `attention_mask`, `1` marks an actual token and `0` marks padding. Unpadded rows can differ in length, and an empty sequence has mask `[]`. Tensor output requires equal row lengths.

### 5.3 Fill-in-the-middle (FIM)

`encode_fim()` takes a prefix, a suffix, and optional middle text. It inserts markers according to the format specified by `FIMProcessor` and encodes the result. This example uses `psm` and keeps the markers when decoding so you can see the order of the segments:

```python
from bytepiece import Tokenizer, FIMProcessor

tok = Tokenizer()
fim = FIMProcessor(format='psm').register(tok)  # also supports format='spm'
ids = tok.encode_fim('def add(a, b):\n    ', 'return c', middle='a + b\n', fim_processor=fim)
print(tok.decode(ids, skip_special_tokens=False))
```

> If you omit `fim_processor`, `encode_fim()` uses the default `FIMProcessor()` and registers `<|fim_prefix|>`, `<|fim_suffix|>`, and `<|fim_middle|>` on the current tokenizer. If all three tokens are new, the first call increases `vocab_size` by 3.

### 5.4 Chat templates and SFT response masks (`apply_chat_template`)

`apply_chat_template()` renders a list of messages using a Jinja2 template (`pip install jinja2`) or a Python callable. It returns token IDs by default. Pass `tokenize=False` to inspect the rendered text.

For supervised fine-tuning (SFT), use `assistant_masks` to select the response tokens that contribute to the loss. Requesting a mask requires a Jinja2 template. Wrap responses in `{% generation %}...{% endgeneration %}` and pass `return_assistant_tokens_mask=True` when encoding. The mask aligns with `input_ids`: `1` marks tokens that overlap a nonempty response span and `0` marks the rest. Pass `return_offsets=True` to also receive `offset_mapping`. Character and byte offsets yield the same mask. This example also marks the final `<|im_end|>` and newline with `1`:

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

# This prompt has no reply, so the marked response spans are empty and the mask is all zeros.
prompt_out = tok.apply_chat_template(messages[:1], add_generation_prompt=True,
                                     return_assistant_tokens_mask=True)
assert sum(prompt_out['assistant_masks']) == 0
```

### 5.5 Incremental decoding

During generation, the UTF-8 bytes of one character can span several tokens. Pass the stream of token IDs to `decode_stream()`. Its `IncrementalDecoder` buffers incomplete trailing byte sequences until it can emit a full character. If the stream ends with an incomplete sequence, the default error policy is `errors='replace'`:

```python
from bytepiece import Tokenizer

tok = Tokenizer()
ids = tok.encode('你好世界')
chunks = list(tok.decode_stream(ids))
assert ''.join(chunks) == '你好世界'
```

## 6. Saving, loading and exporting

### 6.1 Three ways to save a tokenizer

| Save with | Contents | Use case |
| :--- | :--- | :--- |
| `save('x.bpk')` | Ordinary pieces, scores, counts, a prebuilt trie, and registered tokens | Single-file deployment with `mmap` loading by default |
| `save('x.json')` | Ordinary pieces, token IDs, and counts or probabilities | Vocabulary inspection; the trie is rebuilt on load |
| `save_pretrained()` | `bytepiece.bpk` and `tokenizer_config.json`, including `TemplateProcessor` settings and a string chat template | Model distribution as a directory; `save_hf=True` also writes a Hugging Face `tokenizer.json` |

The example first saves and reloads the ordinary pieces, then registers a token, configures a template, and restores the tokenizer from a directory with `from_pretrained()`. The `save_hf=True` option uses the `ByteLevel` pre-tokenizer from `tokenizers` 0.x. Install `tokenizers<1`.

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
    del loaded

# Pickle support: pass directly to multiprocessing DataLoaders / spawn subprocesses
cloned = pickle.loads(pickle.dumps(tok))
assert cloned.encode('你好') == tok.encode('你好')
```

**Mapping and memory.** `Tokenizer('x.bpk')` maps the file read-only by default, so processes can share physical pages. Use `Tokenizer('x.bpk', mmap=False)` to read the file into regular memory. `from_pretrained()` also maps `bytepiece.bpk` in the model directory. Some file systems require mappings to be closed before deleting a file. Release the tokenizer before leaving the temporary directory, as shown above. If you pass your own `mmap` object to `Tokenizer.from_bytes()`, release all tokenizers using it before closing the mapping.

**Counts and scores.** Both `.bpk` and BytePiece JSON preserve the original integer training counts, available via `piece_count()`. Each line in the JSON object uses the Base64 encoding of a piece's bytes as its key. The value contains the token ID, readable text, and count, in that order. Loading reconstructs log scores from the counts. For floating-point weights or older models without counts, the third field stores the normalized probability $`p_w`$.

**Registered tokens and templates.** BytePiece JSON stores only ordinary pieces. Use `.bpk` to keep registered tokens or `save_pretrained()` to include template settings as well. If your chat template is a Python callable, set it again after loading from a directory or restoring from `pickle`.

### 6.2 Exporting to Hugging Face and SentencePiece

`to_hf_tokenizer()` and `to_transformers()` return tokenizer objects. `convert_to_hf()` and `convert_to_sentencepiece()` write model files. The formats handle registered tokens differently. If your application depends on specific token IDs or segmentation boundaries, verify them on representative inputs.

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

**Hugging Face.** The Unigram vocabulary uses the GPT-2 byte-to-Unicode mapping for ordinary pieces. Ordinary text goes through NFC normalization and then `ByteLevel` processing. With regex pre-tokenization disabled, newlines count as ordinary bytes. Registered tokens become `AddedToken` objects that retain `special`, `lstrip`, and `rstrip`. The format has no independent `atomic` flag, so a token previously inserted only by ID may also match literal input.

**SentencePiece.** The exporter maps registered tokens by `atomic` alone, regardless of `special`. The decoder keeps `USER_DEFINED` tokens (`atomic=True`) and skips `CONTROL` tokens (`atomic=False`). There are three other differences:

- **Text processing:** The exported model uses the `identity` normalizer. Apply NFC yourself to match BytePiece's handling of `str`. With `split_by_whitespace=False`, pieces can span spaces. The vocabulary represents spaces as `▁`, so a literal `▁` in the input also decodes to a space.
- **Byte fallback:** The exporter enables `byte_fallback` and appends all 256 `<0xXX>` byte pieces to the vocabulary. Fallback uses these new IDs. SentencePiece replaces invalid UTF-8 input bytes with `U+FFFD`.
- **IDs and names:** IDs `0`, `1`, and `2` correspond to `<unk>`, `<s>`, and `</s>`. If an ordinary piece contains invalid UTF-8 or a null byte, or its converted name is already in use, a placeholder such as `<unused_i>` occupies its slot so later IDs stay aligned. Export raises `ValueError` if a registered token conflicts with an existing name or a reserved name such as `<unk>`, `<s>`, `</s>`, or `<0xXX>`.

## 7. API reference

| Name | Purpose |
| :--- | :--- |
| `Trainer(...)` / `train()` | Train a vocabulary and return a `Tokenizer` or a `list[Tokenizer]` in budget order |
| `Tokenizer(pieces, drop_dead=...)` / `from_bytes()` / `load_mmap()` / `from_pretrained()` | Build a tokenizer from a count dictionary, model file, binary buffer, or model directory |
| `save()` / `to_bytes()` / `save_pretrained()` | Save a model file, get the binary representation, or write a model directory |
| `encode()` / `encode_pair()` / `encode_batch()` / `encode_batch_flat()` | Encode a single input, pair, or batch as token IDs, with optional NumPy output for batches |
| `tokenize()` / `tokenize_batch()` | Return sequences of pieces: `bytes` for ordinary pieces and `str` for registered tokens |
| `set_seed()` | Set the random seed for sampling |
| `decode()` / `decode_batch()` / `stream_decoder()` / `decode_stream()` | Decode token IDs into text one sequence at a time, in batches, or as a stream |
| `piece_to_id()` / `id_to_piece()` / `pieces_to_ids()` / `ids_to_pieces()` | Convert between pieces and token IDs |
| `piece_score()` / `piece_count()` | Look up an ordinary piece's log probability or original count; `piece_count()` returns `0` if counts are unavailable |
| `add_special_tokens()` / `add_tokens()` / `get_special_tokens()` / `get_added_tokens()` | Register tokens and retrieve the special subset or all registered tokens |
| `special_tokens` / `all_special_ids` / `is_special_token_id()` / `vocab_size` | Inspect special tokens including built-ins, check whether an ID is special, or get the vocabulary size |
| `AddedToken` / `TemplateProcessor` / `FIMProcessor` | Define token attributes, single and pair templates, or a FIM format |
| `encode_fim()` / `apply_chat_template()` | Encode FIM inputs or render a chat with optional `assistant_masks` |
| `to_hf_tokenizer()` / `to_transformers()` / `convert_to_hf()` / `convert_to_sentencepiece()` | Create Hugging Face tokenizer objects or export Hugging Face and SentencePiece model files |
