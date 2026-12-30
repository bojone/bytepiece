[Home](../README_en.md) · [Guide](../docs/guide_en.md) · [Algorithm](../docs/algorithm_en.md) · [Implementation](../docs/implementation_en.md) · [Benchmarks](../docs/benchmarks_en.md) · **Models** · [Changelog](../docs/CHANGELOG_en.md) · [Tests](../tests/README_en.md) &nbsp;|&nbsp; [中文](README.md)

# Pretrained models

This catalog contains 28 pretrained BytePiece vocabularies in 4 families. **For an existing downstream model, check the vocabulary and special token IDs used during training.** Two 80k vocabularies can assign different IDs to the same piece. For a new task, choose a corpus and segmentation policy first, then a vocabulary size.

## Choosing a vocabulary

| Use case | Family | Available sizes | Segmentation |
| :--- | :--- | :--- | :--- |
| Chinese and English text | [Base](#base) | 80k, 160k | A single piece can contain several digits. |
| Chinese, English, and code | [Plus](#plus) | 40k, 80k, 160k, 240k, 320k | Choose digit isolation (`id`) and UTF-8 boundary constraints on multibyte pieces (`eu`) independently. |
| Primarily Chinese text | [Chinese](#chinese) | 40k, 80k, 160k, 240k, 320k | Trained on Chinese text from WuDao, with both `id` and `eu` at every size. |
| Conventional Chinese word boundaries | [Jieba](#jieba-compatible) | 410k | BytePiece selects a segmentation using a vocabulary built from the jieba dictionary and counts. |

The size in each filename is nominal. The **actual vocabulary size** in each download table is `tok.vocab_size` immediately after loading, including the three built-in symbols `0=<pad>`, `1=<bos>`, and `2=<eos>`. When sizing a downstream model’s embedding table, read `tok.vocab_size` after registering any additional tokens.

## Loading and verifying a vocabulary

The examples use BytePiece 1.0.2 (see [installation instructions](../docs/guide_en.md#1-installation-and-quickstart)). Follow the download link for your chosen size, extract the ZIP archive, and pass the path of the `.json` file with the same stem to `Tokenizer`. For the [Base 80k model](https://raw.githubusercontent.com/bojone/bytepiece/main/models/bytepiece_80k.zip), run this example in the directory containing `bytepiece_80k.json`:

```python
from bytepiece import Tokenizer

tok = Tokenizer('bytepiece_80k.json')
text = '今天天气不错。'
ids = tok.encode(text)
assert tok.decode(ids) == text
```

**Check the vocabulary and segmentation.** Expect `tok.vocab_size` to be `79896` and `ids` to be `[37037, 40950, 36144, 7518]`, corresponding to `今天 / 天气 / 不错 / 。`. BytePiece normalizes `str` input to NFC before encoding it as UTF-8. This example is already in NFC. For other text, compare the decoded string with the normalized input. Use `tok.ids_to_pieces(ids)` to inspect the byte boundaries. See [Guide §3.1](../docs/guide_en.md#31-pieces-ids-and-text).

**Check the file format.** In these JSON files, each entry occupies one line. The key is the Base64 encoding of the piece’s bytes, and the value is `[ID, readable text, raw count]`. Ordinary piece IDs start at 3, so the 79,893 entries in Base 80k plus the 3 built-in symbols give 79,896 IDs. Use the key to recover the exact bytes.

**Load an older model or save a binary copy.** Since 0.9.0, the archives in this directory have used the `.json` extension for their contents. `Tokenizer` also recognizes legacy BytePiece `.model` files by content. For repeated loading, use `tok.save('bytepiece_80k.bpk')` to save the vocabulary with its prebuilt trie, then load it with `Tokenizer('bytepiece_80k.bpk')`. See [Guide §6.1](../docs/guide_en.md#61-three-ways-to-save-a-tokenizer).

## Comparing B/Tok

**B/Tok** is the average number of bytes per token. On the same text, higher B/Tok means fewer tokens. The example above has 21 UTF-8 bytes and 4 tokens, giving `21 / 4 = 5.25` B/Tok for that sentence. For multiple documents, keep normalization, document boundaries, and special token settings fixed. Use the default deterministic segmentation, omit `<bos>` and `<eos>`, and divide **total bytes by total tokens**.

The tables retain the B/Tok figures reported when each family was released. “Chinese B/Tok” covers only the Chinese subset. Corpus mix and evaluation data affect the results, so start by comparing entries in the same column within a family. For example, the catalog reports 5.76 for Plus `eu` 240k. The same vocabulary yields 4.212 on the combined Chinese, English, and code held-out sets in [Benchmarks §4](../docs/benchmarks_en.md#4-pretrained-vocabularies). Compare candidates on the same sample of your target documents. To assess prediction cost as well, measure bits per byte (BPB, lower is better) under the same language model settings.

## Base

Both sizes were trained on 38 GB of Chinese and English text in a 3:5 ratio. To see whether you need the `id` constraint available in Plus, consider how Base 80k segments `A123B`: `A / 123 / B`.

| Download | Actual vocabulary size | B/Tok |
| :--- | ---: | ---: |
| [bytepiece_80k](https://raw.githubusercontent.com/bojone/bytepiece/main/models/bytepiece_80k.zip) | 79,896 | 5.09 |
| [bytepiece_160k](https://raw.githubusercontent.com/bojone/bytepiece/main/models/bytepiece_160k.zip) | 159,896 | 5.34 |

## Plus

Plus was trained on 185 GB of Chinese text, English text, and code in a 3:5:0.5 ratio. Each size comes in four variants. The filename identifies the constraints built into the vocabulary. Load the corresponding JSON directly.

- **`id`: isolate ASCII digits.** Each digit from `0` to `9` forms a separate piece. For example, Plus `id` + `eu` 80k segments `A123B` as `A / 1 / 2 / 3 / B`.
- **`eu`: constrain the boundaries of multibyte pieces.** Every piece containing two or more bytes can be decoded independently as UTF-8. A single-byte piece can still represent part of a character, as the [Chinese example](#chinese) shows.

Choose a size by row and constraints by column. The standard variant applies neither constraint. Each cell shows the **actual vocabulary size as a download link**, with B/Tok below it.

| Target | Standard | `id` | `eu` | `id` + `eu` |
| :--- | ---: | ---: | ---: | ---: |
| 40k | [39,843](https://raw.githubusercontent.com/bojone/bytepiece/main/models/bytepiece.plus.40k.zip)<br>4.63 | [39,857](https://raw.githubusercontent.com/bojone/bytepiece/main/models/bytepiece.id.plus.40k.zip)<br>4.51 | [39,842](https://raw.githubusercontent.com/bojone/bytepiece/main/models/bytepiece.eu.plus.40k.zip)<br>4.59 | [39,857](https://raw.githubusercontent.com/bojone/bytepiece/main/models/bytepiece.id.eu.plus.40k.zip)<br>4.65 |
| 80k | [79,812](https://raw.githubusercontent.com/bojone/bytepiece/main/models/bytepiece.plus.80k.zip)<br>5.13 | [79,827](https://raw.githubusercontent.com/bojone/bytepiece/main/models/bytepiece.id.plus.80k.zip)<br>4.96 | [79,816](https://raw.githubusercontent.com/bojone/bytepiece/main/models/bytepiece.eu.plus.80k.zip)<br>5.11 | [79,829](https://raw.githubusercontent.com/bojone/bytepiece/main/models/bytepiece.id.eu.plus.80k.zip)<br>5.08 |
| 160k | [159,846](https://raw.githubusercontent.com/bojone/bytepiece/main/models/bytepiece.plus.160k.zip)<br>5.56 | [159,868](https://raw.githubusercontent.com/bojone/bytepiece/main/models/bytepiece.id.plus.160k.zip)<br>5.34 | [159,831](https://raw.githubusercontent.com/bojone/bytepiece/main/models/bytepiece.eu.plus.160k.zip)<br>5.57 | [159,869](https://raw.githubusercontent.com/bojone/bytepiece/main/models/bytepiece.id.eu.plus.160k.zip)<br>5.41 |
| 240k | [239,858](https://raw.githubusercontent.com/bojone/bytepiece/main/models/bytepiece.plus.240k.zip)<br>5.74 | [239,888](https://raw.githubusercontent.com/bojone/bytepiece/main/models/bytepiece.id.plus.240k.zip)<br>5.50 | [239,862](https://raw.githubusercontent.com/bojone/bytepiece/main/models/bytepiece.eu.plus.240k.zip)<br>5.76 | [239,884](https://raw.githubusercontent.com/bojone/bytepiece/main/models/bytepiece.id.eu.plus.240k.zip)<br>5.55 |
| 320k | [319,768](https://raw.githubusercontent.com/bojone/bytepiece/main/models/bytepiece.plus.320k.zip)<br>5.83 | [319,808](https://raw.githubusercontent.com/bojone/bytepiece/main/models/bytepiece.id.plus.320k.zip)<br>5.58 | [319,767](https://raw.githubusercontent.com/bojone/bytepiece/main/models/bytepiece.eu.plus.320k.zip)<br>5.86 | [319,811](https://raw.githubusercontent.com/bojone/bytepiece/main/models/bytepiece.id.eu.plus.320k.zip)<br>5.61 |

## Chinese

The Chinese family was trained on nearly 200 GB of cleaned Chinese text from WuDao. All five sizes use both `id` and `eu`. If your input frequently includes English or code, compare this family with Plus `id` + `eu` at the same size. Measure B/Tok separately for Chinese and mixed text.

**Check a single-byte boundary.** Chinese 80k encodes `é` as IDs `[198, 172]`, corresponding to the two single-byte pieces `b'\xc3'` and `b'\xa9'`. Only their concatenation decodes to `é`. To recover text, pass the whole sequence of IDs to `tok.decode(ids)`.

| Download | Actual vocabulary size | Chinese B/Tok |
| :--- | ---: | ---: |
| [bytepiece.zh.id.eu.40k](https://raw.githubusercontent.com/bojone/bytepiece/main/models/bytepiece.zh.id.eu.40k.zip) | 39,683 | 4.88 |
| [bytepiece.zh.id.eu.80k](https://raw.githubusercontent.com/bojone/bytepiece/main/models/bytepiece.zh.id.eu.80k.zip) | 79,363 | 5.34 |
| [bytepiece.zh.id.eu.160k](https://raw.githubusercontent.com/bojone/bytepiece/main/models/bytepiece.zh.id.eu.160k.zip) | 159,220 | 5.79 |
| [bytepiece.zh.id.eu.240k](https://raw.githubusercontent.com/bojone/bytepiece/main/models/bytepiece.zh.id.eu.240k.zip) | 239,066 | 5.99 |
| [bytepiece.zh.id.eu.320k](https://raw.githubusercontent.com/bojone/bytepiece/main/models/bytepiece.zh.id.eu.320k.zip) | 318,582 | 6.09 |

## Jieba-Compatible

This vocabulary uses the [jieba](https://github.com/fxsjy/jieba) dictionary and counts, supplemented with punctuation, individual characters, English, and digits from Plus `eu` 320k. Loading the published vocabulary requires only BytePiece. BytePiece selects a path using piece scores, so word boundaries can differ from jieba’s, particularly in English text and numbers.

For example, this vocabulary segments the opening sentence as `今天天气 / 不错 / 。`, while Base 80k splits `今天` and `天气`. If your task requires specific word boundaries, check examples like this before comparing B/Tok.

| Download | Actual vocabulary size | B/Tok | Chinese B/Tok |
| :--- | ---: | ---: | ---: |
| [bytepiece.jieba.410k](https://raw.githubusercontent.com/bojone/bytepiece/main/models/bytepiece.jieba.410k.zip) | 409,629 | 2.87 | 4.43 |

**Historical throughput.** The ranges below come from a single-threaded test on Chinese text with 32–16,384 characters per input and jieba’s hidden Markov model (HMM) disabled. The original record omits the software versions and hardware configuration. To estimate throughput for deployment, repeat the measurement on your target machine with a representative distribution of input lengths.

| Implementation | Throughput (MB/s) |
| :--- | ---: |
| BytePiece · jieba | 40–52 |
| [jieba_fast](https://github.com/deepcs233/jieba_fast) | 2.9–3.3 |
| jieba | 1.6–1.7 |

<details>
<summary>Convert the jieba dictionary</summary>

To rebuild the vocabulary from a local dictionary, install `jieba`, download and extract [bytepiece.eu.plus.320k](https://raw.githubusercontent.com/bojone/bytepiece/main/models/bytepiece.eu.plus.320k.zip), and run the example in the directory containing `bytepiece.eu.plus.320k.json`. Use the `eu` variant because the code calls `decode()` on each multibyte piece individually.

The script rescales jieba’s counts by the ratio of the counts for `的` in the two vocabularies, then adds pieces missing from the dictionary. `drop_dead=True` removes unused pieces and redistributes their counts. See [Guide §2.5](../docs/guide_en.md#25-importing-an-external-frequency-table).

```python
import json
import os
import re
from base64 import b64decode
import jieba
from bytepiece import Tokenizer

pieces = {}
with open(os.path.join(os.path.dirname(jieba.__file__), 'dict.txt'), encoding='utf-8') as f:
    for l in f:
        k, v = l.strip().split(' ')[:2]
        pieces[k.encode()] = int(v)

with open('bytepiece.eu.plus.320k.json', encoding='utf-8') as f:
    model = json.load(f)

pieces2 = {}
for k, (_, _, v) in model.items():
    k = b64decode(k)
    if len(k) == 1:
        pieces2[k] = pieces2.get(k, 0) + v
    elif len(k.decode()) == 1:
        pieces2[k] = pieces2.get(k, 0) + v
    else:
        for w in k.split():
            if len(re.findall(b'[a-zA-Z0-9]', w)) == len(w):
                pieces2[w] = pieces2.get(w, 0) + v

r = pieces2['的'.encode()] / pieces['的'.encode()]
pieces = {k: max(1, int(round(v * r))) for k, v in pieces.items()}
for k, v in pieces2.items():
    if k not in pieces:
        pieces[k] = v

Tokenizer(pieces, drop_dead=True).save('bytepiece.jieba.410k.bpk')
```

Load the result with `Tokenizer('bytepiece.jieba.410k.bpk')` and check `vocab_size` and the segmentation of the example sentence. The pieces and IDs in a rebuild depend on the local `dict.txt` and the pruning results. Use the ZIP in the table above if you need the published ID mapping.

</details>
