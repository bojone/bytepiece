[[中文](README.md)|English]

# Shared Models

> Every archive contains a `.json` vocabulary file readable in any text editor (one entry per line: `{base64_piece: [id, text, raw_count]}`; loading via `Tokenizer('xxx.json')` automatically normalizes counts into log-scores; legacy `.model` files are also supported).

## Base

Trained on 38 GB of mixed Chinese/English text (ZH:EN = 3:5):

| | Vocab Size | Compression (bytes/token) |
| :----: | :----: | :----: |
| [bytepiece_80k](https://github.com/bojone/bytepiece/blob/main/models/bytepiece_80k.zip) | 79,896 | 5.09 |
| [bytepiece_160k](https://github.com/bojone/bytepiece/blob/main/models/bytepiece_160k.zip) | 159,896 | 5.34 |

## Plus

Trained on 185 GB of mixed corpora (ZH:EN:Code = 3:5:0.5):

| | Vocab Size | Compression (bytes/token) |
| :----: | :----: | :----: |
| [bytepiece.plus.40k](https://github.com/bojone/bytepiece/blob/main/models/bytepiece.plus.40k.zip) | 39,843 | 4.63 |
| [bytepiece.plus.80k](https://github.com/bojone/bytepiece/blob/main/models/bytepiece.plus.80k.zip) | 79,812 | 5.13 |
| [bytepiece.plus.160k](https://github.com/bojone/bytepiece/blob/main/models/bytepiece.plus.160k.zip) | 159,846 | 5.56 |
| [bytepiece.plus.240k](https://github.com/bojone/bytepiece/blob/main/models/bytepiece.plus.240k.zip) | 239,858 | 5.74 |
| [bytepiece.plus.320k](https://github.com/bojone/bytepiece/blob/main/models/bytepiece.plus.320k.zip) | 319,768 | 5.83 |
| [bytepiece.id.plus.40k](https://github.com/bojone/bytepiece/blob/main/models/bytepiece.id.plus.40k.zip) | 39,857 | 4.51 |
| [bytepiece.id.plus.80k](https://github.com/bojone/bytepiece/blob/main/models/bytepiece.id.plus.80k.zip) | 79,827 | 4.96 |
| [bytepiece.id.plus.160k](https://github.com/bojone/bytepiece/blob/main/models/bytepiece.id.plus.160k.zip) | 159,868 | 5.34 |
| [bytepiece.id.plus.240k](https://github.com/bojone/bytepiece/blob/main/models/bytepiece.id.plus.240k.zip) | 239,888 | 5.50 |
| [bytepiece.id.plus.320k](https://github.com/bojone/bytepiece/blob/main/models/bytepiece.id.plus.320k.zip) | 319,808 | 5.58 |
| [bytepiece.eu.plus.40k](https://github.com/bojone/bytepiece/blob/main/models/bytepiece.eu.plus.40k.zip) | 39,842 | 4.59 |
| [bytepiece.eu.plus.80k](https://github.com/bojone/bytepiece/blob/main/models/bytepiece.eu.plus.80k.zip) | 79,816 | 5.11 |
| [bytepiece.eu.plus.160k](https://github.com/bojone/bytepiece/blob/main/models/bytepiece.eu.plus.160k.zip) | 159,831 | 5.57 |
| [bytepiece.eu.plus.240k](https://github.com/bojone/bytepiece/blob/main/models/bytepiece.eu.plus.240k.zip) | 239,862 | 5.76 |
| [bytepiece.eu.plus.320k](https://github.com/bojone/bytepiece/blob/main/models/bytepiece.eu.plus.320k.zip) | 319,767 | 5.86 |
| [bytepiece.id.eu.plus.40k](https://github.com/bojone/bytepiece/blob/main/models/bytepiece.id.eu.plus.40k.zip) | 39,857 | 4.65 |
| [bytepiece.id.eu.plus.80k](https://github.com/bojone/bytepiece/blob/main/models/bytepiece.id.eu.plus.80k.zip) | 79,829 | 5.08 |
| [bytepiece.id.eu.plus.160k](https://github.com/bojone/bytepiece/blob/main/models/bytepiece.id.eu.plus.160k.zip) | 159,869 | 5.41 |
| [bytepiece.id.eu.plus.240k](https://github.com/bojone/bytepiece/blob/main/models/bytepiece.id.eu.plus.240k.zip) | 239,884 | 5.55 |
| [bytepiece.id.eu.plus.320k](https://github.com/bojone/bytepiece/blob/main/models/bytepiece.id.eu.plus.320k.zip) | 319,811 | 5.61 |

Here `id` stands for *isolate digits* (splitting Arabic digits individually), and `eu` stands for *ensure unicode* (guaranteeing every multi-byte token decodes to valid Unicode). With a fixed corpus mix, increasing `vocab_size` beyond a certain point yields diminishing compression gains.

## Chinese

Trained on ~200 GB of cleaned WuDao (Chinese) text:

| | Vocab Size | ZH Compression (bytes/token) |
| :----: | :----: | :----: |
| [bytepiece.zh.id.eu.40k](https://github.com/bojone/bytepiece/blob/main/models/bytepiece.zh.id.eu.40k.zip) | 39,683 | 4.88 |
| [bytepiece.zh.id.eu.80k](https://github.com/bojone/bytepiece/blob/main/models/bytepiece.zh.id.eu.80k.zip) | 79,363 | 5.34 |
| [bytepiece.zh.id.eu.160k](https://github.com/bojone/bytepiece/blob/main/models/bytepiece.zh.id.eu.160k.zip) | 159,220 | 5.79 |
| [bytepiece.zh.id.eu.240k](https://github.com/bojone/bytepiece/blob/main/models/bytepiece.zh.id.eu.240k.zip) | 239,066 | 5.99 |
| [bytepiece.zh.id.eu.320k](https://github.com/bojone/bytepiece/blob/main/models/bytepiece.zh.id.eu.320k.zip) | 318,582 | 6.09 |

## Jieba-Compatible

Converted from the [jieba](https://github.com/fxsjy/jieba) dictionary—keeping jieba's original words and frequencies while merging punctuation, single characters, and English words from [bytepiece.eu.plus.320k](https://github.com/bojone/bytepiece/blob/main/models/bytepiece.eu.plus.320k.zip). Word segmentation closely matches jieba, with minor differences on English and numbers (jieba was not designed as an LLM tokenizer and lacks punctuation/English tokens, so exact parity cannot be guaranteed with bounded additions).

| | Vocab Size | Compression (bytes/token) | ZH Compression (bytes/token) |
| :----: | :----: | :----: | :----: |
| [bytepiece.jieba.410k](https://github.com/bojone/bytepiece/blob/main/models/bytepiece.jieba.410k.zip) | 409,629 | 2.87 | 4.43 |

The goal is a tokenizer whose Chinese word segmentation matches conventional linguistic words rather than maximizing compression—effectively a lightly supervised BytePiece model, or jieba with token-ID output. In single-threaded Chinese segmentation (`HMM=False`) across input lengths of 32–16,384 characters, it reaches **40–52 MB/s**—about **25–30×** original jieba (1.6–1.7 MB/s) and **14–16×** [jieba_fast](https://github.com/deepcs233/jieba_fast) (2.9–3.3 MB/s) on the same machine, with stable throughput on long texts and native multithreaded batching (`tokenize_batch`).

Conversion script:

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
