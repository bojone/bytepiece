[Home](../README_en.md) · [Guide](../docs/guide_en.md) · [Algorithm](../docs/algorithm_en.md) · [Code](../docs/implementation_en.md) · [Benchmarks](../docs/benchmarks_en.md) · **Models** · [Changelog](../docs/CHANGELOG_en.md) · [Tests](../tests/README_en.md) &nbsp;|&nbsp; [中文](README.md)

# Pretrained models

Download a ZIP archive, extract the JSON file, and load it directly with `Tokenizer`. This example uses the [base 80k model](https://raw.githubusercontent.com/bojone/bytepiece/main/models/bytepiece_80k.zip):

```python
from bytepiece import Tokenizer

tok = Tokenizer('bytepiece_80k.json')
text = '今天天气不错。'
ids = tok.encode(text)
assert tok.decode(ids) == text
```

[Base](#base) · [Plus](#plus) · [Chinese](#chinese) · [Jieba](#jieba-compatible)

B/Tok is the average number of bytes per token. Higher values mean shorter sequences. Compare within a family because the corpora differ. Each JSON entry records an ID, readable piece, and raw count. Legacy `.model` files also load directly.

## Base

Trained on 38 GB of mixed Chinese/English text (ZH:EN = 3:5):

| Download | Actual vocab | B/Tok |
| :--- | ---: | ---: |
| [bytepiece_80k](https://raw.githubusercontent.com/bojone/bytepiece/main/models/bytepiece_80k.zip) | 79,896 | 5.09 |
| [bytepiece_160k](https://raw.githubusercontent.com/bojone/bytepiece/main/models/bytepiece_160k.zip) | 159,896 | 5.34 |

## Plus

Trained on 185 GB of mixed corpora (ZH:EN:Code = 3:5:0.5):

`id` isolates decimal digits; `eu` requires each multi-byte piece to decode as valid Unicode on its own. Each cell shows the **actual vocabulary size (download link)** and B/Tok.

| Target | Standard | `id` | `eu` | `id` + `eu` |
| :--- | ---: | ---: | ---: | ---: |
| 40k | [39,843](https://raw.githubusercontent.com/bojone/bytepiece/main/models/bytepiece.plus.40k.zip)<br>4.63 | [39,857](https://raw.githubusercontent.com/bojone/bytepiece/main/models/bytepiece.id.plus.40k.zip)<br>4.51 | [39,842](https://raw.githubusercontent.com/bojone/bytepiece/main/models/bytepiece.eu.plus.40k.zip)<br>4.59 | [39,857](https://raw.githubusercontent.com/bojone/bytepiece/main/models/bytepiece.id.eu.plus.40k.zip)<br>4.65 |
| 80k | [79,812](https://raw.githubusercontent.com/bojone/bytepiece/main/models/bytepiece.plus.80k.zip)<br>5.13 | [79,827](https://raw.githubusercontent.com/bojone/bytepiece/main/models/bytepiece.id.plus.80k.zip)<br>4.96 | [79,816](https://raw.githubusercontent.com/bojone/bytepiece/main/models/bytepiece.eu.plus.80k.zip)<br>5.11 | [79,829](https://raw.githubusercontent.com/bojone/bytepiece/main/models/bytepiece.id.eu.plus.80k.zip)<br>5.08 |
| 160k | [159,846](https://raw.githubusercontent.com/bojone/bytepiece/main/models/bytepiece.plus.160k.zip)<br>5.56 | [159,868](https://raw.githubusercontent.com/bojone/bytepiece/main/models/bytepiece.id.plus.160k.zip)<br>5.34 | [159,831](https://raw.githubusercontent.com/bojone/bytepiece/main/models/bytepiece.eu.plus.160k.zip)<br>5.57 | [159,869](https://raw.githubusercontent.com/bojone/bytepiece/main/models/bytepiece.id.eu.plus.160k.zip)<br>5.41 |
| 240k | [239,858](https://raw.githubusercontent.com/bojone/bytepiece/main/models/bytepiece.plus.240k.zip)<br>5.74 | [239,888](https://raw.githubusercontent.com/bojone/bytepiece/main/models/bytepiece.id.plus.240k.zip)<br>5.50 | [239,862](https://raw.githubusercontent.com/bojone/bytepiece/main/models/bytepiece.eu.plus.240k.zip)<br>5.76 | [239,884](https://raw.githubusercontent.com/bojone/bytepiece/main/models/bytepiece.id.eu.plus.240k.zip)<br>5.55 |
| 320k | [319,768](https://raw.githubusercontent.com/bojone/bytepiece/main/models/bytepiece.plus.320k.zip)<br>5.83 | [319,808](https://raw.githubusercontent.com/bojone/bytepiece/main/models/bytepiece.id.plus.320k.zip)<br>5.58 | [319,767](https://raw.githubusercontent.com/bojone/bytepiece/main/models/bytepiece.eu.plus.320k.zip)<br>5.86 | [319,811](https://raw.githubusercontent.com/bojone/bytepiece/main/models/bytepiece.id.eu.plus.320k.zip)<br>5.61 |

## Chinese

Trained on ~200 GB of cleaned WuDao (Chinese) text:

| Download | Actual vocab | Chinese B/Tok |
| :--- | ---: | ---: |
| [bytepiece.zh.id.eu.40k](https://raw.githubusercontent.com/bojone/bytepiece/main/models/bytepiece.zh.id.eu.40k.zip) | 39,683 | 4.88 |
| [bytepiece.zh.id.eu.80k](https://raw.githubusercontent.com/bojone/bytepiece/main/models/bytepiece.zh.id.eu.80k.zip) | 79,363 | 5.34 |
| [bytepiece.zh.id.eu.160k](https://raw.githubusercontent.com/bojone/bytepiece/main/models/bytepiece.zh.id.eu.160k.zip) | 159,220 | 5.79 |
| [bytepiece.zh.id.eu.240k](https://raw.githubusercontent.com/bojone/bytepiece/main/models/bytepiece.zh.id.eu.240k.zip) | 239,066 | 5.99 |
| [bytepiece.zh.id.eu.320k](https://raw.githubusercontent.com/bojone/bytepiece/main/models/bytepiece.zh.id.eu.320k.zip) | 318,582 | 6.09 |

## Jieba-Compatible

Based on the [jieba](https://github.com/fxsjy/jieba) dictionary and counts, with punctuation, individual characters, and English from Plus `eu` 320k. Use it for conventional Chinese word boundaries. English and digits may differ from jieba.

| Download | Actual vocab | B/Tok | Chinese B/Tok |
| :--- | ---: | ---: | ---: |
| [bytepiece.jieba.410k](https://raw.githubusercontent.com/bojone/bytepiece/main/models/bytepiece.jieba.410k.zip) | 409,629 | 2.87 | 4.43 |

Single-thread Chinese segmentation (32–16,384 characters per input, HMM disabled in jieba):

| Implementation | Throughput (MB/s) |
| :--- | ---: |
| BytePiece · jieba | 40–52 |
| [jieba_fast](https://github.com/deepcs233/jieba_fast) | 2.9–3.3 |
| jieba | 1.6–1.7 |

<details>
<summary>Convert the jieba dictionary</summary>

Install `jieba` and extract [bytepiece.eu.plus.320k](https://raw.githubusercontent.com/bojone/bytepiece/main/models/bytepiece.eu.plus.320k.zip) before running:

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

</details>
