[中文|[English](README_en.md)]

# 共享模型

> 所有压缩包内均为可直接用文本编辑器打开的 `.json` 词表文件（每行一个词条 `{base64词片: [id, 可读文本, 原始频数]}`，通过 `Tokenizer('xxx.json')` 加载时自动归一化为对数得分；旧版 `.model` 后缀文件同样兼容读取）。

## 基础版

在 38 GB 中英混合语料（中英比为 3:5）上训练的两个模型：

|  | vocab size | 压缩率 (bytes/token) |
| :----: | :----: | :----: |
| [bytepiece_80k](https://github.com/bojone/bytepiece/blob/main/models/bytepiece_80k.zip) | 79,896 | 5.09 |
| [bytepiece_160k](https://github.com/bojone/bytepiece/blob/main/models/bytepiece_160k.zip) | 159,896 | 5.34 |

## 增强版

在 185 GB 混合语料（中、英、代码语料比为 3:5:0.5）上训练的模型：

|  | vocab size | 压缩率 (bytes/token) |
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

其中 `id` 指的是 *isolate digits*，即将阿拉伯数字单独分开；`eu` 指的是 *ensure unicode*，保证每一个多字节 token 都可以解码为合法 Unicode。可以看到，在固定的语料配比上，当 `vocab_size` 大到一定程度后，继续增大也无法带来明显的压缩率提高。

## 中文版

在近 200 GB 清洗过后的 WuDao 语料（中文）上训练的模型：

|  | vocab size | 中文压缩率 (bytes/token) |
| :----: | :----: | :----: |
| [bytepiece.zh.id.eu.40k](https://github.com/bojone/bytepiece/blob/main/models/bytepiece.zh.id.eu.40k.zip) | 39,683 | 4.88 |
| [bytepiece.zh.id.eu.80k](https://github.com/bojone/bytepiece/blob/main/models/bytepiece.zh.id.eu.80k.zip) | 79,363 | 5.34 |
| [bytepiece.zh.id.eu.160k](https://github.com/bojone/bytepiece/blob/main/models/bytepiece.zh.id.eu.160k.zip) | 159,220 | 5.79 |
| [bytepiece.zh.id.eu.240k](https://github.com/bojone/bytepiece/blob/main/models/bytepiece.zh.id.eu.240k.zip) | 239,066 | 5.99 |
| [bytepiece.zh.id.eu.320k](https://github.com/bojone/bytepiece/blob/main/models/bytepiece.zh.id.eu.320k.zip) | 318,582 | 6.09 |

## 结巴版

从 [jieba](https://github.com/fxsjy/jieba) 的词表转换而来，主要保留了 jieba 的原词表和词频，并融合了 [bytepiece.eu.plus.320k](https://github.com/bojone/bytepiece/blob/main/models/bytepiece.eu.plus.320k.zip) 的标点、单字和英文，文本分词效果基本上会跟 jieba 一致，但英文和数字可能会略有不同（jieba 本身不是面向 tokenizer 设计，所以没有加上标点、英文等 token，需要额外补充，而有限补充的情况下无法保证分词结果完全一致）。

|  | vocab size | 压缩率 (bytes/token) | 中文压缩率 (bytes/token) |
| :----: | :----: | :----: | :----: |
| [bytepiece.jieba.410k](https://github.com/bojone/bytepiece/blob/main/models/bytepiece.jieba.410k.zip) | 409,629 | 2.87 | 4.43 |

转换该模型的目的，是得到一个中文分词结果跟我们常规认知的中文分词一致的 tokenizer，而不是追求压缩率，可以理解为这是一个简单的有监督 BytePiece 模型，也可以理解为一个带有 ID 转换功能的 jieba 分词。在单线程中文分词（`HMM=False`）实测中，BytePiece 结巴模型在 32～16,384 字符的不同输入长度下吞吐达 **40～52 MB/s**，约为同机原始 jieba（1.6～1.7 MB/s）的 **25～30 倍**、[jieba_fast](https://github.com/deepcs233/jieba_fast)（2.9～3.3 MB/s）的 **14～16 倍**，且长文本下吞吐保持稳定，此外还支持多线程批量分词（`tokenize_batch`）。

转换代码：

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
