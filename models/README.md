[首页](../README.md) · [指南](../docs/guide.md) · [原理](../docs/algorithm.md) · [实现](../docs/implementation.md) · [基准](../docs/benchmarks.md) · **模型** · [日志](../docs/CHANGELOG.md) · [测试](../tests/README.md) &nbsp;|&nbsp; [English](README_en.md)

# 共享模型

选择词表后，下载并解压对应的 ZIP 文件，用 `Tokenizer` 直接加载其中的 JSON。下面以[基础版 80k](https://raw.githubusercontent.com/bojone/bytepiece/main/models/bytepiece_80k.zip) 为例：

```python
from bytepiece import Tokenizer

tok = Tokenizer('bytepiece_80k.json')
text = '今天天气不错。'
ids = tok.encode(text)
assert tok.decode(ids) == text
```

[基础版](#基础版) · [增强版](#增强版) · [中文版](#中文版) · [结巴版](#结巴版)

B/Tok 是每个 token 覆盖的平均字节数，越大表示序列越短。不同系列的语料配比不同，建议在同一系列内比较。JSON 每行记录一个词片的 ID、可读文本与原始频数。旧版 `.model` 文件也可直接加载。

## 基础版

在 38 GB 中英混合语料（中英比为 3:5）上训练的两个模型：

| 下载 | 实际词表 | B/Tok |
| :--- | ---: | ---: |
| [bytepiece_80k](https://raw.githubusercontent.com/bojone/bytepiece/main/models/bytepiece_80k.zip) | 79,896 | 5.09 |
| [bytepiece_160k](https://raw.githubusercontent.com/bojone/bytepiece/main/models/bytepiece_160k.zip) | 159,896 | 5.34 |

## 增强版

在 185 GB 混合语料（中、英、代码语料比为 3:5:0.5）上训练的模型：

`id` 将十进制数字逐个切开，`eu` 要求多字节词片可独立解码为 Unicode。表格中，上方是可点击下载的实际词表大小，下方是 B/Tok。

| 档位 | 标准 | `id` | `eu` | `id` + `eu` |
| :--- | ---: | ---: | ---: | ---: |
| 40k | [39,843](https://raw.githubusercontent.com/bojone/bytepiece/main/models/bytepiece.plus.40k.zip)<br>4.63 | [39,857](https://raw.githubusercontent.com/bojone/bytepiece/main/models/bytepiece.id.plus.40k.zip)<br>4.51 | [39,842](https://raw.githubusercontent.com/bojone/bytepiece/main/models/bytepiece.eu.plus.40k.zip)<br>4.59 | [39,857](https://raw.githubusercontent.com/bojone/bytepiece/main/models/bytepiece.id.eu.plus.40k.zip)<br>4.65 |
| 80k | [79,812](https://raw.githubusercontent.com/bojone/bytepiece/main/models/bytepiece.plus.80k.zip)<br>5.13 | [79,827](https://raw.githubusercontent.com/bojone/bytepiece/main/models/bytepiece.id.plus.80k.zip)<br>4.96 | [79,816](https://raw.githubusercontent.com/bojone/bytepiece/main/models/bytepiece.eu.plus.80k.zip)<br>5.11 | [79,829](https://raw.githubusercontent.com/bojone/bytepiece/main/models/bytepiece.id.eu.plus.80k.zip)<br>5.08 |
| 160k | [159,846](https://raw.githubusercontent.com/bojone/bytepiece/main/models/bytepiece.plus.160k.zip)<br>5.56 | [159,868](https://raw.githubusercontent.com/bojone/bytepiece/main/models/bytepiece.id.plus.160k.zip)<br>5.34 | [159,831](https://raw.githubusercontent.com/bojone/bytepiece/main/models/bytepiece.eu.plus.160k.zip)<br>5.57 | [159,869](https://raw.githubusercontent.com/bojone/bytepiece/main/models/bytepiece.id.eu.plus.160k.zip)<br>5.41 |
| 240k | [239,858](https://raw.githubusercontent.com/bojone/bytepiece/main/models/bytepiece.plus.240k.zip)<br>5.74 | [239,888](https://raw.githubusercontent.com/bojone/bytepiece/main/models/bytepiece.id.plus.240k.zip)<br>5.50 | [239,862](https://raw.githubusercontent.com/bojone/bytepiece/main/models/bytepiece.eu.plus.240k.zip)<br>5.76 | [239,884](https://raw.githubusercontent.com/bojone/bytepiece/main/models/bytepiece.id.eu.plus.240k.zip)<br>5.55 |
| 320k | [319,768](https://raw.githubusercontent.com/bojone/bytepiece/main/models/bytepiece.plus.320k.zip)<br>5.83 | [319,808](https://raw.githubusercontent.com/bojone/bytepiece/main/models/bytepiece.id.plus.320k.zip)<br>5.58 | [319,767](https://raw.githubusercontent.com/bojone/bytepiece/main/models/bytepiece.eu.plus.320k.zip)<br>5.86 | [319,811](https://raw.githubusercontent.com/bojone/bytepiece/main/models/bytepiece.id.eu.plus.320k.zip)<br>5.61 |

## 中文版

在近 200 GB 清洗过后的 WuDao 语料（中文）上训练的模型：

| 下载 | 实际词表 | 中文 B/Tok |
| :--- | ---: | ---: |
| [bytepiece.zh.id.eu.40k](https://raw.githubusercontent.com/bojone/bytepiece/main/models/bytepiece.zh.id.eu.40k.zip) | 39,683 | 4.88 |
| [bytepiece.zh.id.eu.80k](https://raw.githubusercontent.com/bojone/bytepiece/main/models/bytepiece.zh.id.eu.80k.zip) | 79,363 | 5.34 |
| [bytepiece.zh.id.eu.160k](https://raw.githubusercontent.com/bojone/bytepiece/main/models/bytepiece.zh.id.eu.160k.zip) | 159,220 | 5.79 |
| [bytepiece.zh.id.eu.240k](https://raw.githubusercontent.com/bojone/bytepiece/main/models/bytepiece.zh.id.eu.240k.zip) | 239,066 | 5.99 |
| [bytepiece.zh.id.eu.320k](https://raw.githubusercontent.com/bojone/bytepiece/main/models/bytepiece.zh.id.eu.320k.zip) | 318,582 | 6.09 |

## 结巴版

由 [jieba](https://github.com/fxsjy/jieba) 的词表与词频转换而来，使用增强版 `eu` 320k 补充标点、单字和英文。适合需要常规中文词界的任务，英文和数字切分可能与 jieba 不同。

| 下载 | 实际词表 | B/Tok | 中文 B/Tok |
| :--- | ---: | ---: | ---: |
| [bytepiece.jieba.410k](https://raw.githubusercontent.com/bojone/bytepiece/main/models/bytepiece.jieba.410k.zip) | 409,629 | 2.87 | 4.43 |

中文单线程分词实测（输入长度 32～16,384 字符，jieba 关闭 HMM）：

| 实现 | 吞吐（MB/s） |
| :--- | ---: |
| BytePiece · jieba | 40–52 |
| [jieba_fast](https://github.com/deepcs233/jieba_fast) | 2.9–3.3 |
| jieba | 1.6–1.7 |

<details>
<summary>从 jieba 词典转换</summary>

安装 `jieba`，下载并解压 [bytepiece.eu.plus.320k](https://raw.githubusercontent.com/bojone/bytepiece/main/models/bytepiece.eu.plus.320k.zip) 后运行：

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
