[首页](../README.md) · [指南](../docs/guide.md) · [原理](../docs/algorithm.md) · [实现](../docs/implementation.md) · [基准](../docs/benchmarks.md) · **模型** · [日志](../docs/CHANGELOG.md) · [测试](../tests/README.md) &nbsp;|&nbsp; [English](README_en.md)

# 共享模型

本目录收录 4 个系列、28 份 BytePiece 预训练词表。**已有下游模型时，先核对训练时用的词表和特殊符号 ID。** 同为 80k 的两份词表，可能把同一个词片映射到不同的 ID。为新任务选词表时，先看语料和切分要求，再选词表大小。

## 选择词表

| 使用场景 | 系列 | 可选档位 | 切分特点 |
| :--- | :--- | :--- | :--- |
| 中英混合文本 | [基础版](#基础版) | 80k、160k | 数字可以连成词片 |
| 中文、英文和代码混合 | [增强版](#增强版) | 40k、80k、160k、240k、320k | 可分别选择逐位切分数字（`id`）和限制多字节词片的 UTF-8 边界（`eu`） |
| 以中文为主的文本 | [中文版](#中文版) | 40k、80k、160k、240k、320k | 使用 WuDao 中文语料，所有档位均带 `id` 和 `eu` |
| 希望切分接近常规中文词界 | [结巴版](#结巴版) | 410k | 从 jieba 词典和词频构建，由 BytePiece 选择切分路径 |

档位是文件名中的标称大小。各下载表列出的**实际词表大小**对应刚加载时的 `tok.vocab_size`，包括 `0=<pad>`、`1=<bos>`、`2=<eos>` 三个内置符号。为下游模型设置嵌入表大小时，请在注册完额外符号后再读取 `tok.vocab_size`。

## 加载与核验

以下示例使用 BytePiece 1.0.2（[安装方法](../docs/guide.md#1-安装与快速上手)）。点击所选档位的链接，解压 ZIP，将同名 `.json` 的路径传给 `Tokenizer`。以[基础版 80k](https://raw.githubusercontent.com/bojone/bytepiece/main/models/bytepiece_80k.zip) 为例，在 `bytepiece_80k.json` 所在目录运行：

```python
from bytepiece import Tokenizer

tok = Tokenizer('bytepiece_80k.json')
text = '今天天气不错。'
ids = tok.encode(text)
assert tok.decode(ids) == text
```

**核对词表与切分。** `tok.vocab_size` 应为 `79896`，`ids` 应为 `[37037, 40950, 36144, 7518]`，对应「今天 / 天气 / 不错 / 。」。`str` 输入先做 NFC 规范化，再按 UTF-8 编码。上例原文已是 NFC 形式；一般文本往返后应与规范化结果比较。要查看实际字节边界，可用 `tok.ids_to_pieces(ids)`，见[使用指南 §3.1](../docs/guide.md#31-词片id-与文本)。

**核对文件格式。** 这批 JSON 以词片字节的 Base64 编码为键，每行一个词条，值为 `[ID, 可读文本, 原始频数]`。普通词片的 ID 从 3 开始，因此基础版 80k 的 79,893 个词条加 3 个内置符号，恰好得到 79,896。检查字节时以键为准。

**加载旧模型与另存。** 从 0.9.0 起，目录中的压缩包统一使用 `.json` 后缀。`Tokenizer` 也可按内容直接识别旧版 BytePiece `.model` 文件。若需反复加载，可用 `tok.save('bytepiece_80k.bpk')` 一并保存预建前缀树，再用 `Tokenizer('bytepiece_80k.bpk')` 加载，见[使用指南 §6.1](../docs/guide.md#61-三种保存方式)。

## 如何比较 B/Tok

**B/Tok** 是每个 token 平均覆盖的字节数。同一批文本上，B/Tok 越大，token 总数越少。上例共 21 个 UTF-8 字节，切成 4 个 token，单句的 B/Tok 为 `21 / 4 = 5.25`。评测多篇文档时，固定规范化方式、文档边界和特殊符号设置，使用默认的确定性分词，省去 `<bos>` 和 `<eos>`，再用**总字节数除以总 token 数**。

下表保留各系列发布时的 B/Tok 记录，「中文 B/Tok」只计中文切片。语料配比和评测切片会影响数值，宜先在同一系列、同一列内比较。以增强版 `eu` 240k 为例，这里的记录是 5.76；在[性能基准 §4](../docs/benchmarks.md#4-预训练词表)的中、英、代码三域留出集上，混合值为 4.212。为自己的任务选型时，请在同一批目标文档上复测候选词表。若还关心预测代价，可在相同语言模型设置下另测每字节预测比特数（BPB，越低越好）。

## 基础版

两档词表都在 38 GB 中英混合文本上训练，中文与英文的配比为 3:5。下例可帮助判断是否需要增强版的 `id` 约束：基础版 80k 把 `A123B` 切成 `A / 123 / B`。

| 下载 | 实际词表大小 | B/Tok |
| :--- | ---: | ---: |
| [bytepiece_80k](https://raw.githubusercontent.com/bojone/bytepiece/main/models/bytepiece_80k.zip) | 79,896 | 5.09 |
| [bytepiece_160k](https://raw.githubusercontent.com/bojone/bytepiece/main/models/bytepiece_160k.zip) | 159,896 | 5.34 |

## 增强版

增强版在 185 GB 混合语料上训练，中文、英文与代码的配比为 3:5:0.5。每档有四种词表，文件名记录了词表本身的切分约束，加载时直接使用对应的 JSON。

- **`id`：逐位切分 ASCII 数字。** `0`–`9` 各自成片。例如增强版 `id` + `eu` 80k 把 `A123B` 切成 `A / 1 / 2 / 3 / B`。
- **`eu`：限制多字节词片的边界。** 每个含两个或更多字节的词片都能单独按 UTF-8 解码。单字节词片仍可只含某个字符的一部分，见[中文版](#中文版)的例子。

按行选档位，按列选约束。标准版不加上述两项约束。每格上方是**实际词表大小及下载链接**，下方是 B/Tok。

| 档位 | 标准 | `id` | `eu` | `id` + `eu` |
| :--- | ---: | ---: | ---: | ---: |
| 40k | [39,843](https://raw.githubusercontent.com/bojone/bytepiece/main/models/bytepiece.plus.40k.zip)<br>4.63 | [39,857](https://raw.githubusercontent.com/bojone/bytepiece/main/models/bytepiece.id.plus.40k.zip)<br>4.51 | [39,842](https://raw.githubusercontent.com/bojone/bytepiece/main/models/bytepiece.eu.plus.40k.zip)<br>4.59 | [39,857](https://raw.githubusercontent.com/bojone/bytepiece/main/models/bytepiece.id.eu.plus.40k.zip)<br>4.65 |
| 80k | [79,812](https://raw.githubusercontent.com/bojone/bytepiece/main/models/bytepiece.plus.80k.zip)<br>5.13 | [79,827](https://raw.githubusercontent.com/bojone/bytepiece/main/models/bytepiece.id.plus.80k.zip)<br>4.96 | [79,816](https://raw.githubusercontent.com/bojone/bytepiece/main/models/bytepiece.eu.plus.80k.zip)<br>5.11 | [79,829](https://raw.githubusercontent.com/bojone/bytepiece/main/models/bytepiece.id.eu.plus.80k.zip)<br>5.08 |
| 160k | [159,846](https://raw.githubusercontent.com/bojone/bytepiece/main/models/bytepiece.plus.160k.zip)<br>5.56 | [159,868](https://raw.githubusercontent.com/bojone/bytepiece/main/models/bytepiece.id.plus.160k.zip)<br>5.34 | [159,831](https://raw.githubusercontent.com/bojone/bytepiece/main/models/bytepiece.eu.plus.160k.zip)<br>5.57 | [159,869](https://raw.githubusercontent.com/bojone/bytepiece/main/models/bytepiece.id.eu.plus.160k.zip)<br>5.41 |
| 240k | [239,858](https://raw.githubusercontent.com/bojone/bytepiece/main/models/bytepiece.plus.240k.zip)<br>5.74 | [239,888](https://raw.githubusercontent.com/bojone/bytepiece/main/models/bytepiece.id.plus.240k.zip)<br>5.50 | [239,862](https://raw.githubusercontent.com/bojone/bytepiece/main/models/bytepiece.eu.plus.240k.zip)<br>5.76 | [239,884](https://raw.githubusercontent.com/bojone/bytepiece/main/models/bytepiece.id.eu.plus.240k.zip)<br>5.55 |
| 320k | [319,768](https://raw.githubusercontent.com/bojone/bytepiece/main/models/bytepiece.plus.320k.zip)<br>5.83 | [319,808](https://raw.githubusercontent.com/bojone/bytepiece/main/models/bytepiece.id.plus.320k.zip)<br>5.58 | [319,767](https://raw.githubusercontent.com/bojone/bytepiece/main/models/bytepiece.eu.plus.320k.zip)<br>5.86 | [319,811](https://raw.githubusercontent.com/bojone/bytepiece/main/models/bytepiece.id.eu.plus.320k.zip)<br>5.61 |

## 中文版

中文版在近 200 GB 清洗后的 WuDao 中文语料上训练，五档都带 `id` 和 `eu`。若实际输入常夹杂英文或代码，可将同档增强版 `id` + `eu` 作为对照，分别统计中文和混合文本的 B/Tok。

**检查单字节边界。** 用中文版 80k 编码 `é` 得到 ID `[198, 172]`，对应 `b'\xc3'` 和 `b'\xa9'` 两个单字节词片。两者拼接后才能解码为 `é`。需要文本时，直接对整段 ID 调用 `tok.decode(ids)`。

| 下载 | 实际词表大小 | 中文 B/Tok |
| :--- | ---: | ---: |
| [bytepiece.zh.id.eu.40k](https://raw.githubusercontent.com/bojone/bytepiece/main/models/bytepiece.zh.id.eu.40k.zip) | 39,683 | 4.88 |
| [bytepiece.zh.id.eu.80k](https://raw.githubusercontent.com/bojone/bytepiece/main/models/bytepiece.zh.id.eu.80k.zip) | 79,363 | 5.34 |
| [bytepiece.zh.id.eu.160k](https://raw.githubusercontent.com/bojone/bytepiece/main/models/bytepiece.zh.id.eu.160k.zip) | 159,220 | 5.79 |
| [bytepiece.zh.id.eu.240k](https://raw.githubusercontent.com/bojone/bytepiece/main/models/bytepiece.zh.id.eu.240k.zip) | 239,066 | 5.99 |
| [bytepiece.zh.id.eu.320k](https://raw.githubusercontent.com/bojone/bytepiece/main/models/bytepiece.zh.id.eu.320k.zip) | 318,582 | 6.09 |

## 结巴版

这份词表从 [jieba](https://github.com/fxsjy/jieba) 的词典和词频转换而来，用增强版 `eu` 320k 补充标点、单字、英文和数字。直接加载下表中的词表只需 BytePiece。分词时由 BytePiece 按词片得分选择路径，词界可能与 jieba 有差异，尤其是在英文和数字部分。

例如，结巴版将开头的示例句切成「今天天气 / 不错 / 。」，基础版 80k 则把「今天」和「天气」分开。若任务要求特定词界，建议先核对这类切分，再比较 B/Tok。

| 下载 | 实际词表大小 | B/Tok | 中文 B/Tok |
| :--- | ---: | ---: | ---: |
| [bytepiece.jieba.410k](https://raw.githubusercontent.com/bojone/bytepiece/main/models/bytepiece.jieba.410k.zip) | 409,629 | 2.87 | 4.43 |

**历史吞吐记录。** 下表是中文单线程分词的实测区间。每条输入长 32～16,384 个字符，jieba 关闭隐马尔可夫模型（HMM）。原记录未列出软件版本和硬件配置。要估算部署吞吐，请在目标机器上按实际输入长度分布复测。

| 实现 | 吞吐（MB/s） |
| :--- | ---: |
| BytePiece · jieba | 40–52 |
| [jieba_fast](https://github.com/deepcs233/jieba_fast) | 2.9–3.3 |
| jieba | 1.6–1.7 |

<details>
<summary>从 jieba 词典转换</summary>

若要从本地词典重新构建词表，先安装 `jieba`，下载并解压 [bytepiece.eu.plus.320k](https://raw.githubusercontent.com/bojone/bytepiece/main/models/bytepiece.eu.plus.320k.zip)，在 `bytepiece.eu.plus.320k.json` 所在目录运行下例。这里需要 `eu` 版，因为代码会对多字节词片逐个调用 `decode()`。

脚本以「的」在两张表中的频数之比为缩放系数，调整 jieba 词频，再补入词典中缺少的词片。`drop_dead=True` 会去掉未被选中的词片并重新分配频数，见[使用指南 §2.5](../docs/guide.md#25-导入外部词频表)。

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

用 `Tokenizer('bytepiece.jieba.410k.bpk')` 加载结果，核对 `vocab_size` 和示例句的切分。重新构建时，词条和 ID 取决于所用的 `dict.txt` 和剪枝结果。若需与已发布的 ID 映射一致，请使用上表的 ZIP。

</details>
