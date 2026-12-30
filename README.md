<div align="center">

<p>
  <img src="https://raw.githubusercontent.com/bojone/bytepiece/main/docs/assets/banner.svg" alt="BytePiece — A Pure Byte-Based Minimum-Entropy Tokenizer" width="860"/>
</p>

<p align="center">
  <a href="https://pypi.org/project/bytepiece/"><img src="https://img.shields.io/badge/PyPI-v1.0.2-0D9488?style=flat-square&labelColor=334155" alt="PyPI v1.0.2"/></a>
  <a href="https://www.python.org/"><img src="https://img.shields.io/badge/Python-3.8%2B-D97706?style=flat-square&labelColor=334155" alt="Python 3.8+"/></a>
  <a href="https://github.com/bojone/bytepiece/blob/main/LICENSE"><img src="https://img.shields.io/badge/License-Apache_2.0-64748B?style=flat-square&labelColor=334155" alt="Apache-2.0"/></a>
</p>

<p align="center">
  <a href="https://github.com/bojone/bytepiece/blob/main/docs/guide.md">使用指南</a> ·
  <a href="https://github.com/bojone/bytepiece/blob/main/docs/algorithm.md">算法原理</a> ·
  <a href="https://github.com/bojone/bytepiece/blob/main/docs/implementation.md">代码实现</a> ·
  <a href="https://github.com/bojone/bytepiece/blob/main/docs/benchmarks.md">性能基准</a> ·
  <a href="https://github.com/bojone/bytepiece/blob/main/models/README.md">共享模型</a> ·
  <a href="https://github.com/bojone/bytepiece/blob/main/docs/CHANGELOG.md">更新日志</a> ·
  <a href="https://github.com/bojone/bytepiece/blob/main/tests/README.md">测试套件</a> &nbsp;|&nbsp;
  <a href="https://github.com/bojone/bytepiece/blob/main/README_en.md">English</a>
</p>

</div>

**BytePiece** 是一个以字节为基本单元的 Unigram 分词器。它从语料中学习词片及其分数。给定一段输入，默认选择词片总分最高的切分。空格、标点和换行都可以成为词片的一部分，例如代码中的换行和缩进可以合成一个 token。

只用四句话训练，能把「今天天气不错」切成哪些词片？下面的语料里出现过「今天」「天气」和「不错」，却没有出现过这个完整的句子。

## 快速上手

需要 Python 3.8+ 和 NumPy。若从源码安装，还需支持 C++17 的编译器。

```bash
pip install -U bytepiece
```

```python
from bytepiece import Trainer

corpus = [
    '今天天气还行',
    '今天的天气真好！',
    '这是一家不错的餐厅',
    '这个主意不错，大家都觉得可行。',
]
trainer = Trainer(max_vocab_size=1000)
tok = trainer.train(corpus, verbose=False)
ids = tok.encode('今天天气不错')
print([p.decode() for p in tok.ids_to_pieces(ids)])
assert tok.decode(ids) == '今天天气不错'
```

```text
['今天', '天气', '不错']
```

**看一个词片。** 「天气」在前两句中都出现过。模型把它学成了一个词片，用一个 ID 表示它的 6 个 UTF-8 字节。示例中的三个词片都能单独解码。一般情况下，一个字符可能分属几个词片，恢复文本时应像最后一行那样解码整个 ID 序列。

**看整句。** 六个汉字共 18 字节，切成 3 个 token，平均每个 token 覆盖 6 字节，记作 6 B/Tok。这个比值描述序列有多短。要知道序列有多容易预测，还需要用语言模型打分。

## 核心特性

| 要回答的问题 | 接口与约定 |
| :--- | :--- |
| 可以处理哪些输入？ | `str` 先做 NFC 规范化，再编码为 UTF-8；`bytes` 保留原始字节。训练得到的词表保留全部 256 个单字节。 |
| 怎样控制词表大小和序列长度？ | `max_vocab_size` 设定词表上限，`min_compression` 指定训练集的目标 B/Tok 下限。两者可单独或同时设置，冲突时优先满足词表上限。 |
| 怎样选择剪枝模型？ | 默认 `order=1`。更高阶数用 [any-gram](https://github.com/bojone/any-gram) 评估删词，默认开启文档前缀缓存；`cache=False` 只用基座。 |
| 同一段输入能有多种切分吗？ | `encode()` 默认用 Viterbi 选择总分最高的切分。设 `alpha >= 0` 则按切分得分采样；`alpha=0` 时，各种合法切分等概率。固定种子和批次后，采样结果与线程数无关。 |
| 怎样批量处理文档？ | `encode_batch()` 返回逐篇 ID 列表，`encode_batch_flat()` 返回连续的 NumPy 数组和文档偏移量。两者都支持多线程。 |
| 怎样接入下游模型？ | [使用指南](https://github.com/bojone/bytepiece/blob/main/docs/guide.md)介绍特殊符号、中间填充（FIM）训练、对话模板、流式解码，以及如何导出到 Hugging Face 和 SentencePiece。[共享模型](https://github.com/bojone/bytepiece/blob/main/models/README.md)提供预训练词表。 |

## 算法原理

**词表怎样学出来？** Grow-and-Prune 从全部 256 个单字节出发，先扩充候选词表，再判断哪些词片值得保留。

| 阶段 | 要比较的两种切分 | 选择依据 |
| :--- | :--- | :--- |
| 生长（Grow） | 保留相邻词片 `u`、`v`，或把它们合成 `uv` | 按一阶模型估计合并能节省多少代价，分批加入有收益的词片。 |
| 剪枝（Prune） | 保留 `uv`，或禁用它并用其余词片重新切分这段字节 | 用文档级留一统计估计拆分对预测代价的影响，结合词表和序列长度预算选择删除集合。 |

**高阶模型用在哪里？** `order` 决定剪枝时用什么模型评估拆分。即使采用无穷阶剪枝，生长时仍按一阶合并收益选词。高阶剪枝至多两轮，每轮都用当前词表重新切分语料、统计词频。最终词表可以小于上限；训练结束后，分词和采样只需导出的 Unigram 词表。

在 Linux 或 macOS 上准备好 C++17 编译器后，执行 `pip install -U "bytepiece[high-order]"` 即可安装高阶训练依赖 `any-gram>=0.2.0`。例如，`Trainer(max_vocab_size=64000, order='inf')` 使用带缓存的无穷阶模型剪枝。缓存只读取本篇已见的前缀，换篇时清空。

[算法推导](https://github.com/bojone/bytepiece/blob/main/docs/algorithm.md) · [代码实现](https://github.com/bojone/bytepiece/blob/main/docs/implementation.md) · [高阶拆分评分](https://github.com/bojone/any-gram/blob/main/docs/perturbation.md)

## 性能摘要

### 剪枝配置与留出集预测代价

**固定训练语料，改变剪枝方式。** 四份词表都在 900 MB 中文、英文和代码上用 16 线程训练，词表上限为 64,000。第一行用一阶剪枝，后三行用无穷阶剪枝。行内版本号指剪枝所用的 any-gram：0.1.3 搭配 BytePiece 1.0.1，0.2.0 搭配 BytePiece 1.0.2。

每份词表都重新编码训练集和同一份 24 MB 留出集，再用 any-gram 0.2.0 拟合并评测无穷阶 BPB（每字节比特数）。**沿列比较剪枝方式，沿行比较评测时开关缓存的效果。**

| 剪枝 | 实际词表 | 耗时 (s) | 峰值 (GiB) | 留出 B/Tok | Base BPB ↓ | + Cache BPB ↓ |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| 一阶 | 63,999 | 32.11 | 1.83 | 5.1724 | 1.571255 | 1.253233 |
| 0.1.3 基座 | 29,188 | 119.62 | 9.27 | 3.1775 | 1.473590 | 1.169013 |
| 0.2.0 基座 | 15,834 | 141.99 | 8.32 | 2.5943 | **1.467774** | 1.170010 |
| 0.2.0 + 缓存 | 30,204 | 144.30 | 7.29 | 3.1407 | 1.474282 | **1.166264** |

B/Tok 越高，序列越短；BPB 越低，预测代价越小。与 0.2.0 基座剪枝相比，开启缓存剪枝使留出集 token 数减少 **17.40%**，缓存评测的 BPB 从 1.170010 降至 1.166264。若以基座 BPB 为目标，本组最低值来自 `cache=False`。

![三个训练规模下，相对旧基座剪枝每千字节节省的比特数](https://raw.githubusercontent.com/bojone/bytepiece/main/docs/assets/pruning_comparison.svg)

### 训练与分词速度

在 96 MB 混合语料上，BytePiece 1.0.2 使用默认一阶剪枝、50k 词表上限、32 线程，训练和保存共耗时 **4.32 秒**，进程峰值为 **646.8 MiB**。所得词表含 49,995 项，单线程编码中文、英文、代码分别达到 48.1、23.6、30.2 MB/s。

[完整基准与复现命令](https://github.com/bojone/bytepiece/blob/main/docs/benchmarks.md) · [版本变化与迁移说明](https://github.com/bojone/bytepiece/blob/main/docs/CHANGELOG.md)

## 延伸阅读（作者博客）

- [《BytePiece：更纯粹、更高压缩率的Tokenizer》](https://kexue.fm/archives/9752)
- [《最小熵原理（二）：“当机立断”之词库构建》](https://kexue.fm/archives/5476)
- [《随机分词浅探：从Viterbi Decoding到Viterbi Sampling》](https://kexue.fm/archives/9768)
- [《随机分词再探：从Viterbi Sampling到完美采样算法》](https://kexue.fm/archives/9811)

## 引用

```bibtex
@misc{bytepiece2023,
  title={{BytePiece}: A Pure Byte-Based Minimum-Entropy Tokenizer},
  author={Jianlin Su},
  year={2023},
  howpublished={\url{https://github.com/bojone/bytepiece}},
}
```

## 许可证

[Apache License 2.0](https://github.com/bojone/bytepiece/blob/main/LICENSE)

## 交流

QQ 群：67729435。加入微信群，请添加机器人 `spaces_ac_cn`。
