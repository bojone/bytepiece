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
  <a href="https://github.com/bojone/bytepiece/blob/main/docs/benchmarks.md">性能基准</a> &emsp; &emsp;
  <a href="https://github.com/bojone/bytepiece/blob/main/models/README.md">共享模型</a> ·
  <a href="https://github.com/bojone/bytepiece/blob/main/docs/CHANGELOG.md">更新日志</a> ·
  <a href="https://github.com/bojone/bytepiece/blob/main/tests/README.md">测试套件</a> |
  <a href="https://github.com/bojone/bytepiece/blob/main/README_en.md">English</a>
</p>

</div>

**BytePiece** 是一个以 UTF-8 字节为基本单元的 Unigram 分词器。它不按空格、标点或换行预切分，既能学到中文词语，也能把换行和缩进学成一个词片。

## 快速上手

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

[共享模型](https://github.com/bojone/bytepiece/blob/main/models/README.md)提供预训练词表。训练、分词和保存示例见[使用指南](https://github.com/bojone/bytepiece/blob/main/docs/guide.md)。

## 核心特性

- **按预算训练**：`max_vocab_size` 设定词表上限，`min_compression` 设定训练集上平均每个 token 覆盖字节数的下限。两者可以单独设置，也可以同时设置。
- **高阶剪枝**：默认 `order=1`。指定更高阶数时，用 [any-gram](https://github.com/bojone/any-gram) 评估删词，默认启用文档前缀缓存。设 `cache=False` 可单独使用基座。
- **确定性分词与完美采样**：默认选择概率最大的切分。设置 `alpha >= 0` 即可从所有合法切分中采样，固定种子时结果不随线程数变化。
- **批处理与模型对接**：支持多线程 NumPy 批量编码、流式解码、特殊符号、FIM 和对话模板，以及 Hugging Face 与 SentencePiece 导出。

## 算法原理

**Grow-and-Prune** 从 256 个单字节出发，分两步学习词表：

1. **Grow**：用当前词表做 Viterbi 分词，按一阶合并收益选出一批相邻词片，合并为新词。
2. **Prune**：用文档级留一法估计拆分各个词片的代价，按预测损失和预算剪枝。高阶剪枝至多执行两轮，每轮重新分词和统计词频。

高阶训练需要 `any-gram>=0.2.0`。在 Linux 或 macOS 上，准备 C++17 编译器后执行 `pip install -U "bytepiece[high-order]"`。例如，`Trainer(max_vocab_size=64000, order='inf')` 按带缓存的无穷阶模型剪枝。缓存只利用当前文档已经读到的前缀，换篇时清空。

最终词表可以小于上限。训练完成后，分词和采样只使用导出的 Unigram 词表。

[数学推导](https://github.com/bojone/bytepiece/blob/main/docs/algorithm.md) · [代码实现](https://github.com/bojone/bytepiece/blob/main/docs/implementation.md)

## 性能摘要

### 剪枝配置与留出集预测代价

在 900 MB 中英代码混合语料上，词表上限为 64,000，使用 16 线程训练。第一行为一阶剪枝，后三行均为无穷阶剪枝，分别使用 BytePiece 1.0.1 的旧基座、1.0.2 的新基座和新基座加缓存。每份词表都用 any-gram 0.2.0 在同一份 24 MB 留出集上测无穷阶 BPB。**行表示剪枝方式，最后两列表示评测方式。**

| 剪枝 | 实际词表 | 耗时 (s) | 峰值 (GiB) | 留出 B/Tok | Base BPB ↓ | + Cache BPB ↓ |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| 一阶 | 63,999 | 31.25 | 1.84 | 5.1724 | 1.571255 | 1.253233 |
| 0.1.3 基座 | 29,188 | 108.88 | 9.28 | 3.1775 | 1.473590 | 1.169013 |
| 0.2.0 基座 | 15,833 | 154.94 | 9.25 | 2.5752 | **1.467741** | 1.169774 |
| 0.2.0 + 缓存 | 30,349 | 181.67 | 7.76 | 3.1002 | 1.474727 | **1.167396** |

B/Tok 越高，序列越短；BPB 越低，预测代价越小。与 0.2.0 基座剪枝相比，开启缓存剪枝使留出集 token 数减少 **16.94%**，缓存评测的 BPB 从 1.169774 降至 1.167396。若以基座 BPB 为目标，本组最低值来自 `cache=False`。

![三个训练规模下，相对旧基座剪枝每千字节节省的比特数](https://raw.githubusercontent.com/bojone/bytepiece/main/docs/assets/pruning_comparison.svg)

### 训练与分词速度

在原有的 BytePiece 1.0.0 一阶横评中，96 MB 混合语料、50k 词表上限下的 32 线程训练耗时为 **3.96 秒**，峰值内存为 **640 MB**。下图的编码吞吐均为单线程实测。

![BytePiece 1.0.0 训练效率与编码吞吐对比](https://raw.githubusercontent.com/bojone/bytepiece/main/docs/assets/performance_overview.svg)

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

## 交流

QQ 群：67729435，微信群请加机器人 spaces_ac_cn
