<div align="center">

<p>
  <img src="https://raw.githubusercontent.com/bojone/bytepiece/main/docs/assets/banner.svg" alt="BytePiece — A Pure Byte-Based Minimum-Entropy Tokenizer" width="860"/>
</p>

<p align="center">
  <a href="https://pypi.org/project/bytepiece/"><img src="https://img.shields.io/badge/PyPI-v1.0.1-0D9488?style=flat-square&labelColor=334155" alt="PyPI v1.0.1"/></a>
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

不想从头训练？可直接[下载已有词表](https://github.com/bojone/bytepiece/blob/main/models/README.md)。更多训练、分词和保存示例见[使用指南](https://github.com/bojone/bytepiece/blob/main/docs/guide.md)。

## 核心特性

- **按预算训练**：`max_vocab_size` 设定词表上限，`min_compression` 设定训练集上平均每个 token 覆盖字节数的下限。两者可以单独设置，也可以同时设置。
- **高阶语言模型剪枝**：默认 `order=1`。指定 `order=6` 或 `'inf'`，可以让前文参与词片取舍。只有高阶训练需要安装 [`any-gram>=0.1.3`](https://github.com/bojone/any-gram)，分词时仍用同一个 Unigram 解码器。
- **确定性分词与完美采样**：默认选择概率最大的切分。设置 `alpha >= 0` 即可从所有合法切分中采样，固定种子时结果不随线程数变化。
- **批处理与模型对接**：支持多线程 NumPy 批量编码、流式解码、特殊符号、FIM 和对话模板，以及 Hugging Face 与 SentencePiece 导出。

## 算法原理

**Grow-and-Prune** 从 256 个单字节出发，分两步学习词表：

1. **Grow**：用当前词表做 Viterbi 分词，按合并熵损选出一批相邻词片，合并为新词。
2. **Prune**：用文档级留一法估计拆开每个词的代价，按删除熵损和预算剪枝。只在单篇文档中重复的长串，不一定值得留在词表里。

最终词表可以小于设定的上限。推理时，分词器在整段文本上寻找最大概率路径，或按路径概率采样。

[数学推导](https://github.com/bojone/bytepiece/blob/main/docs/algorithm.md) · [代码实现](https://github.com/bojone/bytepiece/blob/main/docs/implementation.md)

## 性能摘要

### 高阶剪枝改变了什么？

在 900 MB 中英代码混合语料上，固定词表上限为 64,000，使用 32 线程训练。**B/Tok** 表示每个 token 平均覆盖的字节数；**BPB-n** 表示用 n 阶语言模型预测留出集时，平均每个原文字节需要多少比特。前者越高，序列越短；后者越低，预测越容易。

| `order` | 实际词表 | 训练时间 | 峰值内存 | B/Tok ↑ | BPB-6 ↓ | BPB-∞ ↓ |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `1` | 63,999 | **23.04 s** | **1.96 GB** | **4.985** | 1.7203 | 1.7074 |
| `6` | 38,776 | 76.39 s | 8.52 GB | 3.712 | **1.6423** | 1.6217 |
| `'inf'` | 29,188 | 79.66 s | 9.47 GB | 3.170 | 1.6505 | **1.6082** |

`order='inf'` 将 BPB-∞ 降低了 **5.81%**，但同一段文本会切出更多 token。如果更关心序列长度，可以改用 `Trainer(min_compression=4.0, order='inf')`。在同一训练集上，它得到 35,467 个词，训练集为 4.048 B/Tok，留出集为 3.878 B/Tok。

![压缩率与高阶 BPB-∞ 的权衡（900 MB 跨库对比）](https://raw.githubusercontent.com/bojone/bytepiece/main/docs/assets/pareto_bpb_compression.svg)

### 训练与分词速度

在 96 MB 开源混合语料上，目标词表 50k，BytePiece 默认配置用 32 线程训练耗时 **3.96 秒**，峰值内存 **640 MB**。下图的编码吞吐均为单线程实测。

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
