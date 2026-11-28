[中文|[English](https://github.com/bojone/bytepiece/blob/main/README_en.md)]

# BytePiece
BytePiece是一个Byte-based的Unigram分词器，由于采用了新的训练算法，所以压缩率通常比现有Tokenizer更高，同时支持多线程加速训练。此外，它直接操作文本的UTF-8 Bytes，几乎不进行任何的预处理，所以更加纯粹和语言无关。

**`0.8.1`（自 `0.6.3` 全面升级）**：核心分词与训练已迁移至内置 C++17 引擎（双数组 Trie + 紧凑哈希表 + 共享内存多线程），**彻底移除 `pyahocorasick` 与 `Cython` 依赖**，训练与分词大幅提速、内存显著下降；同时修复了 BNLM 训练中 `ensure_unicode=True` 的低频字断流问题，并补齐 `pickle`、`.bpk` `mmap` 毫秒级加载、HF/Transformers/SP 导出、特殊符号控制、模板/FIM/Chat（含 SFT 掩码）、Offset/截断/填充与流式解码等 LLM 生产管线能力（版本详情见[更新日志](https://github.com/bojone/bytepiece/blob/main/docs/CHANGELOG.md)）。

## 文档

- [使用指南](https://github.com/bojone/bytepiece/blob/main/docs/guide.md)（[English](https://github.com/bojone/bytepiece/blob/main/docs/guide_en.md)）：训练参数、分词与批处理、特殊 Token、下游 LLM 管线、模型保存与生态导出的完整示例及 API 速查。
- [算法数学原理](https://github.com/bojone/bytepiece/blob/main/docs/algorithm.md)（[English](https://github.com/bojone/bytepiece/blob/main/docs/algorithm_en.md)）：BNLM 训练推导、Viterbi 分词、候选词剪枝与完美采样证明。
- [代码实现解析](https://github.com/bojone/bytepiece/blob/main/docs/implementation.md)（[English](https://github.com/bojone/bytepiece/blob/main/docs/implementation_en.md)）：对照 `trainer.py`、`tokenizer.py` 与 `_core.cpp` 的数据结构与性能优化解析。
- [性能对比与可复现基准](https://github.com/bojone/bytepiece/blob/main/docs/benchmarks.md)（[English](https://github.com/bojone/bytepiece/blob/main/docs/benchmarks_en.md)）：`0.6.3` → `0.8.1` 演进对比、主流库确定性与随机分词实测、`ensure_unicode` 修复收益分析、路线图，以及一键复现脚本（[`docs/run_benchmark.py`](https://github.com/bojone/bytepiece/blob/main/docs/run_benchmark.py)）。
- [更新日志](https://github.com/bojone/bytepiece/blob/main/docs/CHANGELOG.md)（[English](https://github.com/bojone/bytepiece/blob/main/docs/CHANGELOG_en.md)）：`0.8.0`、`0.8.1` 及后续版本的变更记录。
- [测试套件](https://github.com/bojone/bytepiece/blob/main/tests/README.md)（[English](https://github.com/bojone/bytepiece/blob/main/tests/README_en.md)）：全参数矩阵、API 闭环、模糊压测、回归锚点与 Sanitizer 运行说明。
- 博客文章：[BytePiece：更纯粹、更高压缩率的Tokenizer](https://kexue.fm/archives/9752)、[随机分词浅探](https://kexue.fm/archives/9768)、[随机分词再探](https://kexue.fm/archives/9811)。

## 性质

理想的Tokenizer及其训练算法，应该具备以下特点：
- 无损重构
- 高压缩率
- 语言无关
- 数据驱动
- 训练友好

目前主流的[SentencePiece](https://github.com/google/sentencepiece)，事实上已经基本具备以上特性，但仍存在一些问题。比如：它支持BPE和Unigram两种算法，BPE压缩率往往更高一些，但训练极慢，而且非常耗内存；它还是对文本进行了少许语言相关的预处理的，所以“语言无关”这一点也不够纯粹。此外，它是用C++写的，对于多数用户来说就是黑箱，因此也不利于研究和修改。

BytePiece构思了新的基于 **Byte-based N-gram Language Model（BNLM）** 的训练方式，能获得更高压缩率的词表，同时支持多线程训练，同等语料下相比SentencePiece的BPE和Unigram训练均有明显加速。此外，BytePiece还提供了比[Subword Regularization](https://arxiv.org/abs/1804.10959)更加高效的随机分词算法。

## 原理

BytePiece并非单纯基于Byte-based和多线程来重写已有的Unigram模型，而是为Unigram设计了新的训练方案，这是它压缩率更高的关键原因之一。

新的训练方案基于N-gram语言模型的新词发现算法，首次提出于笔者7年前的博客[《【中文分词系列】 5. 基于语言模型的无监督分词》](https://kexue.fm/archives/3956)，细节请移步阅读。

至于新的随机分词算法，则可以参考[《随机分词浅探：从Viterbi Decoding到Viterbi Sampling》](https://kexue.fm/archives/9768)和[《随机分词再探：从Viterbi Sampling到完美采样算法》](https://kexue.fm/archives/9811)。

## 安装

BytePiece运行在Python 3.8+上，运行时仅依赖 `numpy` 和 `tqdm`。从源码安装只需要支持 C++17 的编译器（gcc/clang/MSVC）：
```bash
pip install bytepiece==0.8.1
# 或在源码目录下执行
pip install .
```
可选依赖：Jinja2 对话模板需 `jinja2`（也可直接传入 Python 函数模板）；导出 HuggingFace 模型需 `tokenizers`；转为 `PreTrainedTokenizerFast` 需 `transformers`。

## 快速上手

BytePiece 对外主要包含 `Trainer`（训练）和 `Tokenizer`（分词）两个类。几行代码即可完成训练与分词闭环：

```python
from bytepiece import Trainer

corpus = ['今天天气还行', '今天的天气真好！', '这是一家不错的餐厅', '这个主意不错，大家都觉得可行。']
tokenizer = Trainer(max_vocab_size=1000, min_count=2).train(corpus, workers=4, verbose=False).to_tokenizer()
ids = tokenizer.encode('今天天气不错')
assert tokenizer.decode(ids) == '今天天气不错'
print([p.decode() for p in tokenizer.ids_to_pieces(ids)])  # ['今天', '天气', '不错']
```

### 训练

训练需要遍历语料两遍，请传入 `list` 或可重复迭代的类（不支持一次性 Generator，语料无需全部载入内存）：
```python
import json
from bytepiece import Trainer

class corpus:
    def __iter__(self):
        with open('data_sample.json') as f:
            for l in f:
                yield json.loads(l)['text']

trainer = Trainer(order=6, max_vocab_size=100000, min_count=32)
trainer.train(corpus(), workers=64, batch_size=1000)
trainer.save('bytepiece.model')          # 旧版 JSON；用 'bytepiece.bpk' 则保存紧凑二进制
```

- `order`：N-gram 阶数（`1~7`），默认 `6`；`max_vocab_size`：目标词表上限（去冗后可能略少；传列表如 `[100000, 50000]` 可一次导出多档词表）；`min_count`：最低频次。
- `workers`：C++ 共享内存线程数，训练结果与线程数无关、完全确定。
- 可选约束：`isolate_digits=True` 将数字强制切为单字符；`ensure_unicode=True`（默认）保证多字节 token 可独立解码为合法 Unicode。
- 预留控制符：传入 `special_tokens=['<|im_start|>', '<|im_end|>']`，它们会计入 `max_vocab_size` 并固定占用 `3, 4, ...` 连续 ID，训练后用 `trainer.to_tokenizer()` 直接获得已注册好的分词器。

### 分词与批处理

```python
from bytepiece import Tokenizer

tokenizer = Tokenizer('bytepiece.model') # 加载 '.bpk' 时自动启用 mmap 零拷贝
texts = ['今天天气不错', 'Hello world!']
batch_ids = tokenizer.encode_batch(texts, num_threads=8)
# 零拷贝 NumPy 接口（大规模语料预处理推荐）：第 i 条文本对应 ids[offsets[i]:offsets[i+1]]
ids, offsets = tokenizer.encode_batch_flat(texts, num_threads=8)
```

进阶用法（特殊 Token 白/黑名单与防注入、`TemplateProcessor` 双句模板、FIM、Chat Template 与 SFT `{% generation %}` 回答掩码、截断/滑窗/Padding/Offset、流式解码、`save_pretrained` 与 HF/SP 导出）的完整示例请参阅 [使用指南](https://github.com/bojone/bytepiece/blob/main/docs/guide.md)。

## 性能摘要

开源语料同机实测（Xeon 8575C，中文维基 + 英文维基 + GitHub Python 各 32 MB 混合共 96 MB，50k 词表，32 线程；运行 `python docs/run_benchmark.py` 即可一键复现）：

|  | 训练时间↓ | 峰值内存↓ | 中文 B/tok↑ | 代码 B/tok↑ | 混合 B/tok↑ | 中文单线程↑ |
| :----: | :----: | :----: | :----: | :----: | :----: | :----: |
| **BytePiece 0.8.1** | **3.47 秒** | **877 MB** | **4.360** | **4.731** | **4.417** | **61.9 MB/s** |
| BytePiece `0.6.3`（旧版） | 75.38 秒 | 42,387 MB* | 4.330 | 4.742 | 4.410 | 3.9 MB/s |
| SP-Unigram `0.2.3`（流式全量） | 60.99 秒 | 1,884 MB | 4.184 | 2.357 | 3.269 | 31.9 MB/s |
| SP-BPE `0.2.3`（默认空白切分） | 9.24 秒 | 1,683 MB | 4.266 | 2.473 | 3.431 | 17.6 MB/s |
| SP-BPE-Raw `0.2.3`（关空白切分） | 22.77 秒 | 3,577 MB | 4.187 | 3.786 | 4.167 | 17.8 MB/s |
| HF `tokenizers` BPE `0.23.3` | 28.00 秒 | 2,931 MB | 4.025 | 3.614 | 3.893 | 3.2 MB/s |
| HF `tokenizers` Unigram `0.23.3` | 44.72 秒 | 2,842 MB | 3.986 | 3.031 | 3.319 | 2.1 MB/s |

> **代际提升（`0.6.3` → `0.8.1`，同开源语料同参数）**：训练提速 **21.7 倍**，进程树峰值内存降至 **1/48**（*旧版 32 个 `multiprocessing` 子进程合计 RSS 42.4 GB，主进程自身 VmHWM 为 2,391 MB），中文单线程分词提速 **15.9 倍**，`.bpk` 模型加载由 141 ms 降至 **1.55 ms**；`0.8.1` 修复 `ensure_unicode` 低频字断流后，中文压缩率进一步提升，在中小规模语料（如 20 MB / `min_count=32`）上最高提升 **16.1%**，且直接加载旧版模型编码零差异。
>
> 混合压缩率为中文、英文、代码三域留出集的总字节数 ÷ 总 token 数（英文压缩率见详表）。`0.8.1` 中英代码单线程为 **61.9 / 28.0 / 33.8 MB/s**（中文长文 **79.7 MB/s**），32 线程 `encode_batch_flat` 三域达 **580 / 331 / 616 MB/s**；完美采样单线程为 **29.8 / 10.2 / 9.7 MB/s**（SP `0.2.3` 全路径采样的 **4.4～6.0 倍**）。三档规模完整对照、随机分词对比、`ensure_unicode` 开关对比及复现细节见 [性能对比与可复现基准](https://github.com/bojone/bytepiece/blob/main/docs/benchmarks.md)。

## 下载

下载开源的BytePiece模型请移步到[models](https://github.com/bojone/bytepiece/tree/main/models)。

## 引用

```
@misc{bytepiece2023,
  title={BytePiece: A more pure and effective tokenizer},
  author={Jianlin Su},
  year={2023},
  howpublished={\url{https://github.com/bojone/bytepiece}},
}
```

## 交流
QQ群：67729435，微信群请加机器人spaces_ac_cn
