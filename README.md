[中文|[English](https://github.com/bojone/bytepiece/blob/main/README_en.md)]

# BytePiece
BytePiece 是一个纯粹的 Byte-based Unigram 分词器：直接以 UTF-8 字节为基本单元，不做空格、标点或换行等预切分，通过 **Byte-based N-gram Language Model（BNLM）** 无监督训练获得高压缩率词表，并原生支持线性复杂度的**完美随机分词（Perfect Sampling）**。

**最新动态（`0.9.3`，相对上一版 `0.9.2`）**：新增**双向 BNLM 预分词与全延迟融合**（`direction='l2r' | 'r2l' | 'bi-am' | 'bi-gm'`），通过对称镜像扫描尽可能消除单向预分词的方向偏好——`bi-am` 在 96 / 300 / 900 MB 上混合 `BPB` 全面下降 **0.32%～0.58%**（中、英、代码分域 BPB 三档全胜 L2R），`bi-gm` 中文分域压缩率与 `BPB` 双升，且双向峰值内存压回接近单向水平（默认 `l2r` 与 `0.9.2` 逐位一致）。同时 **JSON 与 `.bpk`（v3）统一保存原始整数频数**，双向严格逐位无损互转并新增 `piece_count()`；**移除 `tqdm` 依赖**，改为内置 C++ 阶段进度日志（覆盖粗剪/细剪与边界校准），运行时仅依赖 `numpy`（详见[更新日志](https://github.com/bojone/bytepiece/blob/main/docs/CHANGELOG.md)）。

## 文档

- [使用指南](https://github.com/bojone/bytepiece/blob/main/docs/guide.md)（[English](https://github.com/bojone/bytepiece/blob/main/docs/guide_en.md)）：训练参数、分词与批处理、特殊 Token、下游 LLM 管线、模型保存与生态导出的完整示例及 API 速查。
- [算法数学原理](https://github.com/bojone/bytepiece/blob/main/docs/algorithm.md)（[English](https://github.com/bojone/bytepiece/blob/main/docs/algorithm_en.md)）：BNLM 训练推导、整段 Viterbi 分词、候选词剪枝与完美采样证明。
- [代码实现解析](https://github.com/bojone/bytepiece/blob/main/docs/implementation.md)（[English](https://github.com/bojone/bytepiece/blob/main/docs/implementation_en.md)）：对照 `trainer.py`、`tokenizer.py` 与 `_core.cpp` 的数据结构与性能优化解析。
- [性能对比与可复现基准](https://github.com/bojone/bytepiece/blob/main/docs/benchmarks.md)（[English](https://github.com/bojone/bytepiece/blob/main/docs/benchmarks_en.md)）：最新版与主流库在训练、确定性/随机分词与压缩率上的开源实测，以及一键复现脚本（[`docs/run_benchmark.py`](https://github.com/bojone/bytepiece/blob/main/docs/run_benchmark.py)）。
- [更新日志](https://github.com/bojone/bytepiece/blob/main/docs/CHANGELOG.md)（[English](https://github.com/bojone/bytepiece/blob/main/docs/CHANGELOG_en.md)）：自 `0.8.0` 起的版本变更记录。
- [测试套件](https://github.com/bojone/bytepiece/blob/main/tests/README.md)（[English](https://github.com/bojone/bytepiece/blob/main/tests/README_en.md)）：全参数矩阵、API 闭环、模糊压测、回归锚点与 Sanitizer 运行说明。
- 博客文章：[BytePiece：更纯粹、更高压缩率的Tokenizer](https://kexue.fm/archives/9752)、[随机分词浅探](https://kexue.fm/archives/9768)、[随机分词再探](https://kexue.fm/archives/9811)、[从子串到词：边界校准](https://kexue.fm/archives/12036)、[截断阈值的 Scaling Law](https://kexue.fm/archives/12042)。

## 核心特性

- **高压缩率与语言无关**：纯 UTF-8 字节流建模，无正则、空白或换行预切分；BNLM 结合显式 BOW/EOW 边界校准、无参数自适应频次阈值与无硬截断的统一二分渐进剪枝（频次粗筛 + 去冗 + 精确删除熵损精选），无需预定义词边界与多轮 EM，即可从语料统计中直接发现高质量词与跨行结构（如代码缩进 `\n    `）；可选双向预分词（`L2R / R2L / BI-AM / BI-GM`）进一步消除方向偏好。
- **极速训练与低内存**：内置 C++17 引擎（双数组 Trie + 开放寻址 Flat Hash + 共享内存多线程流水线），运行时仅依赖 `numpy`，训练结果与线程数严格无关。
- **整段精确解码与完美采样**：环形分数缓冲 + 1 字节长度回溯，提供单线程与 32 线程零拷贝 NumPy 批处理；完美采样严格服从全长玻尔兹曼分布，且同种子下跨线程数逐 token 可复现。
- **完备的 LLM 生产管线**：紧凑二进制 `.bpk`（`mmap` 毫秒级加载）与每行一词条的可读 `.json` 词表（均保留原始频数，双向逐位无损互转）、原生 `pickle`、正交 `atomic × special` 特殊符号控制、双句/FIM/Chat 模板（含 `{% generation %}` SFT 回答掩码）、Offset/截断/填充、流式 UTF-8 解码，以及 HuggingFace / Transformers / SentencePiece 导出。

## 算法原理

BytePiece 的高压缩率并非来自工程重写，而是源于为 Unigram 设计的 **BNLM 训练算法**（最早源于[《基于语言模型的无监督分词》](https://kexue.fm/archives/3956)）：将任意切分映射为字节级 N-gram 条件概率的组合，结合[显式 BOW/EOW 边界校准](https://kexue.fm/archives/12036)与[自适应频次阈值](https://kexue.fm/archives/12042)，用动态规划在无预边界的字节流上发现新词，再经“频次二分粗筛 + 去冗 + 精确删除熵损二分精选”的统一渐进剪枝得到紧凑词表。随机分词则基于[《从 Viterbi Decoding 到 Viterbi Sampling》](https://kexue.fm/archives/9768)与[《从 Viterbi Sampling 到完美采样算法》](https://kexue.fm/archives/9811)，在保持线性复杂度的同时实现精确的后验分布采样。数学推导详见[算法数学原理](https://github.com/bojone/bytepiece/blob/main/docs/algorithm.md)。

## 安装

BytePiece 运行在 Python 3.8+ 上，运行时仅依赖 `numpy`；从源码构建仅需支持 C++17 的编译器（gcc/clang/MSVC）：
```bash
pip install -U bytepiece
pip install .              # 或在源码目录下从源码构建安装
```
可选依赖：Jinja2 对话模板需 `jinja2`（也可直接传入 Python 函数模板）；导出 HuggingFace 模型需 `tokenizers`；转为 `PreTrainedTokenizerFast` 需 `transformers`。

## 快速上手

BytePiece 对外主要包含 `Trainer`（训练）和 `Tokenizer`（分词）两个类。几行代码即可完成训练与分词闭环：

```python
from bytepiece import Trainer

corpus = ['今天天气还行', '今天的天气真好！', '这是一家不错的餐厅', '这个主意不错，大家都觉得可行。']
tokenizer = Trainer(max_vocab_size=1000).train(corpus, workers=4, verbose=False)
ids = tokenizer.encode('今天天气不错')
assert tokenizer.decode(ids) == '今天天气不错'
print([p.decode() for p in tokenizer.ids_to_pieces(ids)])  # ['今天', '天气', '不错']
```

### 训练

训练需要遍历语料两遍或三遍（默认开启边界校准时为三遍），请传入 `list` 或可重复迭代的类（不支持一次性 Generator，语料无需全部载入内存）：
```python
import json
from bytepiece import Trainer

class corpus:
    def __iter__(self):
        with open('data_sample.json') as f:
            for l in f:
                yield json.loads(l)['text']

tokenizer = Trainer(order=6, max_vocab_size=100000).train(corpus(), workers=64)
tokenizer.save('bytepiece.bpk')          # 紧凑二进制（推荐）；用 'bytepiece.json' 则导出可读 JSON 便于查看词表
```

- `order`：N-gram 阶数（`1~7`），默认 `6`；`max_vocab_size`：目标词表上限（去冗后可能略少；传列表如 `[100000, 50000]` 时一次训练返回 `list[Tokenizer]`）；`min_count`：BNLM 的 N-gram 最低频次，默认 `'auto'` 按语料字节数与词表尺寸自动缩放（也可传正整数固定）。
- `workers`：C++ 共享内存线程数，训练结果与线程数无关、完全确定。
- 可选约束：`boundary_calibration=True`（默认）用初版词表校准 BOW/EOW 边界概率并重切分，显著减少短语粘连；`isolate_digits=True` 将数字强制切为单字符；`ensure_unicode=True`（默认）保证多字节 token 可独立解码为合法 Unicode。
- 预留控制符：传入 `special_tokens=['<|im_start|>', '<|im_end|>']`，它们会计入 `max_vocab_size` 并固定占用 `3, 4, ...` 连续 ID，返回的分词器已完成注册。
- 外部词频表：`Tokenizer({'你好': 100, '世界': 80}, prune=True)` 可直接将已有词频字典去冗并补齐 256 单字节，无需重新训练。

### 分词与批处理

```python
from bytepiece import Tokenizer

tokenizer = Tokenizer('bytepiece.bpk')   # 自动启用 mmap 零拷贝加载
texts = ['今天天气不错', 'Hello world!']
batch_ids = tokenizer.encode_batch(texts, num_threads=8)
# 零拷贝 NumPy 接口（大规模语料预处理推荐）：第 i 条文本对应 ids[offsets[i]:offsets[i+1]]
ids, offsets = tokenizer.encode_batch_flat(texts, num_threads=8)
```

进阶用法（特殊 Token 白/黑名单与防注入、`TemplateProcessor` 双句模板、FIM、Chat Template 与 SFT `{% generation %}` 回答掩码、截断/滑窗/Padding/Offset、流式解码、`save_pretrained` 与 HF/SP 导出）的完整示例请参阅 [使用指南](https://github.com/bojone/bytepiece/blob/main/docs/guide.md)。

## 性能摘要

开源语料同机实测（Xeon 8575C，中文维基 + 英文维基 + GitHub Python 各 32 MB 混合共 96 MB，50k 词表，32 线程；运行 `python docs/run_benchmark.py` 即可一键复现）：

|  | 训练时间↓ | 峰值内存↓ | 中文 B/Tok↑ | 代码 B/Tok↑ | 混合 B/Tok↑ | 混合 Bit/B↓ | 中文单线程↑ |
| :----: | :----: | :----: | :----: | :----: | :----: | :----: | :----: |
| **BytePiece 0.9.3（默认 L2R）** | **5.65 秒** | **885 MB** | 4.496 | 5.011 | 4.661 | **2.7530** | **61.2 MB/s** |
| SP-Unigram `0.2.3`（默认配置） | 70.32 秒 | 1,885 MB | 4.184 | 2.357 | 3.269 | 3.0984 | 26.5 MB/s |
| SP-Unigram `0.2.3`（压缩调优） | 91.79 秒 | 2,417 MB | 4.505 | 4.473 | 4.435 | 2.8675 | 26.9 MB/s |
| SP-BPE `0.2.3`（默认配置） | 13.27 秒 | 1,686 MB | 4.266 | 2.473 | 3.431 | 3.1758 | 15.0 MB/s |
| SP-BPE `0.2.3`（压缩调优） | 13.05 秒 | 2,333 MB | **4.639** | 4.507 | 4.507 | 2.9543 | 15.3 MB/s |
| SP-BPE-Raw `0.2.3`（默认配置，关空白切分） | 28.42 秒 | 3,579 MB | 4.187 | 3.786 | 4.167 | 3.0510 | 14.7 MB/s |
| SP-BPE-Raw `0.2.3`（压缩调优，关空白切分） | 27.48 秒 | 4,775 MB | 4.614 | **5.280** | **4.892** | 2.8583 | 15.2 MB/s |
| HF `tokenizers` BPE `0.23.3` | 28.00 秒 | 2,931 MB | 4.025 | 3.614 | 3.893 | 3.0644 | 3.2 MB/s |
| HF `tokenizers` Unigram `0.23.3` | 44.72 秒 | 2,842 MB | 3.986 | 3.031 | 3.319 | 3.2428 | 2.1 MB/s |

> **双评测指标**：压缩率（`B/Tok`，越高越好）为中英代码三域留出集总字节数 ÷ 总 token 数；`BPB`（`Bit/B`，越低越好）为按 token 对数概率计费的交叉熵码长（Unigram 取模型生成概率，BPE 取训练集分词频次拟合的一阶经验熵；英文分域数据见详表）。`0.9.3` 默认 `direction='l2r'`（开启 BOW/EOW 边界校准、自适应 BNLM 频次阈值与无硬截断统一剪枝，词表与 `0.9.2` 逐位一致；选 `'bi-am'` 时本表混合 `BPB` 进一步降至 **2.7369**，四模式对照见 `benchmarks` 3.4 节）；`run_benchmark.py` 默认同时评测 SP `0.2.3` **默认配置**与**压缩调优配置**（放开文字系统/数字/纯空白切分限制并采用后缀空格，调优过程见 `benchmarks` 3.6 节）。调优后贪心 `SP-BPE-Raw` 在等权压缩率（`B/Tok`）上更高，而 **BytePiece 在交叉熵（混合 `BPB`）、训练速度、峰值内存与分词吞吐上综合领先**。推理引擎自 `0.8.2` 起未变：中英代码单线程为 **61.2 / 27.7 / 35.5 MB/s**（中文长文 **80.4 MB/s**），32 线程 `encode_batch_flat` 三域达 **661 / 344 / 675 MB/s**；完美采样单线程为 **31.3 / 10.4 / 10.0 MB/s**（SP `0.2.3` 全路径采样的 **4.3～6.3 倍**）。扩大至 300 MB / 900 MB 语料时，训练仅需 **12.72 / 39.99 秒**，混合压缩率达 **4.659 / 5.276**，混合 BPB 为 **2.7279 / 2.5615**。三档规模完整对照、随机分词对比及复现细节见 [性能对比与可复现基准](https://github.com/bojone/bytepiece/blob/main/docs/benchmarks.md)。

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
