[中文|[English](https://github.com/bojone/bytepiece/blob/main/README_en.md)]

# BytePiece
BytePiece 是一个纯粹的 Byte-based Unigram 分词器：直接以 UTF-8 字节为基本单元，不做空格、标点或换行等预切分，通过**确定性自底向上最小熵合并 + Grow-and-Prune 精剪**无监督训练获得高压缩率、低交叉熵词表，并原生支持线性复杂度的**完美随机分词（Perfect Sampling）**。

**最新动态（`0.9.4`，相对上一版 `0.9.3`）**：**正式移除历史 BNLM 引擎**，切换为全新的**确定性自底向上最小熵合并引擎（Minimum-Entropy Viterbi-BPE + Grow-and-Prune）**——从 256 个单字节起步，经十几轮满核整段精确单遍 Viterbi 批量合并与 6 态 UTF-8 合法前缀门控沿 $`1.5\times`$ 几何步长生长，在首个满足 $`|V| \ge 1.5K`$ 的节点顺路精剪导出目标词表（**多档导出与单档独立训练严格逐位一致**）。全规模（96 MB / 300 MB / 900 MB / 10 GB）在**训练速度、峰值内存、压缩率与混合 `BPB` 四项指标上全面超越 `0.9.3`**（96 MB 50k 训练仅 **`3.12s / 624 MB`**，900 MB 100k 仅 **`24.27s`**（64 线程 **`18.65s`**）；300 MB 与 900 MB 压缩率双双反超调优版 `SP-BPE-Raw`；10 GB 一次导出 `200k / 150k / 100k / 50k` 四档仅需 **`213.9s / 6.19 GB`**，较 `0.9.2` 省 **81.6%** 内存）。`Trainer` 接口同步精简，移除 `order`、`min_count`、`direction`、`boundary_calibration` 四个 BNLM 专属参数，彻底消除方向偏好与超参负担（详见[更新日志](https://github.com/bojone/bytepiece/blob/main/docs/CHANGELOG.md)）。

## 文档

- [使用指南](https://github.com/bojone/bytepiece/blob/main/docs/guide.md)（[English](https://github.com/bojone/bytepiece/blob/main/docs/guide_en.md)）：训练参数、分词与批处理、特殊 Token、下游 LLM 管线、模型保存与生态导出的完整示例及 API 速查。
- [算法数学原理](https://github.com/bojone/bytepiece/blob/main/docs/algorithm.md)（[English](https://github.com/bojone/bytepiece/blob/main/docs/algorithm_en.md)）：最小熵相邻对合并推导、Grow-and-Prune 剪枝、与经典 BPE 的本质差异、整段 Viterbi 分词与完美采样证明。
- [代码实现解析](https://github.com/bojone/bytepiece/blob/main/docs/implementation.md)（[English](https://github.com/bojone/bytepiece/blob/main/docs/implementation_en.md)）：对照 `trainer.py`、`tokenizer.py` 与 `_core.cpp` 的数据结构与性能优化解析。
- [性能对比与可复现基准](https://github.com/bojone/bytepiece/blob/main/docs/benchmarks.md)（[English](https://github.com/bojone/bytepiece/blob/main/docs/benchmarks_en.md)）：最新版与主流库在训练、确定性/随机分词与压缩率上的开源实测，以及一键复现脚本（[`docs/run_benchmark.py`](https://github.com/bojone/bytepiece/blob/main/docs/run_benchmark.py)）。
- [更新日志](https://github.com/bojone/bytepiece/blob/main/docs/CHANGELOG.md)（[English](https://github.com/bojone/bytepiece/blob/main/docs/CHANGELOG_en.md)）：自 `0.8.0` 起的版本变更记录。
- [测试套件](https://github.com/bojone/bytepiece/blob/main/tests/README.md)（[English](https://github.com/bojone/bytepiece/blob/main/tests/README_en.md)）：全参数矩阵、API 闭环、模糊压测、回归锚点与 Sanitizer 运行说明。
- 博客文章：[BytePiece：更纯粹、更高压缩率的Tokenizer](https://kexue.fm/archives/9752)、[最小熵原理（二）：“当机立断”之词库构建](https://kexue.fm/archives/5476)、[随机分词浅探](https://kexue.fm/archives/9768)、[随机分词再探](https://kexue.fm/archives/9811)。

## 核心特性

- **高压缩率、低交叉熵且零人工预切分**：纯 UTF-8 字节流起步，无正则、空白或换行预切分；通过多轮全局 Viterbi + 精确一元合并熵减 $`\Delta\mathrm{NLL}`$ 批量生长与 Grow-and-Prune 精确删除熵损修剪，天然无方向偏好、无超参负担，即可同时兼得超越贪心 BPE 的高压缩率与全表最低的交叉熵（`BPB`），自然发现跨行结构（如代码缩进 `\n    `）；还可选设 `order=n` / `'inf'`（配合 `any-gram>=0.1.2`）进一步面向高阶条件交叉熵 $`\text{BPB-}n`$ / $`\text{BPB-}\infty`$ 剪枝。
- **极速训练与超低内存**：内置 C++17 引擎（整段精确单遍 Viterbi 解码 + 8 字节紧凑分片哈希表 `PackedPairMap` + 16 MiB 分块内存 / 超限匿名 `pread` 顺序溢盘），运行时仅依赖 `numpy`，训练结果与线程数、存储模式严格无关。
- **整段精确解码与完美采样**：环形分数缓冲 + O(1) 节点直取回溯（超长文本自动切换 1 字节长度回溯），提供单线程与 32 线程零拷贝 NumPy 批处理；完美采样严格服从全长玻尔兹曼分布，且同种子下跨线程数逐 token 可复现。
- **完备的 LLM 生产管线**：紧凑二进制 `.bpk`（`mmap` 毫秒级加载）与每行一词条的可读 `.json` 词表（均保留原始频数，双向逐位无损互转）、原生 `pickle`、正交 `atomic × special` 特殊符号控制、双句/FIM/Chat 模板（含 `{% generation %}` SFT 回答掩码）、Offset/截断/填充、流式 UTF-8 解码，以及 HuggingFace / Transformers / SentencePiece 导出。

## 算法原理

BytePiece `0.9.4` 回归并彻底工程化了[《最小熵原理（二）：“当机立断”之词库构建》](https://kexue.fm/archives/5476)中的局部最小熵合并准则：从 256 个单字节起步，每轮以当前词表对全语料做确定性全局 Viterbi 切分，对所有相邻 token 对计算精确的一元负对数似然下降量 $`\Delta\mathrm{NLL}(u, v)`$，沿无截断的 $`1.5\times`$ 几何步长批量并入最优新词（`ensure_unicode=True` 时经 6 态 UTF-8 合法前缀门控封杀跨字符残片），并在首个满足 $`|V| \ge 1.5K`$ 的生长节点通过精确删除熵损（Grow-and-Prune）清理过渡残片并导出目标词表。相比经典 BPE 的五万次单步串行链表改写，本算法仅需十几轮满核只读流式扫描且不维护倒排位置索引，在无预切分场景下速度领先约一个数量级、内存仅为十分之一左右。随机分词基于[《从 Viterbi Decoding 到 Viterbi Sampling》](https://kexue.fm/archives/9768)与[《从 Viterbi Sampling 到完美采样算法》](https://kexue.fm/archives/9811)。数学推导详见[算法数学原理](https://github.com/bojone/bytepiece/blob/main/docs/algorithm.md)。

## 安装

BytePiece 运行在 Python 3.8+ 上，运行时仅依赖 `numpy`；从源码构建仅需支持 C++17 的编译器（gcc/clang/MSVC）：
```bash
pip install -U bytepiece
pip install .              # 或在源码目录下从源码构建安装
```
可选依赖：高阶训练（`order >= 2` / `'inf'`）需 `any-gram>=0.1.2`；Jinja2 对话模板需 `jinja2`（也可直接传入 Python 函数模板）；导出 HuggingFace 模型需 `tokenizers`；转为 `PreTrainedTokenizerFast` 需 `transformers`。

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

请传入 `list` 或可重复迭代的语料类（不支持一次性 Generator；小中语料自动缓存在紧凑内存块中，超大语料自动切入匿名临时文件顺序 `pread` 流式读取，全程内存可控）：
```python
import json
from bytepiece import Trainer

class corpus:
    def __iter__(self):
        with open('data_sample.json') as f:
            for l in f:
                yield json.loads(l)['text']

tokenizer = Trainer(max_vocab_size=100000).train(corpus(), workers=64)
tokenizer.save('bytepiece.bpk')          # 紧凑二进制（推荐）；用 'bytepiece.json' 则导出可读 JSON 便于查看词表
```

- `max_vocab_size`：目标词表上限（去冗后可能略少；传列表如 `[100000, 50000]` 时一次训练返回 `list[Tokenizer]`）；`max_piece_length`：单个词片最大字节长度（默认 `36`，传 `None` 或 `math.inf` 不限制）。
- `workers`：C++ 共享内存线程数，训练结果与线程数无关、完全确定。
- 高阶训练：`order=1`（默认，零额外依赖）优化一元 `BPB-1`；安装 `any-gram>=0.1.2` 后可设 `order=6` 或 `'inf'`，在剪枝阶段以文档级 LOO 微扰直接优化高阶 $`\text{BPB-}n`$ / $`\text{BPB-}\infty`$。
- 可选约束：`isolate_digits=True` 将数字强制切为单字符；`ensure_unicode=True`（默认）保证多字节 token 可独立解码为合法 Unicode。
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
| **BytePiece 0.9.4（最新版）** | **3.12 秒** | **624 MB** | 4.555 | 5.264 | 4.864 | **2.7277** | **61.2 MB/s** |
| BytePiece `0.9.3`（旧 BNLM, L2R） | 4.89 秒 | 860 MB | 4.496 | 5.011 | 4.661 | 2.7530 | 61.2 MB/s |
| SP-Unigram `0.2.3`（默认配置） | 70.32 秒 | 1,885 MB | 4.184 | 2.357 | 3.269 | 3.0984 | 26.5 MB/s |
| SP-Unigram `0.2.3`（压缩调优） | 91.79 秒 | 2,417 MB | 4.505 | 4.473 | 4.435 | 2.8675 | 26.9 MB/s |
| SP-BPE `0.2.3`（默认配置） | 13.27 秒 | 1,686 MB | 4.266 | 2.473 | 3.431 | 3.1758 | 15.0 MB/s |
| SP-BPE `0.2.3`（压缩调优） | 13.05 秒 | 2,333 MB | **4.639** | 4.507 | 4.507 | 2.9543 | 15.3 MB/s |
| SP-BPE-Raw `0.2.3`（默认配置，关空白切分） | 28.42 秒 | 3,579 MB | 4.187 | 3.786 | 4.167 | 3.0510 | 14.7 MB/s |
| SP-BPE-Raw `0.2.3`（压缩调优，关空白切分） | 27.48 秒 | 4,775 MB | 4.614 | **5.280** | **4.892** | 2.8583 | 15.2 MB/s |
| HF `tokenizers` BPE `0.23.3` | 28.00 秒 | 2,931 MB | 4.025 | 3.614 | 3.893 | 3.0644 | 3.2 MB/s |
| HF `tokenizers` Unigram `0.23.3` | 44.72 秒 | 2,842 MB | 3.986 | 3.031 | 3.319 | 3.2428 | 2.1 MB/s |

> **双评测指标**：压缩率（`B/Tok`，越高越好）为中英代码三域留出集总字节数 ÷ 总 token 数；`BPB`（`Bit/B`，越低越好）为按 token 对数概率计费的交叉熵码长（Unigram 取模型生成概率，BPE 取训练集分词频次拟合的一阶经验熵；英文分域数据见详表）。`0.9.4` 在 96 MB 上将压缩率追近贪心 `SP-BPE-Raw`（`4.864` vs `4.892`），同时将交叉熵压至全表最低（**`2.7277`**）、训练耗时压至 **`3.12 秒`**（仅为 `SP-BPE-Raw` 的 **1/8.8**，峰值内存仅为其 **1/7.7**）。扩大至 300 MB（50k）/ 900 MB（100k）语料时，`0.9.4` 仅需 **6.86 / 24.27 秒**（64 线程 900 MB 仅 **18.65 秒**）、峰值内存 **1.07 / 2.46 GB**，混合压缩率达 **4.925 / 5.550**（均反超调优 `SP-BPE-Raw` 的 `4.904 / 5.544`），混合 `BPB` 降至 **2.7074 / 2.5407**；10 GB 一次训练导出 `200k / 150k / 100k / 50k` 四档仅需 **213.9 秒 / 6.19 GB 内存**（较 `0.9.2` 省 81.6% 内存，且**每档与单独训练 100% 逐位一致**，200k 达 `B/Tok = 6.191`，`BPB = 2.4268`；50k 达 `B/Tok = 4.927`，`BPB = 2.7223`）。推理速度参考 `0.8.2` 同机基准：中英代码单线程为 **61.2 / 27.7 / 35.5 MB/s**（中文长文 **80.4 MB/s**），32 线程 `encode_batch_flat` 三域达 **661 / 344 / 675 MB/s**；完美采样单线程为 **31.3 / 10.4 / 10.0 MB/s**（SP `0.2.3` 全路径采样的 **4.3～6.3 倍**），`0.9.4` 进一步优化了 `best_node` O(1) 回溯使常规文档推理再提速约 6%～9%。全规模对照、与 BPE 的速度归因分析及复现细节见 [性能对比与可复现基准](https://github.com/bojone/bytepiece/blob/main/docs/benchmarks.md)。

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
