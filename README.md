<div align="center">

<img src="https://raw.githubusercontent.com/bojone/bytepiece/main/docs/assets/banner.svg" alt="BytePiece — Pure Byte-Based Any-Order Minimum-Entropy Tokenizer" width="860"/>

<p align="center">
  <a href="https://pypi.org/project/bytepiece/"><img src="https://img.shields.io/badge/PyPI-v1.0.0-0D9488?style=flat-square&labelColor=334155" alt="PyPI v1.0.0"/></a>
  <a href="https://www.python.org/"><img src="https://img.shields.io/badge/Python-3.8%2B-D97706?style=flat-square&labelColor=334155" alt="Python 3.8+"/></a>
  <a href="https://github.com/bojone/bytepiece/blob/main/LICENSE"><img src="https://img.shields.io/badge/License-Apache_2.0-64748B?style=flat-square&labelColor=334155" alt="Apache-2.0"/></a>
</p>

<p align="center">
  <strong>简体中文</strong> · <a href="https://github.com/bojone/bytepiece/blob/main/README_en.md">English</a>
  &nbsp;&nbsp;|&nbsp;&nbsp;
  <a href="https://github.com/bojone/bytepiece/blob/main/docs/guide.md">使用指南</a> ·
  <a href="https://github.com/bojone/bytepiece/blob/main/docs/algorithm.md">算法原理</a> ·
  <a href="https://github.com/bojone/bytepiece/blob/main/docs/implementation.md">代码实现</a> ·
  <a href="https://github.com/bojone/bytepiece/blob/main/docs/benchmarks.md">性能基准</a> ·
  <a href="https://github.com/bojone/bytepiece/blob/main/docs/CHANGELOG.md">更新日志</a> ·
  <a href="https://github.com/bojone/bytepiece/blob/main/tests/README.md">测试套件</a>
</p>

</div>

BytePiece 是一个纯粹的 Byte-based Unigram 分词器：直接以 UTF-8 字节为基本单元，不做空格、标点或换行等人工预切分，通过自下而上的 **Grow-and-Prune** 最小熵算法无监督训练出高压缩率、低交叉熵词表，并原生支持线性复杂度的**完美随机分词（Perfect Sampling）**。

> **v1.0.0 里程碑更新 — 全阶文档级留一法（LOO）训练与固定最小压缩率自动定词表**
> - **1 阶默认模式（零外部依赖）**：引入精确文档级 LOO 闭式（$`\Phi_{\text{LOO}}`$）自动清理单文档过拟合词，在 96 MB / 300 MB / 900 MB 上同时刷新压缩率与 `BPB-1`。
> - **高阶语言模型剪枝（可选 `any-gram>=0.1.3`）**：启用 `order=6` / `'inf'` 在 300 MB / 900 MB 上将混合 $`\text{BPB-}\infty`$ 降低 **5.04% / 5.81%**（900 MB 降至 **`1.6082`**，代码分域降至 **`1.1950`** / **-7.43%**），`order=6` 刷新 900 MB $`\text{BPB-6}`$ 最低纪录（**`1.6423`**）。
> - **固定最小压缩率（`min_compression`）**：全阶统一按留一目标拐点自动确定最优词表大小——900 MB `min_compression=4.0, order='inf'` 自动收敛至 **`35,467` 词**，在 `3.878 B/Tok` 留出压缩率下达 **`1.6257` BPB-$`\infty`$**，以约一半词表在高阶 `BPB` 上领先所有第三方 64k 库与 200k `tiktoken`。同步带来 **4.2×** NumPy 零拷贝解码与 **2.7×** C++ 字符偏移加速（详见[更新日志](https://github.com/bojone/bytepiece/blob/main/docs/CHANGELOG.md)）。

## 核心特性

- **高压缩率、低交叉熵且零人工预切分**：纯 UTF-8 字节流起步，无正则、空白或换行预切分；通过 **Grow-and-Prune** 算法（多轮全局 Viterbi 按合并熵损批量生长，再按删除熵损剪枝），天然无方向偏好、无超参负担，即可同时获得高压缩率与低交叉熵（`BPB`），自然发现跨行结构（如代码缩进 `\n    `）。
- **原生任意阶语言模型剪枝与固定最小压缩率（`order` / `min_compression`）**：全阶（1 阶零依赖、高阶可选 [`any-gram>=0.1.3`](https://github.com/bojone/any-gram)）统一使用文档级留一法剪枝防过拟合，既可限定词表上限（`max_vocab_size`），也可直接指定最小训练压缩率（`min_compression`）自动确定最优词表大小或同时施加双约束；最终产物仍是标准 BytePiece Unigram 词表，推理与采样零额外开销。
- **极速训练与超低内存**：内置 C++17 引擎，采用无状态顺序流式扫描与内存/溢盘自动双轨缓存，运行时仅依赖 `numpy`，训练结果与线程数、存储模式严格无关。
- **整段精确解码与完美采样**：对特殊符号之间的整段文本执行全局最优解码（无窗口截断近似），提供单线程与多线程零拷贝 NumPy 批处理；完美采样严格服从全长玻尔兹曼分布，同种子下跨线程数逐 token 可复现。
- **完备的 LLM 生产管线**：紧凑二进制 `.bpk`（`mmap` 毫秒级加载）与每行一词条的可读 `.json` 词表（均保留原始频数，双向逐位无损互转）、原生 `pickle`、正交 `atomic × special` 特殊符号控制、双句/FIM/Chat 模板（含 `{% generation %}` SFT 回答掩码）、Offset/截断/填充、流式 UTF-8 解码，以及 HuggingFace / Transformers / SentencePiece 导出。

## 算法原理

- **Grow 阶段**：落地[《最小熵原理（二）：“当机立断”之词库构建》](https://kexue.fm/archives/5476)中的局部最小熵合并准则——从 256 个单字节起步，每轮用当前词表对全语料做全局最优 Viterbi 切分，按合并后熵损（天然包含“频次 × 互信息”双重门控）批量并入最优新词，并在 `ensure_unicode=True` 时保证多字节字符合法闭合、不产生跨字符残片。相比经典 BPE 的数万次串行单步合并，本算法仅需十几轮满核只读扫描且不维护倒排位置索引，在无预切分字节流上速度领先约一个数量级、内存仅为十分之一左右。
- **Prune 阶段**：词表越过目标门槛后，按文档级留一法（LOO）删除熵损精准清理过渡碎片与过拟合词，在统一约束 $`|V| \leq K,\; B/\text{tok}(V) \geq C`$ 下求解最优词表——默认 `order=1` 零外部依赖优化 $`\text{BPB-1}`$；指定 `order >= 2` 或 `'inf'` 时经 [`any-gram`](https://github.com/bojone/any-gram) 直接优化高阶条件交叉熵 $`\text{BPB-}n`$ / $`\text{BPB-}\infty`$，最后自动清理不会被切出的死词。
- **分词与随机采样**：确定性分词采用全局最优 Unigram Viterbi 路径；随机分词采用线性复杂度的精确后验完美采样。完整数学推导详见[算法数学原理](https://github.com/bojone/bytepiece/blob/main/docs/algorithm.md)，代码剖析见[代码实现解析](https://github.com/bojone/bytepiece/blob/main/docs/implementation.md)。

**延伸阅读（作者博客）**：
- [《BytePiece：更纯粹、更高压缩率的Tokenizer》](https://kexue.fm/archives/9752)
- [《最小熵原理（二）：“当机立断”之词库构建》](https://kexue.fm/archives/5476)
- [《随机分词浅探：从Viterbi Decoding到Viterbi Sampling》](https://kexue.fm/archives/9768)
- [《随机分词再探：从Viterbi Sampling到完美采样算法》](https://kexue.fm/archives/9811)

## 安装

BytePiece 运行在 Python 3.8+ 上，运行时仅依赖 `numpy`；从源码构建仅需支持 C++17 的编译器（gcc/clang/MSVC）：
```bash
pip install -U bytepiece
pip install .              # 或在源码目录下从源码构建安装
```
可选依赖：高阶训练（`order >= 2` / `'inf'`）需 `any-gram>=0.1.3`；Jinja2 对话模板需 `jinja2`（也可直接传入 Python 函数模板）；导出 HuggingFace 模型需 `tokenizers`；转为 `PreTrainedTokenizerFast` 需 `transformers`；导出 SentencePiece 模型需 `sentencepiece` 与 `protobuf`。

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

请传入 `list` 或可重复迭代的语料类（不支持一次性 Generator；小中语料自动缓存在紧凑内存块中，超大语料自动溢盘顺序流式读取，全程内存可控）：
```python
import json
from bytepiece import Trainer

class corpus:
    def __iter__(self):
        with open('data_sample.json') as f:
            for l in f:
                yield json.loads(l)['text']

tokenizer = Trainer(max_vocab_size=100000).train(corpus(), workers=64)
# 高阶语言模型剪枝（需 `pip install -U "any-gram>=0.1.3"`），直接优化高阶 BPB-n / BPB-inf：
# tokenizer = Trainer(max_vocab_size=100000, order='inf').train(corpus(), workers=64)
# 固定最小压缩率（自动确定最优词表大小，亦可与 max_vocab_size 组合为双约束）：
# tokenizer = Trainer(min_compression=4.0, order='inf').train(corpus(), workers=64)
tokenizer.save('bytepiece.bpk')          # 紧凑二进制（推荐）；用 'bytepiece.json' 则导出可读 JSON 便于查看词表
```

- `max_vocab_size`：目标词表上限 $`K`$（$`|V| \le K`$；传列表如 `[100000, 50000]` 时一次训练返回 `list[Tokenizer]`）；`min_compression`：目标最小训练压缩率 $`C`$（UTF-8 bytes/token，单独传入时自动确定最优词表大小，亦可与 `max_vocab_size` 组合）；`max_piece_length`：单个词片最大字节长度（默认 `36`，传 `None` 或 `math.inf` 不限制）。
- `workers`：C++ 共享内存线程数，训练结果与线程数无关、完全确定。
- 高阶训练：`order=1`（默认，零额外依赖）优化 1 阶 `BPB-1`；安装 `any-gram>=0.1.3` 后可设 `order=6` 或 `'inf'`，直接优化更贴合下游 LLM 的高阶 $`\text{BPB-}n`$ / $`\text{BPB-}\infty`$。
- 可选约束：`isolate_digits=True` 将数字强制切为单字符；`ensure_unicode=True`（默认）保证多字节 token 可独立解码为合法 Unicode。
- 预留控制符：传入 `special_tokens=['<|im_start|>', '<|im_end|>']`，它们会计入 `max_vocab_size` 并固定占用 `3, 4, ...` 连续 ID，返回的分词器已完成注册。
- 外部词频表：`Tokenizer({'你好': 100, '世界': 80}, drop_dead=True)` 可直接将已有词频字典去死词并补齐 256 单字节，无需重新训练。

| 使用场景 | 推荐配置 | 特点 |
| :--- | :--- | :--- |
| 极速训练、最高压缩率、零额外依赖 | `Trainer(max_vocab_size=K)` | 默认 `order=1`，文档级 LOO 清理单文档过拟合词 |
| 面向下游 LLM、追求最低高阶 BPB | `Trainer(max_vocab_size=K, order='inf')` | 自动清除有害粘连词，收敛至 $`\lvert V \rvert \le K`$ 内最优子集 |
| 固定训练压缩率（对齐 token 算力预算） | `Trainer(min_compression=4.0, order='inf')` | 按留一拐点自动定词表，可再加 `max_vocab_size` 施加双约束 |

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

### 1. 同语料横评（96 MB 开源中英代码混合，50k 词表，32 线程）

![BytePiece 1.0.0 训练效率与编码吞吐对比](https://raw.githubusercontent.com/bojone/bytepiece/main/docs/assets/performance_overview.svg)

开源语料同机实测（Xeon 8575C，中文维基 + 英文维基 + GitHub Python 各 32 MB；`BPB` 单位均为 `Bit/B`；运行 `python docs/run_benchmark.py` 一键复现）：

| 库 / 算法 | 训练时间↓ | 峰值内存↓ | 中文 B/Tok↑ | 代码 B/Tok↑ | 混合 B/Tok↑ | 混合 BPB-1↓ | 中文单线程↑ |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **BytePiece `1.0.0`（`order=1`）** | **3.96 秒** | **640 MB** | 4.582 | 5.265 | 4.887 | **2.7197** | **56.2 MB/s** |
| SP-Unigram `0.2.3`（默认配置） | 70.32 秒 | 1,885 MB | 4.184 | 2.357 | 3.269 | 3.0984 | 26.5 MB/s |
| SP-Unigram `0.2.3`（压缩调优） | 91.79 秒 | 2,417 MB | 4.505 | 4.473 | 4.435 | 2.8675 | 26.9 MB/s |
| SP-BPE `0.2.3`（默认配置） | 13.27 秒 | 1,686 MB | 4.266 | 2.473 | 3.431 | 3.1758 | 15.0 MB/s |
| SP-BPE `0.2.3`（压缩调优） | 13.05 秒 | 2,333 MB | **4.639** | 4.507 | 4.507 | 2.9543 | 15.3 MB/s |
| SP-BPE-Raw `0.2.3`（默认配置，关空白切分） | 28.42 秒 | 3,579 MB | 4.187 | 3.786 | 4.167 | 3.0510 | 14.7 MB/s |
| SP-BPE-Raw `0.2.3`（压缩调优，关空白切分） | 27.48 秒 | 4,775 MB | 4.614 | **5.280** | **4.892** | 2.8583 | 15.2 MB/s |
| HF `tokenizers` BPE `0.23.3` | 28.00 秒 | 2,931 MB | 4.025 | 3.614 | 3.893 | 3.0644 | 3.2 MB/s |
| HF `tokenizers` Unigram `0.23.3` | 44.72 秒 | 2,842 MB | 3.986 | 3.031 | 3.319 | 3.2428 | 2.1 MB/s |

> [!TIP]
> **1 阶规模扩展与推理**：扩大至 300 MB（50k）/ 900 MB（100k）时，BytePiece `1.0.0 (order=1)` 仅需 **8.54 / 28.91 秒**、峰值内存 **1.02 / 2.19 GB**，混合压缩率达 **4.932 / 5.561**（均反超调优 `SP-BPE-Raw` 的 `4.904 / 5.544`），混合 `BPB-1` 降至 **2.7049 / 2.5386**；10 GB 一次训练导出 `200k / 150k / 100k / 50k` 四档仅需 **240.5 秒 / 5.25 GB**（每档与单训 100% 逐位一致，200k 达 `6.189 B/Tok`、`2.4264 BPB-1`）。推理 32 线程零拷贝 `encode_batch_flat` 三域达 **606 / 326 / 649 MB/s**；完美采样单线程为 SP `0.2.3` 全路径采样的 **4.6～6.3 倍**，且跨线程数严格可复现。

### 2. 高阶语言模型剪枝（`order=1` vs `order=6` vs `order='inf'`）

传统分词器只优化压缩率或 1 阶 `BPB-1`（假设相邻 token 独立），容易将低频短语过度粘连为长词、割裂下游 LLM 的上下文泛化。为了模拟下游自回归语言模型，我们用分词器切分训练集并在 token 序列上拟合 [`any-gram`](https://github.com/bojone/any-gram) 任意阶统计语言模型，定义留出集每 UTF-8 字节的条件交叉熵为 **$`\text{BPB-}n`$**（$`n = \infty`$ 时为 **$`\text{BPB-}\infty`$**，利用文档内全部前文；详细定义见[算法数学原理](https://github.com/bojone/bytepiece/blob/main/docs/algorithm.md) 3.4 节）。BytePiece 提供 `Trainer(order=n | 'inf')`，复用 1 阶 Grow 阶段并在 Prune 阶段经 `any-gram` 文档级 LOO 删词一阶微扰直接最小化高阶条件交叉熵（留出集全量无抽样实测）：

| 规模（约束，线程） | `order` | 实际词表 | 训练时间↓ | 峰值内存↓ | BPB-6↓ | BPB-$`\infty`$↓ |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| **300 MB**（$`\le 32\text{k}`$，32T） | `1`（默认） | 31,998 | **7.47 秒** | **0.86 GB** | 1.8978 | 1.8882 |
| | `6` | 25,561 | 24.66 秒 | 3.19 GB | 1.8269 | 1.8108 |
| | **`'inf'`** | 20,425 | 24.91 秒 | 3.48 GB | **1.8212** | **1.7930（-5.04%）** |
| **900 MB**（$`\le 64\text{k}`$，32T） | `1`（默认） | 63,999 | **23.04 秒** | **1.96 GB** | 1.7203 | 1.7074 |
| | `6` | 38,776 | 76.39 秒 | 8.52 GB | **1.6423** | 1.6217 |
| | **`'inf'`** | 29,188 | 79.66 秒 | 9.47 GB | 1.6505 | **1.6082（-5.81%）** |
| **900 MB**（`min_compression=4.0`，32T） | **`'inf'`** | 35,467 | 100.77 秒 | 8.40 GB | **1.6472** | **1.6257** |

![压缩率与高阶 BPB-∞ 帕累托前沿（900 MB 跨库对比）](https://raw.githubusercontent.com/bojone/bytepiece/main/docs/assets/pareto_bpb_compression.svg)

> [!TIP]
> 2 轮等分高阶剪枝自动清除所有有害粘连词，在 300 MB / 900 MB 上将混合 $`\text{BPB-}\infty`$ 较 `order=1` 降低 **5.04% / 5.81%**（中、英、代码三域同步显著改善）；配合 `min_compression=4.0` 可自动收敛至 `35.5k` 词，在保持 `3.878 B/Tok` 高压缩率的同时逼近全场最优高阶 BPB。最终产物仍是标准 BytePiece Unigram 词表，推理速度、`.bpk` 格式与完美采样均保持零开销不变。完整全规模数据（含 10 GB、跨库对比、单领域横评、速度归因与历史演进）见 [性能对比与可复现基准](https://github.com/bojone/bytepiece/blob/main/docs/benchmarks.md)。

## 下载

下载开源的 BytePiece 模型请移步到 [models](https://github.com/bojone/bytepiece/tree/main/models)。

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
