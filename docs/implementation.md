[首页](../README.md) · [指南](guide.md) · [原理](algorithm.md) · **实现** · [基准](benchmarks.md) · [模型](../models/README.md) · [日志](CHANGELOG.md) · [测试](../tests/README.md) &nbsp;|&nbsp; [English](implementation_en.md)

# BytePiece 代码实现

假设 `encode('abc')` 可以选 `a + bc`、`ab + c` 或 `a + b + c`。哪条路径得分最高？如果训练词表还包含整个 `abc`，估计删掉它的代价时，就要排除这条整词边，再回答同一个问题。BytePiece 1.0.2 用同一套前缀查找、前向递推和回溯代码处理这两种请求。

[代码结构](#代码结构总览) · [1. 分词引擎](#1-分词引擎) · [2. 训练引擎](#2-训练引擎) · [3. Python 管线](#3-python-管线) · [算法推导](algorithm.md)

## 代码结构总览

| 源码 | 职责 |
| :--- | :--- |
| [`__init__.py`](../bytepiece/__init__.py) | 导出公开类与版本号。 |
| [`tokenizer.py`](../bytepiece/tokenizer.py) | 加载、保存模型，选择单条和批量编码的调用路径。 |
| [`trainer.py`](../bytepiece/trainer.py) | 整理各档训练约束，预留 ID，构造训练结果。 |
| [`pipeline.py`](../bytepiece/pipeline.py) | 分配 ID，处理偏移、模板、截断、填充、输出格式与增量解码。 |
| [`converters.py`](../bytepiece/converters.py) | 导出 SentencePiece、Hugging Face 和 Transformers 模型。 |
| [`_core.cpp`](../bytepiece/_core.cpp) | 在 C++17 中实现分词、采样、解码、模型映射与 Grow-and-Prune 训练。 |

构建入口见 [pyproject.toml](../pyproject.toml) 和 [setup.py](../setup.py)。基础安装需要 Python 3.8 或更高版本和 NumPy。高阶训练另需 `any-gram>=0.2.0`。

### 如何阅读 `_core.cpp`

源码按依赖顺序排列。搜索 `// [章号]` 或 `// [章号.节号]` 可直接跳到相应定义。沿调用顺序阅读时，有两个入口：

- **一次编码**：`[9.4]` 的 `py_encode` 准备输入，`[3.5]` 的 `encode_text` 分出普通文本段。对每段，`[2.3]` 枚举词边，`[2.2]` 决定保留哪个前驱，`[2.4]` 还原词片序列。
- **一次训练**：`[8.4]` 的 `TrainingPlan::train` 调度各轮。`[5.3]` 统计频次，`[5.2]` 提出合并，`[8.3]` 从当前词表导出到期档位。剪枝时，`[7.1]` 和 `[7.2]` 提供一阶和高阶评分所需的数据，`[6.1]` 和 `[6.2]` 选择删除集合。

| 源码章节 | 要回答的问题 | 核心入口 |
| :--- | :--- | :--- |
| `[1]` 基础设施 | 谁持有内存，如何分配工作和随机种子？ | `BigVec`、`PyRef`、`SplitMix64`、`parallel_for` |
| `[2]` 分词 | 如何求最优路径、采样和替代切分？ | `DoubleArrayTrie`、`forward_scores`、`traceback` |
| `[3]` 分词器模型 | 如何存储词片、识别注册符号和保存模型？ | `TokenizerCore`、`BinLayout` |
| `[4]` 语料遍历 | 如何并行计数并保留文档顺序？ | `CorpusReader`、`TokenStream`、`TokenCounts` |
| `[5]` 词表生长 | 哪些相邻词片值得合并？ | `PairRun`、`MergeRanking`、`Growth` |
| `[6]` 约束剪枝 | 如何权衡损失、词表大小与 token 数？ | `DeletionCost`、`PruneTarget`、`solve_prune`、`UnigramPruner` |
| `[7]` 留一评分 | 如何用文档级留一统计估计拆分代价？ | `UnigramLoo`、`SplitBatch`、`Pruner` |
| `[8]` 训练调度 | 何时停止生长，何时导出各档？ | `TrainingTier`、`TrainingPlan` |
| `[9]` CPython 接口 | 如何传递参数、结果和错误？ | `py_encode`、`PyTokenizer_decode`、`py_train` |

## 1. 分词引擎

### 1.1 双数组 Trie

从 `abc` 的第一个字节出发，若 `a` 和 `ab` 都在词表里，扫描到 `a` 时就能报告一次匹配，同时还要继续查找 `ab`。因此，Trie 节点有两个独立的属性：**能否继续走**，以及**能否在这里结束一个词片**。

| 数组 | 读法 |
| :--- | :--- |
| `base[node]` | 与输入字节 `byte` 异或，得到候选子节点 `next = base[node] ^ byte`。 |
| `check[next]` | 仅当值等于 `node` 时，这个槽属于当前父节点。空槽为 `-1`。 |
| `val[node]` | 16 字节的 `TrieVal` 存放 `double score`、`int32_t id`、`uint32_t len`。非终结节点的 `id = -1`。 |

**寻址范围。** 一个字节只能改变低 8 位，所以从同一节点出发的 256 个候选槽都在同一个 256 槽块内。若所有 `base` 非负且 `(max_base | 0xFF) < size`，前向扫描的 `step<false>` 可以省去 `next < size` 检查，仍须核对父节点。自建 Trie 满足这个条件。加载二进制模型时，`build_accelerators()` 扫描普通 Trie 的 `base`，根据结果设置 `xor_padded`。条件不成立时，`unigram_decode` 选择 `Checked=true` 的前向扫描。

**怎样设置 `base`？** `build()` 先按 `(piece, id)` 排序，相同字节串只保留最小 ID，再用显式栈做深度优先遍历。设第一个子节点的字节为 `b`，候选空槽为 `pos`。取 `cand = pos ^ b`，就有 `cand ^ b == pos`。只要 `cand` 非零且其余子节点的槽也全空，就能把 `cand` 写入 `base`。

- 只有一个子节点时，从最早的空槽 `first_free` 开始试，可回填前面留下的空洞。
- 有多个子节点时，从 `max(first_free, multi_free)` 开始试。若找到可用位置前至少失败了 16 次，就把 `multi_free` 推到该位置，减少下一组子节点的重复探查。

最后裁去 `keep = (max_base | 0xFF) + 1` 以后的空槽，保留末尾完整的寻址块。自建数组由 `base_vec`、`check_vec`、`val_vec` 持有。`set_view()` 让同一套查找代码也能读取二进制缓冲区或 `mmap` 中的数组。

**前向扫描读什么？** `init_root()` 建立两张辅助表。`root[256]` 按首字节索引，每项 `RootEntry` 占 32 字节并按 32 字节对齐，缓存 `score`、`node`、`id` 和 `base`。构建或加载时再按多字节词片标记 `has_long`。`fwd_score` 每槽只存一个 8 字节的 `double`，非终结节点为 `NEG_INF`。编码时两表只读，训练剪枝时可单独刷新分数。

> **历史测量。** 紧凑布局在 80k 和 240k 词表上分别减少约 50% 和 37% 的 Trie 槽位，`.bpk` 体积约缩小 30%。另一次 500k 词表的对照中，引入 `multi_free` 后，建树耗时从 48.3 秒降至 0.98 秒（约 49×），`.bpk` 体积增加 0.03%。两组数据分别衡量布局与搜索策略。

### 1.2 Viterbi 分词与完美采样

#### 1.2.1 为什么按起点向前递推？

设一个窗口有 $`n`$ 个字节，允许的最大词片长度为 $`L`$。前向动态规划（DP）利用了词边只向右延伸的性质。`forward_scores` 处理起点 $`s`$ 时，所有到达 $`s`$ 的边都已处理完。现在只需枚举从这里出发的边，终点范围为 $`s\lt e\le s+\min(L,n-s)`$。

1. 从 `root[text[s]]` 读出单字节匹配，尝试更新终点 $`s+1`$。若 `has_long` 为假，或只剩一个字节，就转到下一个起点。
2. 用根表缓存的 `base` 计算第二个字节的槽位。随后沿 `base` 和 `check` 前进，遇到有效的 `fwd_score` 就更新相应终点。失配或达到长度上限时停止。
3. 每条可用词边只访问一次。`Viterbi` 仅在 `path > best` 时更换前驱。对同一终点，较早的起点意味着较长的末词片，因此平局时保留较长的末词片。

扫描直接操作 C++ 数组，时间上界为 $`O(nL)`$。剪枝时，`[2.5]` 的 `alt_viterbi_split` 把长度上限取为 `min(n - 1, trie.max_len)`。对一个 $`n`$ 字节的多字节词片，这恰好排除了整条 $`0\to n`$ 边，其他切分仍可参与比较。

#### 1.2.2 环形分数缓冲与自适应回溯

前向更新只涉及 $`s`$ 至 $`s+L`$ 之间的边界。`Segmentation::prepare` 取严格大于 $`L`$ 的最小二次幂作为环长，令 `mask` 为环长减一。读出 `ring[s & mask]` 后就把该槽重置为 `NEG_INF`。例如 $`L=36`$ 时，环长为 64，共 512 字节。

前驱要保留到回溯结束。程序为 $`n+1`$ 个边界选择以下一种记录方式：

| 条件 | 每个终点记录 | 回溯时如何取得 ID |
| :--- | :--- | :--- |
| $`n\le 65536`$ 或 $`L\gt 255`$ | 4 字节 `best_node[e]` | 直接从 `trie.val[node]` 读出 ID 和长度。 |
| $`n\gt 65536`$ 且 $`L\le 255`$ | 1 字节 `best_len[e]` | 从 `s = e - best_len[e]` 沿已匹配的原文字节重走 Trie。 |

对 64 MiB 的窗口，第二种表示把回溯表从约 256 MiB 减到约 64 MiB。下面是记录节点、正序输出时的回溯主干。先逆序追加 ID，再只翻转本次新增的区间：

```cpp
size_t old_size = out.size();
for (int32_t e = end_pos; e > 0;) {
    int32_t node = best_node[e];
    int32_t s = e - trie.val[node].len;
    out.push_back(trie.val[node].id);
    if constexpr (WithOffsets) offsets->emplace_back(base + s, base + e);
    e = s;
}
std::reverse(out.begin() + old_size, out.end());
```

若请求偏移，`traceback` 还会翻转对应的偏移区间。这样，前面各段的输出保持原序，每个 ID 都与自己的半开区间 `[base + s, base + e)` 对齐。

#### 1.2.3 完美采样与随机数

`alpha < 0` 选择 `Viterbi`，`alpha >= 0` 选择 `SamplePath`。二者共用扫描与回溯，只替换终点更新规则。采样时，一条新边代表**所有到达其起点的路径**再接上这条边。

设已有各组的对数总权重为 $`a`$，新组为 $`x`$。首组直接入选；以后用加权水塘采样更新前驱。令 $`r=\exp(\min(a,x)-\max(a,x))`$，新总量的对数为 $`z=\max(a,x)+\ln(1+r)`$。代码用 `log1p(r)` 累加，以 $`\exp(x-z)`$ 的概率换成新前驱。只须保存一个前驱，后续递推仍使用全部路径的总权重。

![abc 的三条切分路径：Viterbi 选择 a + bc，逆温度为 1 时采到它的概率是 5/7](assets/viterbi_sampling.svg)

[算法原理 §4](algorithm.md#4-完美采样) 的例子中，`a + bc` 的权重为 0.030，另两条合计 0.012。`alpha=1` 时，抽到它的概率是 $`0.030/0.042=5/7`$；`alpha=0` 时三条路径等概率。

`SplitMix64` 提供随机数。默认用高精度时钟初始化；`set_seed(k)` 可复现相同调用序列。批量编码用 `derive_seed` 从批次种子和行下标派生各行的种子，线程调度顺序不影响抽样结果。

#### 1.2.4 分窗时在哪里接续？

| 场景 | 入口 | 单窗上限 | 递推 |
| :--- | :--- | ---: | :--- |
| 编码普通文本段 | `TokenizerCore::segment_range` | 1 GiB（`kMaxSegmentBytes`） | Viterbi 或采样 |
| 训练时切分语料 | `TrainingDecoder::decode` | 16 MiB（`kWin`） | Viterbi |

段长不超过上限时，整段只做一次前向递推。更长的段从左向右分窗，以限制 `int32_t` 索引范围和回溯表大小。对非末窗，`traceback` 从窗尾沿本窗选出的路径回溯，目标是退到 `max(1, n - trie.max_len)` 或更早的词片边界。若下一步会退到 0，就停在当前边界，确保向前推进。

程序提交到这个边界为止的前缀，下一窗从该边界重新计算。已提交的词界随之固定。因此，整段最优性和完美采样的分布结论适用于能放入单窗的段；跨窗时，后文只能影响尚未提交的部分。

### 1.3 文本预处理与原子符号

**谁持有输入？** `Utf8Text` 直接读取 `bytes`，ASCII 字符串跳过 NFC。其他字符串调用缓存的 `unicodedata.normalize`，再取 CPython 的 UTF-8 表示。Python 3.9 起使用 `PyObject_Vectorcall`。`PyRef` 对缓冲区所属对象持有强引用，即使输入来自生成器，工作线程也能读到有效的字节。

**在哪里切段？** 两个匹配到的原子符号之间是一段普通文本，换行也按普通字节处理。注册符号的 `atomic` 控制编码时是否匹配，`special` 控制 `skip_special_tokens=True` 时是否跳过。常用组合如下：

| `atomic` | `special` | 编码 | 默认解码 | 用途 |
| :--- | :--- | :--- | :--- | :--- |
| `True` | `True` | 整体匹配 | 跳过 | 对话或 FIM 控制符 |
| `True` | `False` | 整体匹配 | 保留 | 领域词 |
| `False` | `True` | 按 ID 插入 | 跳过 | 由程序或模板插入的结构符号 |

`set_added_tokens` 先检查全部 ID，再替换注册表。普通词片占用的 ID 受保护，内置 `0/1/2` 只允许同名符号，不同符号不能共用 ID。只有原子符号进入 `special_trie`，并在 `special_first_byte[256]` 中标记首字节。树为空时直接处理普通文本。若所有首字节相同（`special_first_count == 1`），如 `<s>` 与 `<|im_start|>`，则用 `memchr` 跳到候选位置。

`added_str2idx` 将 `allowed_special` 和 `disallowed_special` 中的名字映射到掩码下标。`find_special` 在当前位置保留最长的允许匹配；一旦遇到禁止匹配，立即通过 `EncodeError` 记录符号 ID 和字节偏移。`lstrip` 和 `rstrip` 可移除匹配两侧的 ASCII 空白，符号偏移只覆盖它自身。

**怎样返回结果？** 单条编码用 `thread_local` 复用 `EncodedText` 中的 `Ids`、`Offsets` 和分段使用的 `Segmentation`。`get_py_id` 按 ID 惰性缓存 `PyLong`；`tokenize()` 经 `get_py_piece` 复用普通词片的 `bytes` 和注册符号的 `str`。

- **批量编码**：`encode_rows` 并行填写各行的 `EncodedText`。若第 128 行先失败，仍会检查前面的行。最终报告失败行中最小的下标。
- **扁平输出**：`pack_flat` 对各行长度做前缀和，再把 ID 复制到互不重叠的区间。`encode_batch_flat` 用 `np.frombuffer` 返回 `int32` ID 和 `int64` 行偏移。线程上限从 1 起，编码每 16 KiB 输入增加 1，拼接每 1 MiB 输出增加 1。拼接线程数最多与编码相同。
- **解码**：`decode` 和 `decode_batch` 对 NumPy、`array.array`、`memoryview` 等尝试用 `PyObject_GetBuffer` 取连续视图。`native_id_buffer` 接受一维、原生字节序的 32 或 64 位整数。其他可迭代输入走 `PySequence_Fast`。两条路径都先校验 ID、过滤符号、拼接字节，最后统一解码 UTF-8。批量解码在一次调用内复用字节缓冲区，每行返回独立的字符串。

### 1.4 二进制格式、按需构建与内存映射

`.bpk` 文件以 64 字节的 `BinHeader` 开头，前 8 字节为魔数 `BPC20002`。`BinLayout::init` 根据头部计算各段的起点，按 8 字节对齐。`serialize` 据此分配并写入版本 3 的模型，`load_binary` 用同一布局核对文件长度。

| 存储顺序 | 内容 | 加载后的归属 |
| :--- | :--- | :--- |
| `lengths`、`is_str` | 每个 ID 的字节数和类型 | 组装为 `PieceSlot` |
| `scores`、`counts` | `float64` 对数得分和 `uint64_t` 原始频次 | 复制到模型数组；版本 2 省略频次段，加载时补零 |
| `blob`、`added` | 词片字节与注册符号属性 | `PieceSlot` 引用原始字节，`register_added` 恢复注册表 |
| 普通 Trie 与原子符号 Trie | 两组 `base`、`check`、`val` | `BinTrie::map` 直接引用缓冲区 |

从文件加载时默认使用只读 `mmap`。`TokenizerCore` 在存活期间持有 `model_buffer`，使词片和 Trie 的视图有效。根表与前向分数表在加载时建立，反向查找表由 `ensure_piece2id` 在首次按字节串查 ID 时建立。为兼容旧模型，`BinSpecMeta::flags` 为零时按 `atomic` 和 `special` 同时开启解释。

跨进程传递时，`tokenizer.py` 的 `__reduce__` 把 `to_bytes()` 的结果作为构造参数，`__setstate__` 恢复 Python 配置。接收方直接使用模型中保存的两棵 Trie。

## 2. 训练引擎

`Trainer.train()` 把词表上限和压缩率下限整理成一组训练档位，检查语料能否重复迭代，再调用 `_core.train`。各档沿同一条路径生长，到期后各自剪枝。C++ 按请求顺序返回词片与频次。Python 用 `_number_pieces` 跳过预留 ID，构造一个或多个 `Tokenizer`。`verbose=True` 时，`Progress` 将各阶段耗时写入 `stderr`。

![从 256 个单字节出发，按一阶合并收益生长，按文档级留一代价与整组预算剪枝](assets/architecture.svg)

### 2.1 Grow：读取语料与统计字节对

**文档边界。** `feed_texts_pipeline` 的主线程逐项读取 Python 输入，`str` 先做 NFC 规范化，`bytes` 直接使用原始字节。`split_training_chunks` 默认保留每篇非空文档。`isolate_digits=1` 时每个 ASCII 数字单独成段；更大的整数或 `'inf'` 保留整个连续数字段，生长时按 `min(max_piece_length, isolate_digits)` 限制数字词片的长度。分段后，每个数字段和非数字段各算一篇文档。词对不跨篇，文档级留一（LOO）也按这个边界扣除计数。

**第 0 轮。** 初始词表只有 256 个单字节，切分唯一。每读完一条输入，若已有至少 1,000 段或 4 MiB 数据，就把这一批交给有界队列 `BatchQueue`。每个工作线程用 `ByteCounts` 同时统计字节频次和 $`256\times256`$ 的稠密字节对矩阵（512 KiB）。汇总后，`MergeRanking::seed` 按合并收益至多加入 256 个新词片。

**后续各轮从哪里读取？** 第 0 轮计数时，`CorpusCache::append_batch` 同时保存处理后的字节。原生入口 `_core.train` 默认取 `cache_mb=4096`，即 4,096 MiB（4 GiB）。这个阈值按累计语料字节计算；索引、空余容量和训练工作区另计。公开的 `Trainer.cache` 控制高阶评分的文档前缀缓存。

| 路径 | 适用条件 | 存储与重读方式 |
| :--- | :--- | :--- |
| 内存 | 启用缓存且累计字节数未超过阈值 | 按 16 MiB 分块，`SlabChunk` 记录块号、偏移和长度。单段超过 16 MiB 就为它单独预留足够空间。 |
| 临时文件 | 加入下一批将超过阈值，且 POSIX 临时文件可用 | `SpillFile` 用 `mkstemp` 创建文件并立即 `unlink`。已有内存块逐块写出并释放，后续批次顺序追加。 |
| 流式重读 | `cache_mb=0`，或超过阈值后无法创建或写入临时文件（含 Windows 上的转存限制） | 后续扫描重新调用 `feed_texts_pipeline`，从头迭代并处理输入。 |

内存分块允许追加新块时保留已有块。`BigAlloc` 对至少 256 KiB 的分配使用 `mmap` 或 `VirtualAlloc`，释放时直接归还操作系统。在支持 `MADV_HUGEPAGE` 的系统上，至少 1 MiB 的映射还会请求透明大页。

以 10～30 GB 的语料为例，默认阈值下若转存成功，整份语料都在临时文件里。`spill_offs` 记录段界。`prepare` 把连续的完整段合成至多 1 MiB 的读取批次，超长段自成一批。工作线程用 `pread` 按偏移读入各自的缓冲区，无需映射整份文件。

两种缓存路径都能在释放 Python 全局解释器锁（GIL）后重读语料，省去重复解析输入和 NFC 规范化。读取已建好的临时文件失败时，程序向 Python 抛出 `OSError`。

### 2.2 Grow：分词与 UTF-8 检查

**一次扫描，两种顺序。** `CorpusReader::scan` 把三种输入路径都表示成一批批 `ByteSpan`。只统计频次时，内存路径按段长降序调度。高阶评分还需要原始篇序，工作线程按批号提交结果。`TokenStream::join` 用前缀和为各批分配写入区间，生成正序的 `tokens` 和每篇的 token 数 `lens`。

**窗内逆序，窗间正序。** `TrainingDecoder::decode` 按 16 MiB 上限从左向右分窗。每窗回溯得到的 `ids` 从右向左排列，`Growth::count_pairs` 从数组末尾读起，按 `(ids[j], ids[j - 1])` 统计相邻对。它还把上一窗的末词片和 `PairRun` 的配对状态带到下一窗，直到换篇才重置。

第 0 轮与后续各轮共用 `PairRun`。连续 $`r`$ 个相同词片贡献 $`\lfloor r/2\rfloor`$ 个互不重叠的相同词对。例如 `aaaab` 中 `aa` 计两次，`ab` 计一次。两种合并分别估计收益，即使它们可能争用同一个 `a`。

**先检查两端，再给新串分类。** `build_vocab_trie` 将字节长度和 UTF-8 状态打包为 `pmeta[id] = (plen << 3) | ukind`。启用 `ensure_unicode=True` 时，`utf8_piece_kind` 区分六种状态：`0` 为完整串，`1` 为单个续字节，`2..4` 为尚缺 1～3 个续字节的单字符前缀，`5` 为其他情况。

长度合格后，`utf8_merge_ok` 只允许 `(ku == 0 && kv == 0) || (ku >= 2 && ku <= 4 && kv == 1)`。例如 `中` 的 `E4 B8` 可再接 `AD`。两端通过检查只说明可以提出合并；拼接结果还要重新分类，因为某些首字节对第二个字节的范围有额外限制。

### 2.3 Grow：分片计数与多档导出

#### 2.3.1 怎样从词对计数得到新词片？

`Growth::scan` 在一次分词中收集词片频次和词对频次。`TokenCounts::reduce` 按词片 ID 汇总线程局部数组。词对的可能组合更多，后续各轮只为实际遇到的合格词对建表。

- **槽位**：`PackedPairMap` 用一个 `uint64_t` 存一项。高 40 位是两个 20 位 ID 组成的键 `(u << 20) | v`，低 24 位存计数。达到 `0xFFFFFF` 时，该值用作标记，完整计数转存 `overflow`。主表每槽占 8 字节，常规双 `uint64_t` 布局每槽占 16 字节。
- **归约**：每个线程跨轮复用 `Growth::Worker::pairs`，共 `1 << 18` 槽（2 MiB）。每 128 次合格写入及段尾检查容量，接近阈值时按键的哈希值分发到 256 个全局分片。每个分片单独加锁。局部表和分片结构均按 64 字节对齐。扫描结束时再汇总剩余项。

**收益的符号。** `MergeRanking::score` 在稠密表和分片表上都计算合并前减合并后的代价（nat）。按[算法原理 §3.1](algorithm.md#31-grow合并收益)，令 $`\phi(x)=x\ln x`$，$`\phi(0)=0`$。`decrease(x, f)` 对应 $`A(x,f)=\phi(x)-\phi(x-f)`$。合并 $`f`$ 次的收益为

$$
G(u,v)=A(T,f)+\phi(f)-\begin{cases}
A(C_u,f)+A(C_v,f), & u\ne v, \\
A(C_u,2f), & u=v.
\end{cases}
$$

合并一次 `uu` 消耗两个 `u`，所以只减一次 $`A(C_u,2f)`$。这里的 $`C_u,C_v,T`$ 是工作计数及总数，未出现的单字节也有保底计数 1。程序要求配对次数至少为 2 且收益为正。计算压缩率时则用实际字节数和实际 token 数。

**先排词对，再按字节串去重。** 设本轮开始时有 $`M`$ 个普通词片，保留全部单字节和实际出现的多字节词片后剩 $`M_{\mathrm{live}}`$ 个。第 0 轮之后，`kGrowth = 1.5`，新增名额 `need` 为 $`\min(\lfloor 1.5M\rfloor,2^{20}-1)-M_{\mathrm{live}}`$。

1. 按收益降序、配对次数降序排列，平局时依次按左、右词片的字节字典序升序排列。`select` 每个分片至多保留前 `max(3 * need + 512, 4096)` 对，评分后释放分片。全局前 $`k`$ 对一定在各分片前 $`k`$ 对的并集中。
2. `append` 先排合并后候选表的前 `max(3 * need, need + 512)` 对。按名次拼接，跳过 `Growth::tried` 中已有的串。`a + bc` 和 `ab + c` 只能产生一个 `abc`。名额未满时，再排序并检查保留表的尾部。
3. 词对键引用本轮的 ID，因此最后一次查表后才能移除零频多字节词片。它们的字节串仍在 `tried` 中，后续轮次会跳过它们。

#### 2.3.2 哪一轮的词表属于哪一档？

`TrainingPlan::train` 每轮依次**统计、探测、导出、追加**。本轮频次属于刚切分过的词表。`take_due` 用本轮开始时的 $`M`$ 判断是否到期，`export_from` 从本轮存活词片取快照。还有档位等待时，才把新候选追加到生长主线。

从 `max_vocab_size` 扣除三个内置符号和训练时预留的条目，得到普通词片预算 $`K`$，至少保留 256 项。$`K=256`$ 时可直接取第 0 轮的字节表。更大的预算使用门槛 $`\lceil 1.5K\rceil`$，同时给出 `min_compression` 时也用这个门槛。训练入口要求门槛不超过 $`2^{20}-1`$。

例如请求 `[803, 259, 403, 403]`，只保留三个内置符号。第二档直接返回字节表。若候选充足，后两档在 $`M`$ 首次达到或超过 600 时分别剪枝，第一档等到 1,200。`TrainingTier::index` 使结果按请求位置写回，重复的档位也各占一个位置。

**只设压缩率下限时。** 若本轮还有候选，且压缩率 $`B/T`$ 达到某档的下限（B/Tok），`TrainingPlan::probe` 就在快照上测量留一损失。`TrainingTier::observe` 与该档上一次测量比较。首次严格上升时，停止探测，将门槛定为 $`\min(\lceil 1.5^2 M\rceil,2^{20}-1)`$。按满额生长估算，这给后续增长留出约两轮空间。

**最后一次统计。** 若本轮开始时已达到所有待导出档位的门槛，`Final Sync` 只统计词频。若正常生长时已无候选可加入，所有剩余档位直接使用本轮快照。最后一次导出前释放 `Growth` 工作区，保留语料供剪枝使用。

#### 2.3.3 哪些扫描可以共用？

`ensure_unicode=True` 时，探针和导出都先在快照上调用 `strip_incomplete_utf8`。它把非完整的多字节词片按各字节的重数退回频次。生长词表的前 256 项按字节值排列，可以直接按下标累加。主线仍保留过渡前缀，下一轮可以把它们补全。

| 操作 | 需要的统计 | 共享范围 |
| :--- | :--- | :--- |
| `Growth::step` | 当前切分的词频，继续生长时还需词对频次 | 所有待导出档位共用一次生长扫描。 |
| `TrainingPlan::probe` | 一阶用完整留一损失；高阶用指定阶数的基座留一总代价 | 同一轮满足探测条件的档位共用一次额外测量，各自保存上次损失。 |
| 一阶 `export_from` | `unigram_loo` 重新分词，同时计算词频和留一分子项 | 同一快照的各档共用一次统计，各自剪枝。 |
| 高阶 `export_from` | `encode_stream` 生成有序 token 流和词频 | 各档逐轮重新分词。高阶探针只需流，最后刷新只需词频。 |

### 2.4 Prune：评估代价与选择删除集合

#### 2.4.1 一种删除记录，两种评分方法

两个评分器都按当前词片 ID 写入 `DeletionCost`。`loss` 是拆分后减拆分前的代价，负值有利于删除。`extra_tokens` 是单独执行这一条规则时增加的 token 数。单字节的 `loss` 保持正无穷。

| 入口 | 对一条拆分规则计算什么？ | 单位 |
| :--- | :--- | :--- |
| `unigram_prune` | 按汇总计数计算增量，有篇内统计时加上被删词片的留一修正 | nat |
| `anygram_prune` | 用 any-gram 的基座或带文档前缀缓存的模型评估改写对语料的影响 | bit |

两条路径都用一阶 Viterbi 求替代切分。以 `aba → a + b + a` 为例：若 `aba` 出现 4 次，`a` 增加 8 次，`b` 增加 4 次，全语料多出 8 个 token。`[6.4]` 的 `UnigramLoss::evaluate` 按首次出现顺序合并重复子词的重数，再计算对数项。由于对数是非线性的，给 `a` 加 8 次的代价不能拆成从同一初值出发的两次独立增量。

#### 2.4.2 一阶：从文档直方图到单个词片的修正

对快照词表 $`V`$，`unigram_loo` 合并每篇文档的所有窗口，按 ID 排序后统计总频次 $`C_w`$ 和直方图 $`H(w,c)`$。后者表示词片 $`w`$ 恰好出现 $`c`$ 次的文档数。例如在两篇文档中分别出现 2 次和 3 次，扣除其中一篇后，可用的次数分别为 3 和 2。

取 $`\varepsilon=10^{-4}`$。`UnigramLoo::finish` 按文内频次合并[算法原理 §3.3](algorithm.md#33-一阶-prune从计数增量到留一修正) 中的分子项：

$$
\Phi(w)=\sum_{c\ge 1} H(w,c)\thinspace c\ln(C_w-c+\varepsilon).
$$

`record` 对 $`c=1`$ 直接累加 `singles`。当 $`2\le c\lt 2^{20}`$ 时，将词片 ID 和次数打包，按 ID 的低 8 位分片，让同一词片的结果只由一个分片写入。更大的次数单独存放。对 $`c\ge 2`$，`q1e6` 先把每篇的贡献舍入到百万分之一 nat，再做整数归约。

- **生长探针**需要完整的留一损失。`UnigramLoo::loss` 合并篇长直方图，按篇长 $`T_d`$ 升序累加分母项，得到 $`\sum_d T_d\ln(T-T_d+\varepsilon |V|)-\sum_w\Phi(w)`$。固定求和顺序可避免线程调度影响浮点结果。
- **一阶剪枝**在快照上为每个候选计算一次 $`\delta\Phi(w)=\min(0,\Phi(w)-\phi(C_w))`$。设当前轮次的源词片频次为 $`f`$，`evaluate` 把这项冻结的修正加到 $`f\ln f`$ 上。修正量非正，可降低集中在一篇文档中的词片的删除代价。子词和总长度仍按当前汇总计数计算，因此评分是完整留一损失增量的近似。

#### 2.4.3 一阶：删除、回流与 Trie 复用

`UnigramPruner` 构造时补齐单字节。`prepare` 保留全部单字节，过滤过长或频次不足 2 的多字节词片，再清理死词。`[6.8]` 的 `prune_to` 逐轮调用 `refine`，每轮以 $`\max(K,\lfloor |V|/2\rfloor)`$ 为临时词表上限，使用全部剩余 token 预算。达到上限后，带留一修正的路径还可做至多两轮清理，继续删除预计有利的词片。

一批词片同时消失时，给它们计价时用过的子词可能也被删掉。`[6.5]` 至 `[6.7]` 因此按以下顺序更新：

1. **压缩并重编号。** `compact` 同步移动词片、频次和冻结的修正量。一个 `UnigramPruner` 只在首次 `reindex` 时建 Trie。此后词表只缩小，可保留 `base/check`，停用旧终结节点，重建存活 ID 到节点的 `id_node` 映射，更新 `max_len` 和根表。旧分支仍能经过，但停用的节点不再报告匹配。
2. **回流被删词片的频次。** `redistribute` 用存活词表重新切分每个被删词片，按子词重数分配原频次。`refresh_scores` 用 $`O(|V|)`$ 时间更新 `fwd_score` 和根表分数。
3. **清理死词。** `drop_dead` 用当前分数切分每个存活词片自身，按原频次加权重计，再移除零频项。若词表缩小，就重编号并重复。整词与拆分平局时，Viterbi 保留整词。这个循环处理的是词片字节串，外部词界固定。

只有外部词频时，`Tokenizer(pieces, drop_dead=True)` 调用 `prune_counts` 的清理路径。若向原生接口指定多个大小，它沿同一条缩小路径依次取出各档。此时没有篇内统计，评分采用极大似然，`select_exact` 按未舍入的代价选足名额，平局时优先保留高频、较长、字节序较小的词片。

#### 2.4.4 高阶：从替代切分到 C 回调

`order` 取大于 1 的整数或 `'inf'` 时，[`Trainer._build_anygram_config`](../bytepiece/trainer.py) 要求 `any-gram>=0.2.0` 并查找两个原生回调。导入失败抛出 `ImportError`；缺少版本号、版本过低或缺少任一回调符号时抛出 `RuntimeError`。传给 C++ 的配置为 `(probe, splits, order, cache)`，无穷阶记作 `0`。

**探针与剪枝。** 两个回调各自拟合当前词流，按篇留一，返回时释放模型。`Pruner::probe` 用 `ag_bp_probe_v1`（7 个参数）测量指定阶数的基座总比特数。`Pruner::anygram_prune` 通过 `ag_bp_splits_v1`（12 个参数）评分。`Trainer.cache` 决定第 7 个参数：`1` 启用文档前缀缓存（默认），`0` 只用基座。留一时全局计数扣除当前篇，缓存仍可使用该篇已读前缀，先预测、后更新，换篇时清空。

**每轮怎样传递数据？** 高阶评分至多两轮。

1. `encode_stream` 用当前词表重新切分训练语料，同时统计词频。`apply_counts` 为单字节保留至少一次计数。`refresh_scores` 在本轮 Trie 上刷新一阶分数。
2. `SplitBatch` 并行计算有出现记录的多字节词片的替代切分，再按 ID 打包。候选 `i` 的源 ID 为 `words[i]`，子词为 `pieces[offsets[i]:offsets[i+1]]`。同一批的每条规则都从相同的原始 token 流出发。
3. `AnyGramConfig::deletions` 将回调写出的 `delta[i]` 直接用作 `w = words[i]` 的 `loss`，复用本轮 `encode_stream` 统计的 `counts[w]`。拆成 $`k`$ 段时，`extra_tokens = (k - 1) * counts[w]`。
4. 零频多字节词片先抵扣删除名额。`solve_prune` 选出其余待删词片。若末轮有删除，再扫一次语料刷新词频。最后移除未用词片，并用不带留一修正的 `unigram_prune` 清理低频项和死词。

两个回调成功时返回空指针，失败时返回线程局部错误串。BytePiece 在同一线程恢复 GIL 后抛出 `RuntimeError`，保留 `growth` 或 `pruning` 阶段名和原始错误信息。探针总分为负或评分非有限时也会中止训练并报告阶段。语料读取异常原样传回。

**怎样解读正负号？** `delta[i]` 与 Python 的 `delta_bits()` 同号，表示拆分后减拆分前的比特数。例如，预计节省 3 bit 时，`loss` 为 −3。

**近似在哪里？** `ag_bp_splits_v1` 使用 `exact=False`，从二阶到无穷阶都沿用本轮模型的门控。无论是否开启缓存，符合条件的多条拆分规则都可共享原语料扫描，快速估计各自的代价增量。快速路径局部重算替换块和受影响的后续位置，估计窗口外的影响。其他文档的改写也可能改变当前篇使用的全局计数。

**怎样复核有限阶估计？** 未走快速路径或需要复核的有限阶规则按原门控完整重计。也可以在同一模型上保持阶数和缓存设置，每次只向 any-gram 的 `delta_bits()` 传入一条有效规则。此时 `exact=False` 给出固定门控下的精确增量，可能与批量估计不同。`exact=True` 还会重新校准门控。详见[算法原理 §3.4](algorithm.md#34-高阶-prune上下文中的拆分代价) 和 [any-gram 的替换微扰](https://github.com/bojone/any-gram/blob/main/docs/perturbation.md)。

#### 2.4.5 两条路径怎样检查整组预算？

`PruneTarget` 记录普通词片上限 $`K`$ 和训练集 token 上限 $`B/C`$，其中 $`B`$ 是处理后的语料字节数，$`C`$ 是目标压缩率下限（B/Tok）。省略的约束视为无上限。设[算法原理 §3.5](algorithm.md#35-词表上限与压缩率下限) 中的删除名额为 $`D`$，剩余预算为 $`B_{\mathrm{tok}}`$。若还剩 $`m`$ 轮，`share` 为本轮分配 $`\lceil D/m\rceil`$ 个名额和 $`B_{\mathrm{tok}}/m`$ 的预算。

一阶剪枝按词频之和计数。设快照中有 $`b`$ 个单字节没有单独出现，补足每个词频至 1 后，总数变为 $`T_0+b`$。这些单字节始终保留，因此对有限预算也加上 $`b`$，剩余额度仍为 $`B/C-T_0`$。高阶剪枝直接使用本轮分词得到的 token 数。两条路径在 $`C=1`$ 时都跳过剪枝的压缩约束；只设压缩率时，Grow 仍按目标触发留一探测。

例如高阶剪枝还剩两轮，至少要删 5 个词片，允许增加 9 个 token。首轮至少删 3 个，预算为 4.5 个 token；下一轮按实际词表和新切分重算。一阶缩表时按临时上限取 $`m=1`$，达标后的清理轮只分配剩余 token 预算。

- **定价**：`PruneRanking::select` 按 `loss + price * extra_tokens` 排序。`q1e6` 把代价量化到百万分之一。先选负代价项，数量不足时按代价从小到大补足。平局时先删较短的词片，再按字节串升序决胜。
- **检查**：`eval_nested_inc` 同时把选中词片的 `fwd_score` 置为 `NEG_INF`，分别切分它们的字节串，再恢复原分数。若 `abc` 原可拆成 `ab + c`，同时删除 `ab` 且没有 `bc` 时，就要按 `a + b + c` 计算新增 token 数。
- **搜索**：`solve_prune` 从零价格开始。预算有限且整组超支时，先检查只按新增 token 数补足名额的集合。需要继续搜索时，倍增价格寻找上界，再二分 16 次，保留实际检查过的集合。两项约束冲突时优先满足词表上限。

整组检查只重算 token 增量，损失仍按单条规则相加。检查时固定每个被删词片原来的出现次数和外部词界。重新切分整篇文档时，外部词界也可能移动。最终 B/Tok 要用导出的词表重新编码训练集测量；比较留出集 BPB 时还需固定评测模型、阶数和缓存设置。

## 3. Python 管线

[`tokenizer.py`](../bytepiece/tokenizer.py) 第 5 节的 `encode` 和 `encode_batch` 在默认选项且没有后处理器时直接调用 C++。句对、模板、截断和结构化输出交给 [`pipeline.py`](../bytepiece/pipeline.py) 第 5 节的 `_Pipeline`。每个请求只解析一次参数，单句、句对和批量共用 `_row`。

### 3.1 从一条输入到批量输出

1. **分配长度。** `_Options.pop_from` 提取 Python 选项，其余参数传给原生接口。右截断且无需溢出窗口时，`native_limit` 为首尾符号和模板预留位置。C++ 先完成分词，再限制返回的正文长度。
2. **对齐一行。** `_Encoded.from_native` 组装 ID、类型和偏移。`_row` 应用 `TemplateProcessor` 或直接拼接句对。`truncate` 对三个字段同步切片。左右截断的溢出窗口方向相反，步长都是 `max_length - stride`。
3. **对齐多行。** `single` 可直接输出一行。`batch` 先处理完各行，再按填充策略确定批宽。`pad_and_mask` 同时生成填充与注意力掩码，`_pack` 把所需字段组织成列表、元组、字典或张量。

例如，给默认字节词表配上模板 `<bos> $A <eos>`，将 `['a', 'abc']` 右填充到批内最长长度。第一行得到 `<bos> a <eos> <pad> <pad>`，注意力掩码为 `[1, 1, 1, 0, 0]`。模板符号与填充的偏移都是 `(0, 0)`，但模板符号参与注意力。因此，掩码依据填充前的行长生成。

### 3.2 按问题查找实现

下表的节号对应各 Python 文件中的 `# [节号]` 标记。

| 问题 | 源码入口 | 实现要点 |
| :--- | :--- | :--- |
| 词片 ID 怎样确定？ | `pipeline.py` §1、`trainer.py` §4 | `_assign_ids` 注册符号，`_number_pieces` 按字节长度和字典序排列普通词片。两者用 `_available_ids` 跳过已占用的位置。 |
| 偏移怎样对齐原文？ | `pipeline.py` §3 | 只请求字符偏移且 NFC 返回原对象时，C++ 直接换算字符位置。若 NFC 改写了文本，`_align_nfc_chars` 按出现次序匹配两侧的 NFD 分量，合并来源重叠或逆序的区间，将位置对齐回原串。`bytes` 保留字节坐标。 |
| 哪些 token 属于助手回答？ | `pipeline.py` §6 | 按需加载 Jinja2，最多缓存 32 个编译模板。`_render_chat` 记录非空 `{% generation %}` 块的字符区间，`_assistant_mask` 以原文字符为坐标标记与之相交的 token。 |
| 如何处理尚未收齐的字符？ | `pipeline.py` §7 | `IncrementalDecoder` 用 `utf8_valid_prefix_len` 找到可以输出的前缀，保留尾部字节等待下一个 token。 |
| 怎样导出到其他格式？ | `converters.py` §1–4 | 各导出器按 ID 顺序遍历词表。SentencePiece 使用字节回退，Hugging Face 使用 GPT-2 字节映射和关闭正则切分的 `ByteLevel`。 |
