[首页](../README.md) · [指南](guide.md) · [原理](algorithm.md) · **实现** · [基准](benchmarks.md) · [模型](../models/README.md) · [日志](CHANGELOG.md) · [测试](../tests/README.md) &nbsp;|&nbsp; [English](implementation_en.md)

# BytePiece 代码实现解析

想追踪一次 `encode()` 调用，从[分词引擎](#一分词引擎)开始；想了解词表如何生成，直接看[训练引擎](#二训练引擎)。公式与证明见[算法原理](algorithm.md)。

## 代码结构总览

| 源码 | 职责 |
| :--- | :--- |
| [`__init__.py`](../bytepiece/__init__.py) | 导出公开类和函数。 |
| [`trainer.py`](../bytepiece/trainer.py) | 校验训练约束、分配预留 ID 并返回分词器。 |
| [`tokenizer.py`](../bytepiece/tokenizer.py) | 处理编码、解码、批处理、偏移映射和模型文件。 |
| [`pipeline.py`](../bytepiece/pipeline.py) | 定义注册符号、序列模板、FIM 与增量解码器。 |
| [`converters.py`](../bytepiece/converters.py) | 导出 Hugging Face 和 SentencePiece 模型。 |
| [`_core.cpp`](../bytepiece/_core.cpp) | 实现双数组 Trie、Viterbi、采样和 Grow-and-Prune。 |

构建配置见 [pyproject.toml](../pyproject.toml) 和 [setup.py](../setup.py)。C++17 扩展承担计算密集的工作，Python 层只依赖 NumPy。

### 如何阅读 `_core.cpp`

源码按依赖顺序编排。搜索 `// [章号]` 或 `// [章号.节号]` 即可跳转。想先看算法全貌，可以从这两条路线进入：

- **一次分词**：从 `[3.5]` 的 `encode_text` 出发，看普通文本如何在 `[2.3]` 展开词边。`[2.2]` 的两种递推决定保留哪个前驱，`[2.4]` 把前驱还原成词片序列。
- **一次训练**：先读 `[8.4]` 的 `TrainingPlan::train`。每轮先用 `[5.3]` 统计词频，按 `[5.2]` 提出合并，再由 `[8.3]` 导出达到门槛的档位。剪枝时，`[7.1]` 和 `[7.2]` 分别提供一阶与高阶证据，`[6.1]` 和 `[6.2]` 负责选择删除集合。

| 源码章节 | 要回答的问题 | 核心入口 |
| :--- | :--- | :--- |
| `[1]` 基础设施 | 谁持有内存，如何分配线程和随机种子？ | `BigVec`、`PyRef`、`SplitMix64`、`parallel_for` |
| `[2]` 分词 | 同一张词图如何求最优路径、采样和替代切分？ | `DoubleArrayTrie`、`forward_scores`、`traceback` |
| `[3]` 分词器模型 | 如何组织词表、识别注册符号并保存模型？ | `TokenizerCore`、`BinLayout` |
| `[4]` 语料遍历 | 怎样并行读入和计数，同时保留文档顺序？ | `CorpusReader`、`TokenStream`、`TokenCounts` |
| `[5]` 词表生长 | 哪些相邻词片值得合并？ | `PairRun`、`MergeRanking`、`Growth` |
| `[6]` 约束剪枝 | 如何权衡损失、词表大小与 token 数？ | `DeletionCost`、`PruneTarget`、`solve_prune`、`UnigramPruner` |
| `[7]` 留一评分 | 排除一篇文档后，如何估计拆词的代价？ | `UnigramLoo`、`SplitBatch`、`Pruner` |
| `[8]` 训练调度 | 何时停止生长，何时导出各档？ | `TrainingTier`、`TrainingPlan` |
| `[9]` CPython 接口 | Python 参数和返回值怎样连接到引擎？ | `py_encode`、`PyTokenizer_decode`、`py_train` |

## 一、分词引擎

### 1. 双数组 Trie（`DoubleArrayTrie`，`_core.cpp`）

Unigram Viterbi 需要在每个起点快速枚举所有词表前缀匹配，引擎采用基于异或寻址的**双数组 Trie**：

- **核心数组**：
  - `base[node]`：节点 `node` 的子节点寻址偏移；
  - `check[next]`：记录 `next` 的父节点编号，未使用槽位为 `-1`；
  - `val[node]`：`TrieVal { double score; int32_t id; uint32_t len; }`（16 字节），非终结节点的 `id = -1`。
- **单步转移（`trie.step<Checked>(node, byte)`）**：`next = base[node] ^ byte`，若 `check[next] == node` 则转移成功。由于异或只翻转低 8 位，`next <= (max_base | 0xFF)` 恒成立。自有 Trie 在构建时保证 `(max_base | 0xFF) < size`；加载 mmap 模型时由 `build_accelerators()` 扫描实际最大非负 `base` 做同一判定，满足即走 `Checked=false` 的零边界检查快路径，否则（如人为构造的极端/损坏模型）自动回退到 `Checked=true` 的带边界检查安全路径，兼顾性能与内存安全。
- **紧凑构建算法（`build`）**：接收无序的 `(piece, TrieVal)` 列表，内部按 `(piece, id)` 排序去重后用显式栈做 DFS。分配偏移采用**双游标策略**：单孩子节点从全局最低空闲槽位 `first_free` 开始搜索（`pos` 与 `pos ^ delta` 必落在同一 256 槽块内，可充分回填前序空洞），多孩子节点从独立游标 `multi_free` 起步并在连续探查失败 $`\ge 16`$ 次后推进，彻底消除大词表半满密集区的线性扫描退化（50 万词表建 Trie 由 48.3 秒降至 0.98 秒，提速 49×，`.bpk` 体积仅增加 0.03%），并在末尾按 `keep = (max_base | 0xFF) + 1` 裁掉冗余空槽。80k 与 240k 词表的 Trie 槽位数分别减少约 50% 与 37%，`.bpk` 文件体积相应缩小约 30%，同时降低训练重切分时的内存占用。训练剪枝期同样直接复用 `DoubleArrayTrie`：每次剪枝只调用一次上述 `build()` 构建拓扑，并用局部 `id_node` 记录词片 ID 到节点的映射；后续词表均为其子集，仅停用旧终结节点、重编号幸存 ID 并更新 `max_len` 与根缓存，词频变化时以 $`O(|V|)`$ 原地刷新 `fwd_score` 与根分数。保留的无效分支不会被命中，解码结果与重新构建的 Trie 一致。
- **L1 根节点直连表与前向分数表**：`alignas(32) RootEntry root[256]`（32 字节 2 的幂对齐，移位即可寻址）缓存首字节对应的 `score / node / id / base / has_long`；`fwd_score[size]`（8 字节 `double`，非终结节点为 `NEG_INF`）替代前向扫描中对 16 字节 `TrieVal` 的读取，减半取值带宽。二者均在 `init_root()` 中一次性构建，编码期只读无锁。
- **双模式存储**：`base_vec/check_vec/val_vec` 用于自有内存；`set_view()` 可将指针直接绑定到二进制缓冲区或 `mmap` 区域，实现零拷贝加载。

### 2. 前向 Viterbi 与完美采样（`unigram_decode`，`_core.cpp`）

#### 2.1 为什么按起点前向 DP

相比按终点枚举所有后缀匹配的方案，按起点 $`s = 0 \dots n - 1`$ 沿 Trie 前向扫描具有以下优势：

- 每条候选边 $`(s, e)`$ 恰好被访问一次，全程在 C++ 数组上操作，零 Python 对象分配。
- **边的范围**：从起点 $`s`$ 出发，终点满足 $`s \lt e \le s+\min(M,n-s)`$。其中 $`M`$ 是允许的最大词长，$`n-s`$ 是剩余字节数。这个上界也适用于末尾只剩一个字节的情况。
- **首跳剥离与短路**：先从 `root[text[s]]` 松弛单字节词；若 `!has_long` 直接跳过 Trie。需要深入时用 `root` 内嵌的 `base` 直接计算第二字节的目标槽位，省去首跳的 `base[node]` 访存，后续节点沿 `base/check + fwd_score` 推进。
- **平局顺序一致性**：对于固定终点 $`e`$，起点 $`s`$ 从小到大访问，意味着 token 长度从长到短访问。配合严格大于 `if (sc > scores[e])` 更新，等概率平局时确定性保留最长 token。
- **同一张图，两种递推**：`forward_scores` 按起点枚举词边。`Viterbi` 保留最高分与对应前驱；`SamplePath` 累积所有路径的对数总权重，并按权重抽取一个前驱。两者共用 `traceback` 回溯。
- **剪枝时的替代切分**：若候选词长为 $`n`$ 字节，唯一覆盖全部字节的边是 $`0\to n`$。`alt_viterbi_split` 把最大边长限制为 $`n-1`$，就能用同一个 `Viterbi` 求出排除候选词本身后的最优切分。
- **Python 边界缓存**：`get_py_id` 按 ID 惰性缓存 `PyLong` 对象（仅用 `Py_INCREF` 兼容 Python 3.8+），单条编码复用 `thread_local` 的 `Ids/Offsets/Segmentation` 缓冲区，消除重复堆分配。

#### 2.2 环形分数缓冲与自适应回溯

分词暂存区 `Segmentation` 利用“终点 $`e`$ 最远只到 $`s + M`$”的有限视野性质，将前向 DP 分数数组压缩为 $`M + 1`$ 大小的**环形缓冲 `ring`**（按 2 的幂对齐，默认 64 个 `double` 仅 512 字节，常驻 L1 缓存）：每步读出 `ring[s & mask]` 后立即置为 `NEG_INF` 供下一轮复用，无需按文本长度分配和清零分数数组。回溯指针按文本长度与词表最大长度自适应选择：
- **常规文本（$`n \le 65536`$，或 $`M \gt 255`$）**：直接记录 4 字节 `best_node[e]`（Trie 节点编号），回溯时 O(1) 读取 `trie.val[node]` 即得 `(id, len)`，完全免去回溯期重走 Trie；
- **超长单段文本（$`n \gt 65536`$ 且 $`M \le 255`$）**：自动切换为 1 字节 `best_len[e]`（将 64 MB 长文本的回溯表从 256 MB 压至 64 MB），回溯时由 $`s = e - \text{best\_len}[e]`$ 沿原文重走已知必存在的 Trie 路径取 `id`。

逆序 token 直接追加到输出向量末尾，再用 `std::reverse` 原地翻转新增区间（纯指针交换，无中间暂存数组与二次拷贝）：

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

这样完全避免了中间字符串切片拷贝与字典反查，全程在连续数组上完成。调用 `tokenize()` 时，直接返回按 ID 缓存的 `PyBytes` 对象（`get_py_piece`），避免重复创建 bytes。

#### 2.3 完美采样与随机数

当 `alpha >= 0` 时进入 `SamplePath`，维护对数配分函数 `logsumexp` 并按 $`\exp(x - \mathrm{lse})`$ 做水塘采样。随机数生成器使用 `SplitMix64`（`_core.cpp`）：未设种子时以高精度时钟初始化并逐次推进；调用 `set_seed(k)` 后序列可复现。批量编码时按文档下标派生独立子种子（`derive_seed`），保证结果与线程调度无关。

![确定性整段 Viterbi 解码与线性精确完美采样](assets/viterbi_sampling.svg)

### 3. 文本预处理与特殊 Token（`TokenizerCore::encode_text`，`_core.cpp`）

- **NFC 快路径（RAII 结构 `Utf8Text`）**：纯 ASCII 字符串跳过 NFC，直接读取 CPython 内部缓冲区；非 ASCII 通过 `PyObject_Vectorcall`（Python 3.9+ 零元组分配）调用缓存的 `unicodedata.normalize` C 函数，并复用 `PyUnicode` 缓存的 UTF-8 表示。`Utf8Text` 始终持有缓冲区所属对象的强引用，保证生成器产出的临时 ASCII / bytes 在批量解码结束前不会释放，析构时再归还引用，无需复制文本。
- **整段解码与 1 GB 安全上限（`segment_range`）**：换行符视为普通字节，对特殊符号之间的整段纯文本一次性调用 `unigram_decode`（确定性与完美采样均为全长精确解）；仅当单段超过 1 GB（`kMaxSegmentBytes`）时，才沿最优路径回退 `max_len` 分块推进，防止 `int32_t` 索引溢出并锁死极端输入下的回溯内存。
- **正交双属性 Added Token（`set_added_tokens` / `find_special`）**：不同于 SentencePiece 的单一枚举或 HF 的双 API，BytePiece 将额外符号解构为两个正交开关——`atomic`（是否在原文中原子匹配）与 `special`（解码时是否跳过）：
  - `atomic=True, special=True`：Chat/FIM 控制符（原子匹配，解码跳过）；
  - `atomic=True, special=False`：领域原子词（原子匹配，解码保留）；
  - `atomic=False, special=True`：纯结构控制符（不进匹配 Trie，零开销且无法被文本注入，仅按 ID 程序插入）。
  只有 `atomic=True` 的符号进入 `special_trie` 并标记 `special_first_byte[256]`，因此未注册原子符号时没有任何额外开销。当所有原子符号共享同一首字节（如 `<s>`、`<|im_start|>` 均为 `<`，即 `special_first_count == 1`）时，预扫描直接调用标准库 `memchr`（底层为 SIMD 实现）跳跃到候选位置，消除逐字节函数调用开销。注册时在 C++ 层前置校验 ID 冲突（禁止覆写普通词片、禁止占用非同名内置 `0/1/2`、禁止多符号共享 ID），校验失败不改变现有状态。`allowed_special` / `disallowed_special` 掩码通过 `added_str2idx` 映射表按符号名下标索引；黑名单命中时通过 `EncodeError` 回传具体符号 ID 与字节偏移，批量编码记录最小失败下标，报错信息可直接定位到语料行。
- **批量编码**：`Utf8Text` 持有规范化后的输入，`EncodedText` 保存单篇的 ID、偏移和错误信息。`encode_rows` 按输入下标派生随机种子，并行填写各行。工作线程遇到错误时，只跳过下标更大的行。这样，即使第 128 行先报错，第 1 行的错误也能优先返回。
- **扁平输出**：`pack_flat` 先把各行的 token 数累加为偏移，再把每行复制到对应区间。编码线程上限随输入每 16 KiB 增加 1；拼接线程上限随输出每 1 MiB 增加 1，最多使用与编码相同的线程数。
- **批量解码**：`decode` 和 `decode_batch` 通过 `PyObject_GetBuffer` 取得连续视图，由 `native_id_buffer` 确认能否直接读取一维原生 32/64 位整数缓冲区（NumPy、`array.array`、`memoryview`），其余可迭代输入交给 `PySequence_Fast`。两条路径共用 ID 校验、特殊符号过滤和 UTF-8 拼接逻辑。`decode_batch` 在一次调用内复用字符串缓冲区，每条结果独立转换为 Python 字符串。

### 4. 二进制格式、惰性构建与 mmap

**一份布局，两个方向。** `.bpk` 的前 64 字节是 `BinHeader`，其中前 8 字节为魔数 `BPC20002`。`BinLayout::init` 根据头部计算各段的位置，每段按 8 字节对齐。`serialize` 用这份布局确定分配大小并写入各段；`load_binary` 用文件长度校验同一份布局，再建立视图。

| 存储顺序 | 内容 | 加载后的归属 |
| :--- | :--- | :--- |
| 词片长度、`is_str` | 每个 ID 对应的字节数和类型 | 组装为 `PieceSlot` |
| `scores`、`counts` | `float64` 对数得分、`uint64_t` 原始频数 | 复制到模型数组，版本 2 省略频数段，加载时补零 |
| `blob`、`added` | 词片字节串和附加标记的属性 | `PieceSlot` 引用原始字节，`register_added` 恢复附加标记 |
| 普通与特殊词片的 Trie | 两组 `base`、`check`、`val` | `BinTrie::map` 直接引用缓冲区 |

**映射生命周期。** Python 扩展在模型存活期间持有底层缓冲区视图。`get_py_piece` 在首次访问某个 ID 时创建相应的 Python 对象，`ensure_piece2id` 在首次反查时建立哈希表。写出版本为 3。旧模型中 `BinSpecMeta::flags` 为零时，按 `atomic` 和 `special` 同时开启解释。

**跨进程传递。** `tokenizer.py` 中的 `__reduce__` 把 `to_bytes()` 的结果作为构造参数，`__setstate__` 恢复 Python 配置。子进程直接使用模型中保存的两棵 Trie。

## 二、训练引擎

`Trainer.train()` 校验参数后调用 `_core.train`。C++ 先执行 Grow，再执行 Prune，返回词片与频数。Python 用 `_assign_ids` 合并预留符号并构造 `Tokenizer`，中间不经过 JSON。设置 `verbose=True` 时，`Progress` 将各步骤耗时写入 `stderr`。

![BytePiece 1.0.0 全阶统一 Grow-and-Prune 训练架构](assets/architecture.svg)

### 1. Grow · 读取语料与统计字节对

- **单生产者-多消费者流水线**：主线程（持有 GIL）从 Python 迭代器读取文本并执行 NFC 归一化；`isolate_digits=True` 时由 `split_training_chunks` 按 `Py_UNICODE_ISDECIMAL` 切出独立数字块（此时后续 LOO 统计以非数字片段为边界），每 1,000 条或 4 MiB 推入有界队列 `BatchQueue`；工作线程（无 GIL）并发消费。
- **第 0 轮直接数字节**：初始词表只有 256 个单字节词片，切分唯一。每个线程用 `ByteCounts` 同时累加字节频次和 $`256 \times 256`$ 的稠密字节对计数（512 KiB）。`MergeRanking::seed` 按合并收益补入至多 256 个新词片。未出现的字节在词表中保留一次计数，计算压缩率时用实际字节数。
- **同一规则处理重复词片**：第 0 轮数字节对，后续各轮数词片对，都由 `PairRun` 处理连续重复。以 `aaaab` 为例，两个不重叠的 `aa` 都计入，末尾的 `ab` 也计入。`aa` 和 `ab` 是分别估计收益的两个候选。
- **双轨零开销语料缓存（`CorpusCache`：16 MiB RAM Slab / 匿名 `SpillFile` `pread` 溢盘）**：
  - 当归一化字节总量 $`\le \text{cache\_mb}`$（默认 4,096 MiB）时，按 16 MiB 定长内存块（`slabs`，经 `BigAlloc` 直接由 `mmap` / `VirtualAlloc` 分配并启用 Linux 透明大页，释放即归还内核、零 `malloc` arena 滞留）紧凑存储原始字节与块偏移（彻底消除单一 `std::vector` 2× 扩容的瞬时峰值翻倍），并按文档长度降序（LPT）排好调度序列，使后续轮次全程脱离 Python GIL、在纯 C++ 内存上飞速并行；
  - 当总量超过 `cache_mb`（如 10 GB～30 GB 超大语料）时，POSIX 平台通过 `SpillFile`（`mkstemp` 后立即 `unlink` 的匿名临时文件，进程异常退出亦零残留）自动落盘（写出每个 slab 后立即释放内存）；后续轮次预先按约 **1 MiB 连续字节批**划分区间，由工作线程通过 `::pread` 读入线程局部缓冲——**既完全避开每轮重跑 Python JSON 解析与 NFC 归一化，又消除 `mmap(MAP_SHARED)` 将整份文件页计入进程 `VmHWM` 的内存虚高**（Windows 或 `cache_mb=0` 时自动退回零盘 `feed_texts_pipeline` 流式重读）。

### 2. Grow · 切分与 UTF-8 检查

`TrainingPlan::train` 先调用 `seed` 建立初始词表，随后交替执行 `Growth::step` 和到期档位的 `export_from`。每次生长用一次语料扫描收集词频与词对，按固定倍率 `kGrowth = 1.5` 提出新词。中间档位只取得快照，下一轮仍沿原来的轨迹生长。

- **调度顺序与输出顺序**：`CorpusReader::scan` 把内存块、临时文件和流式输入都视为一批批字节片段。只统计频次时，内存中的长片段优先处理。高阶模型还需要原始顺序，因此各线程按批号提交结果，`TokenStream::join` 通过前缀和确定每批 token 和文档长度的写入位置。
- **窗口与回溯**：生长和剪枝共用 `TrainingDecoder::decode`。不超过 16 MiB 的片段整段做 Viterbi；更长的片段分窗处理。窗口从左到右推进，窗内回溯的 `ids` 从右到左排列。统计词对时按 `(ids[j], ids[j - 1])` 读取，并保留上一窗的末词与配对状态；输出 token 流时按正序写入。
- **词频归约与词表压缩**：`TokenCounts::reduce` 汇总各线程的词频。频次为零的多字节词片也不会出现在任何相邻对中。为了让相邻对的 ID 始终对应本轮词片，等候选排序结束后再移除这些词片。`Growth::tried` 保留它们的字节串，防止下一轮重复引入。
- **6 态 UTF-8 合并门控（`utf8_piece_kind` / `utf8_merge_ok`）**：每轮建 Trie 时将词片字节长度与 3 位 UTF-8 状态打包进单数组 `pmeta[id] = (plen << 3) | ukind`（`ukind`：`0=COMPLETE`、`1=CONT`、`2..4=NEED1..3`、`5=INVALID`）；热循环仅需 1 条判断 `(ku == 0 && kv == 0) || (ku >= 2 && ku <= 4 && kv == 1)`，允许合法多字节字符逐轮闭合，同时在源头封杀一切跨字符残字节拼接，避免它们污染哈希表。

### 3. Grow · 分片计数与多档导出

- **8 字节单字打包槽位**：当词表 $`V \lt 2^{20}`$ 时，将 `(u << 20) | v`（高 40 位）与 24 位饱和计数（低 24 位，满 `0xFFFFFF` 溢出至极小 `overflow` 表）打包进单个 `uint64_t`。相比常规 16 字节 `(key, count)` 键值槽位，全规模 pair 哈希表内存直接**腰斩**，每条缓存行容纳的槽位翻倍。
- **复用本地表 + 256 分片并行归约**：工作线程跨轮复用 64 字节对齐的 `Growth::Worker::pairs`（`1 << 18` 槽 = 2 MiB/线程，每轮仅清零避免重复 `malloc`），每 128 次写入检查一次容量并刷入按 64 字节缓存行独立对齐的 256 分片全局表（消除多线程刷写伪共享）。
- **从计数到收益**：`MergeRanking::score` 对稠密表和分片表使用同一公式。`decrease(x, f)` 对应算法原理 §3.1 中的 $`A(x,f)=\phi(x)-\phi(x-f)`$。合并一次 `uu` 要消耗两个 `u`，因此要减去 $`A(C_u,2f)`$。只保留至少出现两次且收益为正的候选。
- **先排序，再按字节串去重**：收益和频次按降序排，同分时按左右词片的字节串升序排。`select` 在每个分片保留前 `max(3 * need + 512, 4096)` 对，随即释放该分片。全局前 $`k`$ 对必在各分片前 $`k`$ 对的并集中。`append` 按上述顺序拼接词片，跳过已尝试的字节串。若 `a + bc` 和 `ab + c` 同时入选，两者只产生一个 `abc`；名额不足时再从保留的候选中补选。

**在添加新词之前导出。** 设本轮开始时有 $`V`$ 个词片，某档扣除预留符号后的目标为 $`K_i`$。当 $`V \ge \lceil 1.5 K_i \rceil`$ 时，`TrainingPlan::take_due` 取出这一档。刚统计的频次对应本轮词表，因此先从存活词片中取快照，再加入新候选。若没有可加入的候选，所有剩余档位一起进入剪枝。

例如请求 `[803, 259, 403, 403]`，仅保留 3 个内置符号时，第二档直接取第 0 轮的字节表，后两档在词片数首次达到 600 时各自剪枝，第一档等到 1200。`TrainingTier::index` 记录原请求位置，导出时按这个位置写回。若 `ensure_unicode=True`，`strip_incomplete_utf8` 只在快照中把未闭合的前缀拆回字节，主线仍可在下一轮把它们补全。

<details>
<summary>只设压缩率下限时，Grow 在哪里停止？</summary>

每个仅设 `min_compression` 的档位单独跟踪留一损失。当前压缩率 $`B/T`$ 达到该档下限时，`TrainingPlan::probe` 在当前快照上计算一次损失，达到下限的各档共用这个结果。`TrainingTier::observe` 将它与本档上次的损失比较。首次上升时，将停止门槛设为 $`\lceil 1.5^2 V\rceil`$，即再留两轮生长的空间。若更早耗尽候选或达到 $`2^{20}-1`$ 个词片的上限，就从当前词表导出。

</details>

### 4. Prune · 评估删除代价与剪枝

达到最后一个档位的门槛时，`Final Sync` 只统计词频，省去构建候选词对表的开销。若某轮已经耗尽候选，则直接使用该轮的频次。最后一次导出前，`TrainingPlan::train` 释放 `Growth` 的工作区，保留语料供剪枝重新分词。`export_from` 按训练阶数选择评分方法：

| 入口 | 输入 | 如何估计删除代价 |
| :--- | :--- | :--- |
| `unigram_prune` | 词频和留一修正量 | 对替代切分计算一阶熵损。 |
| `anygram_prune` | 各文档的 token 序列 | 用 `any-gram` 估计替换及后继上下文的损失变化。 |

两个评分器都按当前词片 ID 写入 `DeletionCost`。`loss` 表示拆分后的损失减去原损失，一阶用 nat，高阶用 bit。`extra_tokens` 表示单独拆开这个词片增加的 token 数。单字节词片的代价始终为正无穷。

`PruneTarget` 只记录两个上限：可用的词片数 $`K`$（已扣除预留 ID）和训练集允许的 token 数 $`B/C`$。省略的约束视为无上限。若本阶段还剩 $`r`$ 轮，`share` 把算法原理 §3.5 的删除名额 $`D`$ 和剩余预算 $`B_{\text{tok}}`$ 换算成本轮的 $`\lceil D/r\rceil`$ 和 $`B_{\text{tok}}/r`$。例如还要删 5 个词，允许增加 9 个 token，剩两轮：首轮至少删 3 个词，预算为 4.5 个 token；下一轮按实际词表和频次重新计算。

一阶路径从 `[6.8]` 的 `UnigramPruner::prune_to` 读起。训练时，每一档在自己的快照上一轮轮缩小词表，达到上限后再用留一修正做至多两轮自由删词。外部词频表则由 `prune_counts` 沿同一条剪枝路径依次取出各档。以拆分 `aba → a + b + a` 为例：

1. **计价**。若 `aba` 出现 4 次，`a` 增加 8 次，`b` 增加 4 次，全语料多出 8 个 token。`[6.4]` 的 `UnigramLoss::evaluate` 先合并相同子词的次数，再计算损失。由于对数是非线性的，把 `a` 分两次各增加 4 次并独立计价会算错。
2. **更新词表**。选中 `aba` 后，`[6.5]` 的 `compact` 移除它，`reindex` 更新存活词片的 ID 和 Trie 终结节点之间的映射。
3. **回流频次**。`[6.6]` 的 `redistribute` 在剩余词表上重新切分被删词，把原频次分配给子词。`drop_dead` 继续重切存活词片并移除零频项，直到词表大小稳定。`[6.7]` 的 `refine` 将这些步骤组成一轮剪枝。

`PruneRanking::select` 在给定惩罚系数下选择词片，按百万分之一的精度比较代价，同分时先删较短的词片，再按字节串升序决胜。`solve_prune` 用 `eval_nested_inc` 检查整组拆分的 token 增量：先同时屏蔽选中的词片，再逐个切分它们的字节串，最后恢复原得分。选出的 ID 可直接用于压缩词表。

<details>
<summary>一阶：词频和文档直方图</summary>

`unigram_loo` 用同一次切分得到词频 $`C_w`$ 和文档直方图 $`H(w,c)`$，后者表示词片 $`w`$ 恰好出现 $`c`$ 次的文档数。例如两篇文档里分别出现 2 次和 3 次，排除其中一篇后，可用的次数分别是 3 和 2。`UnigramLoo::finish` 按相同的文内频次合并各篇的贡献：

$$
\Phi_{\mathrm{LOO}}(w)=\sum_{c\ge 1} H(w,c)\thinspace c\ln(C_w-c+\varepsilon).
$$

`record` 分三种情况存放直方图：$`c=1`$ 直接累加到 `singles`；$`2\le c\lt 2^{20}`$ 将词片 ID 和次数打包，按 ID 的低 8 位分片；更大的次数单独存放。每个词片只由一个分片写入。对 $`c\ge 2`$，先用 `q1e6` 把每篇的贡献舍入到百万分之一 nat，再做整数归约。

- **剪枝**：`UnigramPruner` 将上式转为修正量 $`\delta\Phi(w)=\min(0,\thinspace\Phi_{\mathrm{LOO}}(w)-C_w\ln C_w)`$，多轮删词沿用初值。`compact` 每次都把修正量和对应词片一起移动。仅有外部词频的 `Tokenizer(pieces, drop_dead=True)` 使用普通最大似然计数。
- **生长停止探针**：`UnigramLoo::loss` 还要按文档长度 $`T_d`$ 计算分母，得到 $`\sum_d T_d\ln(T-T_d+\varepsilon |V|)-\sum_w\Phi_{\mathrm{LOO}}(w)`$。先合并长度直方图，再按长度升序累加，使浮点求和顺序与线程调度无关。

</details>

<details>
<summary>高阶：替代切分和 C 接口</summary>

`Trainer(order=2)` 及更高阶（含 `'inf'`）通过 `trainer.py` 的 `_build_anygram_config()` 接入 `any-gram>=0.1.3`。`Pruner::probe` 调用 `ag_score_loo` 评估整份语料，`Pruner::anygram_prune` 则需要每个候选的收益。两者都由 `AnyGramConfig::train` 调用 `ag_fit_trainer`，模型句柄离开作用域时自动调用 `ag_free`。

高阶剪枝至多执行两轮。每一轮依次完成以下步骤：

1. **重新分词**。`encode_stream` 按文档顺序生成 `(tokens, lens)` 并同步计数。`apply_counts` 为单字节保留至少一次计数，`refresh_scores` 在原 Trie 上更新分数。
2. **生成替代切分**。`SplitBatch` 并行计算多字节词片的最优替代切分，再按词片 ID 打包。批次中第 `i` 个候选的原 ID 是 `words[i]`，子词为 `pieces[offsets[i]:offsets[i+1]]`。
3. **收益转代价**。`ag_score_delete_words` 在 `loo=1` 下返回左右收益与出现次数。`AnyGramConfig::deletions` 把两项收益相加取负，写回原 ID 对应的 `DeletionCost`。若拆成 $`k`$ 段，出现 $`c`$ 次，则增加 $`(k-1)c`$ 个 token。
4. **按预算删词**。零频多字节词片先抵扣删除名额。`PruneTarget::share` 算出本轮的名额和预算，再交给 `solve_prune` 选择删除集合。最后一次删除后重新统计词频，再用 `unigram_prune` 清理死词。若高阶拟合或删词评分失败，剪枝回退到一阶；读取语料时的异常直接传回 Python。

</details>

## 三、Python 管线

`Tokenizer`（`tokenizer.py`）继承自 `_core.CoreTokenizer`。使用默认选项且没有后处理器时，`encode` 和 `encode_batch` 直接调用 C++。请求结构化输出时，按以下顺序阅读：

1. `_Options.pop_from` 提取 Python 侧选项。右截断且无需溢出窗口时，`_early_truncate_length` 先为特殊符号预留位置，让 C++ 只返回需要的正文部分。
2. `_apply_pipeline` 将原始分词结果与偏移组装成 `_Encoded`，应用模板或拼接句对，再由 `truncate` 对齐截取 ID、类型和偏移。滑窗步长为 `max_length - stride`，左右截断按相反方向取窗。
3. `_pack_batch` 按各行截断后的长度确定填充宽度。`pad_and_mask` 同时计算填充位置和注意力掩码，未填充的行也按实际 token 数生成掩码。`_pack_output` 最后按请求组织返回值。

| 组件 | 位置 | 实现要点 |
| :--- | :--- | :--- |
| `_Options` / `_pack_output` | `tokenizer.py` | 数据类统一吸收截断、填充、张量等 12 个选项；`_pack_output` 统一输出 tuple / dict / NumPy / PyTorch |
| Offset Mapping | `tokenizer.py` / `_core.cpp` | C++ 记录字节区间；纯 `return_offsets=True` 且 NFC 未改文本时由 C++ `to_char_offsets` 原地换算字符下标（32 线程提速 2.7×），NFC 改变文本时 C++ 返回 `NotImplemented` 回退 `_align_nfc_chars` 对齐原串，其余场景经 `_byte_offsets_to_char_offsets` 向量化映射 |
| `AddedToken` / `add_tokens` / `add_special_tokens` | `pipeline.py` / `tokenizer.py` | 统一入口支持列表自动分配 ID 或字典指定 ID；`atomic × special` 正交控制匹配与解码行为 |
| `_Encoded` / `TemplateProcessor` | `pipeline.py` | `_Encoded` 让 `ids`、`type_ids` 和 `offsets` 共用切片与拼接规则。`TemplateProcessor` 预编译单句和句对模板，插入的特殊符号使用 `(0, 0)` 偏移 |
| `FIMProcessor` / `IncrementalDecoder` | `pipeline.py` | 支持 PSM/SPM 代码填充；流式解码调用 C++ `utf8_valid_prefix_len`（仅检查末尾至多 3 字节）缓存残余 UTF-8 字节 |
| `apply_chat_template` | `tokenizer.py` | 支持 Jinja2 沙箱渲染或 Python callable；字符串模板按内容缓存编译结果（最多 32 个），每次独立渲染消息与参数，不缓存输出、不影响 pickle，Jinja2 仍按需导入；内置原生 AST 扩展 `GenerationExtension`，无需正则替换或哨兵字符串即可解析 `{% generation %}`，结合流式渲染字符区间与 `_Encoded.offsets` 一次生成 `assistant_masks` |
| `Trainer` 预留特殊符号 | `trainer.py` | `_training_tiers` 将单个约束广播到多档。`_assign_ids` 先为注册符号预留 ID，`_make_tokenizer` 按长度和字节序为普通词片分配剩余 ID。各档共用同一份预留表 |
| 生态导出 | `converters.py` | `to_sentencepiece`；`to_hf_tokenizer` 通过 GPT-2 字节到 Unicode 映射 + 无正则 `ByteLevel` 实现无损 HF Unigram 导出（整段逐 token 一致）；`to_transformers` 包装为 `PreTrainedTokenizerFast` |
