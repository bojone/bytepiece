[首页](../README.md) · [使用指南](guide.md) · [算法原理](algorithm.md) · **代码实现** · [性能基准](benchmarks.md) · [更新日志](CHANGELOG.md) &nbsp;|&nbsp; **中文** / [English](implementation_en.md)

# BytePiece 代码实现解析

本文档对照源码介绍 BytePiece 的工程实现，解释各核心数据结构与优化手段。数学推导请参阅 [algorithm.md](algorithm.md)。

## 代码结构总览

```text
bytepiece/
├── bytepiece/
│   ├── __init__.py        # 对外导出入口
│   ├── trainer.py         # 训练器封装（调用 C++ train、合并预留符号 ID 并返回 Tokenizer）
│   ├── tokenizer.py       # 分词器本体（编码/批量管线、偏移对齐、截断填充、特殊 Token、二进制 mmap）
│   ├── pipeline.py        # 序列与管线工具（_Encoded、AddedToken、TemplateProcessor、FIM、IncrementalDecoder）
│   ├── converters.py      # 第三方生态导出（SentencePiece、HuggingFace tokenizers、Transformers）
│   └── _core.cpp          # C++17 核心引擎（双数组 Trie、8B 紧凑分片表、Grow-and-Prune 训练、二进制 mmap）
├── setup.py               # 构建 C++ 扩展（仅需 C++17 编译器）
└── pyproject.toml         # PEP 517 构建配置
```

运行时唯一的第三方依赖是 `numpy`；所有计算密集型路径（含训练阶段进度日志 `Progress`）均在 `_core.cpp` 中完成，Python 层只负责参数校验、调度与外围功能。

---

## 一、分词引擎实现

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

### 2. 前向 Viterbi 与完美采样（`unigram_decode<Sample>`，`_core.cpp`）

#### 2.1 为什么按起点前向 DP

相比按终点枚举所有后缀匹配的方案，按起点 $`s = 0 \dots n - 1`$ 沿 Trie 前向扫描具有以下优势：

- 每条候选边 $`(s, e)`$ 恰好被访问一次，全程在 C++ 数组上操作，零 Python 对象分配。
- **主/尾分区扫描**：以 `safe_end = max(0, n - max_len + 1)` 将起点分为主区间与末尾边界区间。主区间内 `s + max_len <= n` 恒成立，直接使用 `limit = text + s + max_len`，消去每个字节上的 `std::min` 钳位与 `s + 1 >= n` 分支；末尾至多 `max_len - 1` 个字节以 `text + n` 为上界。
- **首跳剥离与短路**：先从 `root[text[s]]` 松弛单字节词；若 `!has_long` 直接跳过 Trie。需要深入时用 `root` 内嵌的 `base` 直接计算第二字节的目标槽位，省去首跳的 `base[node]` 访存，后续节点沿 `base/check + fwd_score` 推进。
- **平局顺序一致性**：对于固定终点 $`e`$，起点 $`s`$ 从小到大访问，意味着 token 长度从长到短访问。配合严格大于 `if (sc > scores[e])` 更新，等概率平局时确定性保留最长 token。
- **编译期双模式**：Viterbi 与完美采样共用同一个模板函数 `unigram_decode<Sample>`，通过 `if constexpr` 在编译期消除分支，零运行时开销。
- **Python 边界缓存**：`get_py_id` 按 ID 惰性缓存 `PyLong` 对象（仅用 `Py_INCREF` 兼容 Python 3.8+），单条编码复用 `thread_local` 的 `Ids/Offsets/Segmentation` 缓冲区，消除重复堆分配。

#### 2.2 环形分数缓冲与自适应回溯

分词暂存区 `Segmentation` 利用“终点 $`e`$ 最远只到 $`s + M`$”的有限视野性质，将前向 DP 分数数组压缩为 $`M + 1`$ 大小的**环形缓冲 `ring`**（按 2 的幂对齐，默认 64 个 `double` 仅 512 字节，常驻 L1 缓存）：每步读出 `ring[s & mask]` 后立即置为 `NEG_INF` 供下一轮复用，无需按文本长度分配和清零分数数组。回溯指针按文本长度与词表最大长度自适应选择：
- **常规文本（$`n \le 65536`$，或 $`M > 255`$）**：直接记录 4 字节 `best_node[e]`（Trie 节点编号），回溯时 O(1) 读取 `trie.val[node]` 即得 `(id, len)`，完全免去回溯期重走 Trie；
- **超长单段文本（$`n > 65536`$ 且 $`M \le 255`$）**：自动切换为 1 字节 `best_len[e]`（将 64 MB 长文本的回溯表从 256 MB 压至 64 MB），回溯时由 $`s = e - \text{best\_len}[e]`$ 沿原文重走已知必存在的 Trie 路径取 `id`。

逆序 token 直接追加到输出向量末尾，再用 `std::reverse` 原地翻转新增区间（纯指针交换，无中间暂存数组与二次拷贝）：

```cpp
size_t old_size = out.size();
for (int32_t e = end_pos; e > 0;) {
    int32_t node = best_node[e];   // 常规路径 O(1) 直取；超长路径改读 best_len[e] 并重走 Trie
    int32_t s = e - trie.val[node].len;
    out.push_back(trie.val[node].id);
    if constexpr (WithOffsets) offsets->emplace_back(base + s, base + e);
    e = s;
}
std::reverse(out.begin() + old_size, out.end());
```

这样完全避免了中间字符串切片拷贝与字典反查，全程在连续数组上完成。调用 `tokenize()` 时，直接返回按 ID 缓存的 `PyBytes` 对象（`get_py_piece`），避免重复创建 bytes。

#### 2.3 完美采样与随机数

当 `alpha >= 0` 时进入 `unigram_decode<true>`，维护对数配分函数 `logsumexp` 并按 $`\exp(x - \mathrm{lse})`$ 做水塘采样。随机数生成器使用 `SplitMix64`（`_core.cpp`）：未设种子时以高精度时钟初始化并逐次推进；调用 `set_seed(k)` 后序列可复现。批量编码时按文档下标派生独立子种子（`derive_seed`），保证结果与线程调度无关。

![确定性整段 Viterbi 解码与线性精确完美采样](assets/viterbi_sampling.svg)

### 3. 文本预处理与特殊 Token（`TokenizerCore::encode_text`，`_core.cpp`）

- **NFC 快路径（RAII 结构 `Utf8Text`）**：纯 ASCII 字符串跳过 NFC，直接读取 CPython 内部缓冲区；非 ASCII 通过 `PyObject_Vectorcall`（Python 3.9+ 零元组分配）调用缓存的 `unicodedata.normalize` C 函数，并复用 `PyUnicode` 缓存的 UTF-8 表示。`Utf8Text` 始终持有缓冲区所属对象的强引用，保证生成器产出的临时 ASCII / bytes 在批量解码结束前不会释放，析构时再归还引用，无需复制文本。
- **整段解码与 1 GB 安全上限（`segment_range`）**：换行符视为普通字节，对特殊符号之间的整段纯文本一次性调用 `decode_chunk`（确定性与完美采样均为全长精确解）；仅当单段超过 1 GB（`kMaxSegmentBytes`）时，才沿最优路径回退 `max_len` 分块推进，防止 `int32_t` 索引溢出并锁死极端输入下的回溯内存。
- **正交双属性 Added Token（`set_added_tokens` / `find_special`）**：不同于 SentencePiece 的单一枚举或 HF 的双 API，BytePiece 将额外符号解构为两个正交开关——`atomic`（是否在原文中原子匹配）与 `special`（解码时是否跳过）：
  - `atomic=True, special=True`：Chat/FIM 控制符（原子匹配，解码跳过）；
  - `atomic=True, special=False`：领域原子词（原子匹配，解码保留）；
  - `atomic=False, special=True`：纯结构控制符（不进匹配 Trie，零开销且无法被文本注入，仅按 ID 程序插入）。
  只有 `atomic=True` 的符号进入 `special_trie` 并标记 `special_first_byte[256]`，因此未注册原子符号时没有任何额外开销。当所有原子符号共享同一首字节（如 `<s>`、`<|im_start|>` 均为 `<`，即 `special_first_count == 1`）时，预扫描直接调用标准库 `memchr`（底层为 SIMD 实现）跳跃到候选位置，消除逐字节函数调用开销。注册时在 C++ 层前置校验 ID 冲突（禁止覆写普通词片、禁止占用非同名内置 `0/1/2`、禁止多符号共享 ID），校验失败不改变现有状态。`allowed_special` / `disallowed_special` 掩码通过 `added_str2idx` 映射表按符号名下标索引；黑名单命中时通过 `EncodeError` 回传具体符号 ID 与字节偏移，批量编码记录最小失败下标，报错信息可直接定位到语料行。
- **批量调度与解码快路径**：`encode_batch` / `encode_batch_flat` 复用 `thread_local` 结果向量容量，并在派生工作线程前取出裸指针按值捕获（避免 `thread_local` 变量在 lambda 中解析为子线程自身实例）；实际线程数按总字节数 `min(want_threads, total_bytes / 16384 + 1)` 自适应收敛，小批量不产生空转线程开销。`decode` / `decode_batch` 对一维连续原生整数缓冲区（NumPy `int32`/`int64`/`uint32`/`uint64`、`array.array`、`memoryview`）经 `PyObject_GetBuffer` 走零拷贝 `decode_typed<T>` 快速通道（`int32` 提速 4.2×）；其余输入使用 `PySequence_Fast` 直读列表/元组底层指针（仍兼容任意可迭代对象），配合 `reserve` 一次分配拼接，省去逐 token 创建迭代器与临时 `PyLong` 的开销。

### 4. 二进制格式、惰性构建与 mmap

- **二进制布局（`BinHeader` / `BinReader`）**：魔数 `BPC20002` + 64 字节定长头部，后接 8 字节对齐的词表长度表、`is_str` 标记、`float64` 对数得分表、`uint64_t` 原始频数表（无频数记 `0`）、字符串 blob、Added Token 元数据（`BinSpecMeta` 存储 `kFlagAtomic / kFlagSpecial` 标志位，兼容 `flags=0` 时默认双开）以及完整的双数组 Trie 内存镜像。含频数表的布局版本号为 `3`；读取端同时兼容旧版 `version = 2`（频数补 `0`），保证 `JSON ↔ BPK` 频数与得分严格无损互转。
- **毫秒级加载（`load_binary`）**：通过 `mmap` 映射文件后，Trie 指针直接指向映射页（页对齐保证所有 8 字节对齐段的内存访问安全）。词表仅记录轻量的 `PieceSlot { const char* ptr; uint32_t len; bool is_str; }`；`PyBytes`/`PyUnicode` 对象（`get_py_piece`）和反查哈希表（`ensure_piece2id`）全部**惰性构建**，因此 `encode` 场景下 24 万词表加载仅需约 1 毫秒。
- **Pickle 支持（`tokenizer.py` 的 `__reduce__` / `__setstate__`）**：`Tokenizer.__init__` 原生接受二进制缓冲区，直接以 `to_bytes()` 作为构造参数完成跨进程序列化，无需重新建 Trie。

---

## 二、训练引擎实现

训练入口在 `bytepiece/trainer.py` 的 `Trainer.train()`。整个训练管线在 C++ 侧收敛为**单个无状态函数 `_core.train(texts, max_vocab_sizes, ...)`**（`_core.cpp` 的 `py_train`），与外部词频去死词用的 `_core.unigram_prune`（由 `Tokenizer(..., drop_dead=True)` 调用）对称；Python 侧只负责极简参数校验，并将返回的 `(piece, count)` 列表经 `_assign_ids` 与预留特殊符号合并 ID 后直接构建并返回 `Tokenizer`（单尺寸返回 `Tokenizer`，多尺寸返回 `list[Tokenizer]`），全程无中间 JSON / base64 序列化。`verbose=True`（默认）时由 C++ RAII 结构 `Progress` 向 `stderr` 输出轻量阶段日志（`Round 0`、`Merge R1..R15`、`Final Sync`、`Prune (K=..., C>=...)`），长阶段按 30 秒节流输出，`verbose=False` 完全静默、零计时开销。

所有阶段调度与内存生命周期均由 C++ 局部作用域（RAII）精确管理。整体流程分为四个阶段：

![BytePiece 1.0.0 全阶统一 Grow-and-Prune 训练架构](assets/architecture.svg)

### 1. Grow 阶段（第 0 轮）：单遍读盘、双轨缓存与稠密字节对计数

- **单生产者-多消费者流水线**：主线程（持有 GIL）从 Python 迭代器读取文本并执行 NFC 归一化；`isolate_digits=True` 时由 `split_training_chunks` 按 `Py_UNICODE_ISDECIMAL` 切出独立数字块（此时后续 LOO 统计以非数字片段为边界），每 1,000 条或 4 MiB 推入有界队列 `BatchQueue`；工作线程（无 GIL）并发消费。
- **零 Viterbi、零哈希首轮**：第 0 轮词表为 256 单字节，无需调用 Viterbi 与哈希表。每个工作线程直接用 512 KiB 稠密数组 `uint64_t[65536]`（常驻 L2 缓存）统计全部 $`256 \times 256`$ 相邻字节对（含同字节不重叠配对），同时累加 `byte_cnt[256]`，首轮结束后直接按 $`\Delta\mathrm{NLL}_{\text{merge}}`$ 选出前 512 个词片。
- **双轨零开销语料缓存（`CorpusCache`：16 MiB RAM Slab / 匿名 `SpillFile` `pread` 溢盘）**：
  - 当归一化字节总量 $`\le \text{cache\_mb}`$（默认 4,096 MiB）时，按 16 MiB 定长内存块（`slabs`，经 `BigAlloc` 直接由 `mmap` / `VirtualAlloc` 分配并启用 Linux 透明大页，释放即归还内核、零 `malloc` arena 滞留）紧凑存储原始字节与块偏移（彻底消除单一 `std::vector` 2× 扩容的瞬时峰值翻倍），并按文档长度降序（LPT）排好调度序列，使后续轮次全程脱离 Python GIL、在纯 C++ 内存上飞速并行；
  - 当总量超过 `cache_mb`（如 10 GB～30 GB 超大语料）时，POSIX 平台通过 `SpillFile`（`mkstemp` 后立即 `unlink` 的匿名临时文件，进程异常退出亦零残留）自动落盘（写出每个 slab 后立即释放内存）；后续轮次预先按约 **1 MiB 连续字节批**划分区间，由工作线程通过 `::pread` 读入线程局部缓冲——**既完全避开每轮重跑 Python JSON 解析与 NFC 归一化，又消除 `mmap(MAP_SHARED)` 将整份文件页计入进程 `VmHWM` 的内存虚高**（Windows 或 `cache_mb=0` 时自动退回零盘 `feed_texts_pipeline` 流式重读）。

### 2. Grow 阶段（第 1+ 轮）：单遍整段精确 Viterbi 与 6 态 UTF-8 门控（`process_span`）

从第 1 轮起沿固定几何步长（`kGrowth = 1.5`，不因目标尺寸中途截断，32k～100k 词表约 12～15 轮）生长直至首次满足 `V >= grow_target`，每轮仅执行**严格单遍解码**：

- **整段精确解码与免翻转回溯**：对每个文本段以 `kWin = 16 MiB` 安全封顶调用 `unigram_decode<false, false, false, false>`（`Checked=false` 零边界检查、`Reverse=false` 省去每次 `std::reverse`）：对所有真实文档（$`\le 16`$ MiB）一次整段精确解码，彻底与推理保持一致（$`\le 64`$ KiB 走 `best_node` O(1) 直取回溯，超长文档自动切换 1 字节 `best_len` 保护内存）；极端超长单段由 `prev_tail` 无缝拼接首尾相邻对。`ids` 按逆序产出，故正序相邻对直接为 `(ids[j], ids[j - 1])`。
- **同步计数与零开销清幽灵**：同一循环内累加每线程稠密词频 `thr_tok[tid][id]` 与相邻对计数。由于频次归零的多字节幽灵词在本轮所有相邻对中必然未出现，扫描结束后直接从 `keep` 移除并记入 `tried_set`（不再重复添加），无需为了去幽灵再重解一遍语料。
- **6 态 UTF-8 合并门控（`utf8_piece_kind` / `utf8_merge_ok`）**：每轮建 Trie 时将词片字节长度与 3 位 UTF-8 状态打包进单数组 `pmeta[id] = (plen << 3) | ukind`（`ukind`：`0=COMPLETE`、`1=CONT`、`2..4=NEED1..3`、`5=INVALID`）；热循环仅需 1 条判断 `(ku == 0 && kv == 0) || (ku >= 2 && ku <= 4 && kv == 1)`，允许合法多字节字符逐轮闭合，同时在源头封杀一切跨字符残字节拼接，避免它们污染哈希表。

### 3. Grow 阶段（计数与分叉）：8 字节紧凑分片哈希与无损并行打分（`PackedPairMap` / `ShardedPackedPairs`）

- **8 字节单字打包槽位**：当词表 $`V < 2^{20}`$ 时，将 `(u << 20) | v`（高 40 位）与 24 位饱和计数（低 24 位，满 `0xFFFFFF` 溢出至极小 `overflow` 表）打包进单个 `uint64_t`。相比常规 16 字节 `(key, count)` 键值槽位，全规模 pair 哈希表内存直接**腰斩**，每条缓存行容纳的槽位翻倍。
- **复用本地表 + 256 分片并行归约**：工作线程跨轮复用 64 字节对齐的 `thr_loc[tid]`（`1 << 18` 槽 = 2 MiB/线程，每轮仅清零避免重复 `malloc`），每 128 次写入检查一次容量并刷入按 64 字节缓存行独立对齐的 256 分片全局表（消除多线程刷写伪共享）。
- **无损鸽巢截断与确定性决胜**：局部聚合 `flush_local` 复用每线程 8B 紧凑缓冲并按线程号错峰轮转加锁；扫描结束后，用 `parallel_for(256, n_workers)` 并行遍历 256 个分片计算 $`\Delta\mathrm{NLL}_{\text{merge}}(u, v) > 0`$ 的候选对并逐片立即释放哈希表内存；单分片超过 `max(3 * need + 512, 4096)` 条时就地 `std::nth_element` 截断（由鸽巢原理，全局前 `3 * need + 512` 必落在各分片前 `3 * need + 512` 内，100% 无损），彻底消除大语料下千万级候选排序的内存尖峰。全流程整数累加交换结合、排序严格按 `(gain, cnt, str_u, str_v)` 决胜，**1 线程、32 线程、64 线程与 RAM / `pread` / 流式三种存储模式严格逐位一致**。
- **沿途顺路分叉导出（单多档严格逐位一致）**：当本轮扫描前的词表尺寸 `V` 首次满足 $`V \ge \lceil 1.5 K_i \rceil`$ 时，主线在本轮已免费拿到该词表的全语料 Viterbi 频次；待 256 分片哈希表释放完毕后，直接拷贝存活词表快照（剔除零频幽灵与极少数未闭合 UTF-8 过渡前缀并回退字节计数）送入 Prune 阶段（1 阶走 `unigram_prune`，高阶走 `anygram_prune`）导出目标 $`K_i`$，随后主线继续向上生长至最大档。由于多档与单档在每个 $`K_i`$ 处经历完全相同的几何生长节点与频次，**多档导出的每一档均与各自独立单训 100% 逐位一致且零额外语料扫描**（1 阶与高阶模式均满足）。

### 4. Prune 阶段：末尾同步与对称双剪枝引擎（`unigram_prune` / `anygram_prune`，`_core.cpp`）

退出生长循环后，若最新一轮新增了词片，则执行一轮不计相邻对的 `Final Sync` 刷新 Viterbi 频次，随后提前释放生长态缓冲（`release_grow_state`），并按 `order` 分派至对称的两个剪枝引擎（全阶均在 `export_from` 完成编码与剪枝后统一经 `release_caches` 释放语料缓存）：

- **1 阶文档级 LOO 剪枝引擎（`unigram_prune`）**：同时服务于 `Trainer(order=1)` 与外部词频去死词（`Tokenizer(pieces, drop_dead=True)`，传 `max_vocab_sizes=None` 时不设缩表上限）。`Trainer(order=1)` 在进剪枝前经共享三轨扫描器 `scan_corpus` 单遍同步统计精确词频、`df1`（$`c_d = 1`$ 文档数）与按词 ID 低 8 位分片的 `ShardedPackedPairs` 直方图（$`c_d \ge 2`$ 的 $`(w, c_d)`$ 分布，256 分片并行直写单个 `phi_acc` 数组，零二维归约内存），在同一次切分下严格自洽地算出每词精确的文档级 LOO 修正量 $`\delta\Phi(w) = \min(0,\, \Phi_{\text{LOO}}(w) - f_0 \ln f_0)`$（定点整数 `q1e6` 累加保证跨线程严格逐位一致，零外部依赖，且无新旧切分错位）；剪枝阶段复用单个 `DoubleArrayTrie` 实例原地更新得分，交替执行 `drop_dead` 与 `deletion_costs`（用 `f * ln(f) + delta_phi` 精确结合文档级 LOO 与全局重归一化，同时产出 token 增量 $`\delta_i = (k_i - 1) c_i`$），经统一 KKT 求解器 `solve_prune` + 现成 Trie 嵌套裂变上界 `eval_nested_inc` 完成纯词表、纯压缩率或双约束剪枝。
- **高阶 LOO 微扰引擎（`anygram_prune`，`order >= 2` / `'inf'`）**：通过 `trainer.py` 的 `_build_anygram_config()` 经 `ctypes` 获取 `any-gram>=0.1.3` 共享库的 `ag_fit_trainer`、`ag_score_delete_words`、`ag_score_loo`、`ag_free` 四个 C 函数指针传入 C++（零编译耦合、零 Python 循环开销，`order=1` 不导入 `any-gram`）。退出生长阶段前通过 `release_grow_state` 提前释放生长态缓冲压低峰值内存，随后以**统一 2 轮等分闭环**执行：① `encode_stream` 用当前候选词表对全语料做文档级精确 Viterbi 编码产出连续 `(tokens, lens)`（RAM / `pread` / 流式三轨统一按批写入 `FlatBatch` 并行合并释放）；② 复用同一 `DoubleArrayTrie` 原地刷新词频得分并保留终结节点索引 `word_node`，并行调用 `alt_viterbi_split` 为所有多字节候选词求 1 阶最优替代切分（支持任意 $`k \ge 2`$ 变长拆分）；③ 释放 GIL 调用 `ag_fit_trainer` 与 `ag_score_delete_words(..., loo=1.0)` 一次算出全部候选词的左右微扰增益，按剩余轮数 $`m = 2 - r`$ 等分目标 $`(D_r, B_r)`$ 调用唯一 KKT 求解器 `solve_prune` + 嵌套裂变保守上界 `eval_nested_inc`（`min_compression=None` 严格等价于 $`B_{\text{tok}} = +\infty`$，自动清光所有 $`\Delta_i < 0`$ 有害词），最后刷新词频并经 `unigram_prune` 完成不动点去死词与缓存释放。
- **全阶统一纯压缩率拐点探测与结构上限**：Round 0 累加 `byte_cnt` 免费获得精确总字节数 $`B`$，Grow 阶段每轮汇总全语料 Viterbi 词频即得实时压缩率 $`C_{\text{cur}} = B / T`$。对未设 `max_vocab_size` 的纯 `min_compression` 档位，在满足 $`C_{\text{cur}} \ge C`$ 且释放 `pair_table` 后，全阶统一于每轮监测当前词表的文档级留一目标 $`\mathrm{NLL}_{n,\text{LOO}}`$（1 阶复用 `encode_stream` + $`\Phi_{\text{LOO}}`$，高阶调用 `ag_score_loo`），各档独立记录 `tier_prev_loo[i]` 以保证单/多档导出严格逐位一致；首次检测到目标恶化后再多生长 2 轮（相对最优点总计 $`1.5^3`$ 余量）进入 2 轮等分 KKT 剪枝（若直至无正收益合并对或触及 8 字节打包哈希上限 $`2^{20} - 1`$ 仍未恶化，则在该上限处直接剪枝）。

---

## 三、Python 外围管线（`tokenizer.py` / `pipeline.py` / `converters.py`）

`Tokenizer`（`tokenizer.py`）继承自 `_core.CoreTokenizer`。当不传入额外参数且无 `post_processor` 时，`encode` / `encode_batch` 直接调用 C++ 方法，仅有一次布尔判断的开销；启用高级特性时由 `_Options.pop_from` 统一提取 Python 侧参数，右截断场景由 `_early_truncate_length` 让 C++ 提前截断以减少无效计算，随后单条与批量均经由 `_apply_pipeline` 和 `_Encoded` 完成拼装、截断与填充：

| 组件 | 位置 | 实现要点 |
| :--- | :--- | :--- |
| `_Options` / `_pack_output` | `tokenizer.py` | 数据类统一吸收截断、填充、张量等 12 个选项；`_pack_output` 统一输出 tuple / dict / NumPy / PyTorch |
| Offset Mapping | `tokenizer.py` / `_core.cpp` | C++ 记录字节区间；纯 `return_offsets=True` 且 NFC 未改文本时由 C++ `to_char_offsets` 原地换算字符下标（32 线程提速 2.7×），NFC 改变文本时 C++ 返回 `NotImplemented` 回退 `_align_nfc_chars` 对齐原串，其余场景经 `_byte_offsets_to_char_offsets` 向量化映射 |
| `AddedToken` / `add_tokens` / `add_special_tokens` | `pipeline.py` / `tokenizer.py` | 统一入口支持列表自动分配 ID 或字典指定 ID；`atomic × special` 正交控制匹配与解码行为 |
| `_Encoded` / `TemplateProcessor` | `pipeline.py` | `_Encoded` 仅封装随管线变化的 `ids`、`type_ids`、`offsets`（支持切片与 `padded`），`attention_mask` 在输出边界按需生成；`TemplateProcessor` 预编译模板步骤并拼装双句 |
| `FIMProcessor` / `IncrementalDecoder` | `pipeline.py` | 支持 PSM/SPM 代码填充；流式解码调用 C++ `utf8_valid_prefix_len`（仅检查末尾至多 3 字节）缓存残余 UTF-8 字节 |
| `apply_chat_template` | `tokenizer.py` | 支持 Jinja2 沙箱渲染或 Python callable；字符串模板按内容缓存编译结果（最多 32 个），每次独立渲染消息与参数，不缓存输出、不影响 pickle，Jinja2 仍按需导入；内置原生 AST 扩展 `GenerationExtension`，无需正则替换或哨兵字符串即可解析 `{% generation %}`，结合流式渲染字符区间与 `_Encoded.offsets` 一次生成 `assistant_masks` |
| `Trainer` 预留特殊符号 | `trainer.py` | `special_tokens` 固定占用 `3..3+K-1` 槽位，剪枝预算自动扣除 `K`，保证总词表不超过 `max_vocab_size` 且跨尺寸 ID 稳定；`train()` 直接返回已注册好的 `Tokenizer` |
| 生态导出 | `converters.py` | `to_sentencepiece`；`to_hf_tokenizer` 通过 GPT-2 字节到 Unicode 映射 + 无正则 `ByteLevel` 实现无损 HF Unigram 导出（整段逐 token 一致）；`to_transformers` 包装为 `PreTrainedTokenizerFast` |
