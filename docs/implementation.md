[中文|[English](implementation_en.md)]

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
│   └── _core.cpp          # C++17 核心引擎（双数组 Trie、Flat Hash、BNLM、多线程流水线、二进制 mmap）
├── setup.py               # 构建 C++ 扩展（仅需 C++17 编译器，无 Cython / pyahocorasick）
└── pyproject.toml         # PEP 517 构建配置
```

运行时唯一的第三方依赖是 `numpy`；所有计算密集型路径（含训练阶段进度日志 `Progress`）均在 `_core.cpp` 中完成，Python 层只负责参数校验、调度与外围功能。

---

## 一、分词引擎实现

### 1. 双数组 Trie（`DoubleArrayTrie`，`_core.cpp`）

Unigram Viterbi 需要在每个起点快速枚举所有词表前缀匹配。我们采用基于异或寻址的**双数组 Trie**（而非旧的 AC 自动机）：

- **核心数组**：
  - `base[node]`：节点 `node` 的子节点寻址偏移；
  - `check[next]`：记录 `next` 的父节点编号，未使用槽位为 `-1`；
  - `val[node]`：`TrieVal { double score; int32_t id; uint32_t len; }`（16 字节），非终结节点的 `id = -1`。
- **单步转移（`trie.step<Checked>(node, byte)`）**：`next = base[node] ^ byte`，若 `check[next] == node` 则转移成功。由于异或只翻转低 8 位，`next <= (max_base | 0xFF)` 恒成立。自有 Trie 在构建时保证 `(max_base | 0xFF) < size`；加载 mmap 模型时由 `build_accelerators()` 扫描实际最大非负 `base` 做同一判定，满足即走 `Checked=false` 的零边界检查快路径，否则（如人为构造的极端/损坏模型）自动回退到 `Checked=true` 的带边界检查安全路径，兼顾性能与内存安全。
- **紧凑构建算法（`build`）**：接收无序的 `(piece, TrieVal)` 列表，内部按 `(piece, id)` 排序去重后用显式栈做 DFS。分配偏移时从**全局最低空闲槽位 `first_free`** 开始搜索（`pos` 与 `pos ^ delta` 必落在同一 256 槽块内，可充分回填前序空洞），并在末尾按 `keep = (max_base | 0xFF) + 1` 裁掉冗余空槽。80k 与 240k 词表的 Trie 槽位数分别减少约 50% 与 37%，`.bpk` 文件体积相应缩小约 30%，同时降低训练重切分时的内存占用。训练剪枝期同样直接复用 `DoubleArrayTrie`：每次剪枝只调用一次上述 `build()` 构建拓扑，并用局部 `id_node` 记录词片 ID 到节点的映射；后续词表均为其子集，仅停用旧终结节点、重编号幸存 ID 并更新 `max_len` 与根缓存，词频变化时以 $`O(|V|)`$ 原地刷新 `fwd_score` 与根分数。保留的无效分支不会被命中，解码结果与重新构建的 Trie 一致。
- **L1 根节点直连表与前向分数表**：`alignas(32) RootEntry root[256]`（32 字节 2 的幂对齐，移位即可寻址）缓存首字节对应的 `score / node / id / base / has_long`；`fwd_score[size]`（8 字节 `double`，非终结节点为 `NEG_INF`）替代前向扫描中对 16 字节 `TrieVal` 的读取，减半取值带宽。二者均在 `init_root()` 中一次性构建，编码期只读无锁。
- **双模式存储**：`base_vec/check_vec/val_vec` 用于自有内存；`set_view()` 可将指针直接绑定到二进制缓冲区或 `mmap` 区域，实现零拷贝加载。

### 2. 前向 Viterbi 与完美采样（`unigram_decode<Sample>`，`_core.cpp`）

#### 2.1 为什么按起点前向 DP

旧的 AC 自动机按终点 $`e`$ 扫描，再沿失败链枚举所有后缀匹配，每次命中都要构造 Python 元组并装箱浮点数。改为按起点 $`s = 0 \dots n-1`$ 前向走 Trie 后：

- 每条候选边 $`(s, e)`$ 恰好被访问一次，全程在 C++ 数组上操作，零 Python 对象分配。
- **主/尾分区扫描**：以 `safe_end = max(0, n - max_len + 1)` 将起点分为主区间与末尾边界区间。主区间内 `s + max_len <= n` 恒成立，直接使用 `limit = text + s + max_len`，消去每个字节上的 `std::min` 钳位与 `s + 1 >= n` 分支；末尾至多 `max_len - 1` 个字节以 `text + n` 为上界。
- **首跳剥离与短路**：先从 `root[text[s]]` 松弛单字节词；若 `!has_long` 直接跳过 Trie。需要深入时用 `root` 内嵌的 `base` 直接计算第二字节的目标槽位，省去首跳的 `base[node]` 访存，后续节点沿 `base/check + fwd_score` 推进。
- **平局顺序一致性**：对于固定终点 $`e`$，起点 $`s`$ 从小到大访问，意味着 token 长度从长到短访问。配合严格大于 `if (sc > scores[e])` 更新，等概率平局时保留最长 token，与旧版 AC 自动机逐比特一致。
- **编译期双模式**：Viterbi 与完美采样共用同一个模板函数 `unigram_decode<Sample>`，通过 `if constexpr` 在编译期消除分支，零运行时开销。
- **Python 边界缓存**：`get_py_id` 按 ID 惰性缓存 `PyLong` 对象（仅用 `Py_INCREF` 兼容 Python 3.8+），单条编码复用 `thread_local` 的 `Ids/Offsets/Segmentation` 缓冲区，消除重复堆分配。

#### 2.2 环形分数缓冲与 1 字节回溯

分词暂存区 `Segmentation` 利用“终点 $`e`$ 最远只到 $`s + M`$”的有限视野性质，将前向 DP 分数数组压缩为 $`M + 1`$ 大小的**环形缓冲 `ring`**（按 2 的幂对齐，默认 64 个 `double` 仅 512 字节，常驻 L1 缓存）：每步读出 `ring[s & mask]` 后立即置为 `NEG_INF` 供下一轮复用，无需按文本长度分配和清零分数数组。回溯指针按词表最大长度自动选择：
- 当 $`M \le 255`$ 时，仅记录 **1 字节的 `best_len[e]`**（最优词长度），前向写带宽降为 1/4；回溯时由 $`s = e - \text{best\_len}[e]`$ 回退，并沿原文 `text[s:e]` 走已知必存在的 Trie 路径直接取 token ID（单字节直接读 `root`）；
- 当 $`M > 255`$（如手工构造的超长词表）时，自动回退为 4 字节的 `best_node[e]`（Trie 节点编号）。

逆序 token 直接追加到输出向量末尾，再用 `std::reverse` 原地翻转新增区间（纯指针交换，无中间暂存数组与二次拷贝）：

```cpp
size_t old_size = out.size();
for (int32_t e = end_pos; e > 0;) {
    int32_t s = e - best_len[e];          // 1 字节长度回退（M > 255 时读 best_node）
    // 单字节读 root[text[s]].id；多字节沿 text[s:e] 走 Trie 取 val[node].id
    out.push_back(id);
    if constexpr (WithOffsets) offsets->emplace_back(base + s, base + e);
    e = s;
}
std::reverse(out.begin() + old_size, out.end());
```

这消除了旧版 `text = text[:s]` 的 $`\mathcal{O}(l^2)`$ 字节拷贝，也无需再拿 bytes 去查 Python dict。调用 `tokenize()` 时，直接返回按 ID 缓存的 `PyBytes` 对象（`get_py_piece`），避免重复创建 bytes。

#### 2.3 完美采样与随机数

当 `alpha >= 0` 时进入 `unigram_decode<true>`，维护对数配分函数 `logsumexp` 并按 $`\exp(x - \mathrm{lse})`$ 做水塘采样。随机数生成器使用 `SplitMix64`（`_core.cpp`）：未设种子时以高精度时钟初始化并逐次推进；调用 `set_seed(k)` 后序列可复现。批量编码时按文档下标派生独立子种子（`derive_seed`），保证结果与线程调度无关。

### 3. 文本预处理与特殊 Token（`TokenizerCore::encode_text`，`_core.cpp`）

- **NFC 快路径（RAII 结构 `Utf8Text`）**：纯 ASCII 字符串跳过 NFC，直接读取 CPython 内部缓冲区；非 ASCII 调用缓存的 `unicodedata.normalize` C 函数，并复用 `PyUnicode` 缓存的 UTF-8 表示。`Utf8Text` 始终持有缓冲区所属对象的强引用，保证生成器产出的临时 ASCII / bytes 在批量解码结束前不会释放，析构时再归还引用，无需复制文本。
- **整段解码与 1 GB 安全上限（`segment_range`）**：换行符视为普通字节，对特殊符号之间的整段纯文本一次性调用 `decode_chunk`（确定性与完美采样均为全长精确解）；仅当单段超过 1 GB（`kMaxSegmentBytes`）时，才沿最优路径回退 `max_len` 分块推进，防止 `int32_t` 索引溢出并锁死极端输入下的回溯内存。
- **正交双属性 Added Token（`set_added_tokens` / `find_special`）**：不同于 SentencePiece 的单一枚举或 HF 的双 API，BytePiece 将额外符号解构为两个正交开关——`atomic`（是否在原文中原子匹配）与 `special`（解码时是否跳过）：
  - `atomic=True, special=True`：Chat/FIM 控制符（原子匹配，解码跳过）；
  - `atomic=True, special=False`：领域原子词（原子匹配，解码保留）；
  - `atomic=False, special=True`：纯结构控制符（不进匹配 Trie，零开销且无法被文本注入，仅按 ID 程序插入）。
  只有 `atomic=True` 的符号进入 `special_trie` 并标记 `special_first_byte[256]`，因此未注册原子符号时没有任何额外开销。当所有原子符号共享同一首字节（如 `<s>`、`<|im_start|>` 均为 `<`，即 `special_first_count == 1`）时，预扫描直接调用标准库 `memchr`（底层为 SIMD 实现）跳跃到候选位置，消除逐字节函数调用开销。注册时在 C++ 层前置校验 ID 冲突（禁止覆写普通词片、禁止占用非同名内置 `0/1/2`、禁止多符号共享 ID），校验失败不改变现有状态。`allowed_special` / `disallowed_special` 掩码通过 `added_str2idx` 哈希表按符号名下标索引；黑名单命中时通过 `EncodeError` 回传具体符号 ID 与字节偏移，批量编码记录最小失败下标，报错信息可直接定位到语料行。
- **批量调度与解码快路径**：`encode_batch` / `encode_batch_flat` 复用 `thread_local` 结果向量容量，并在派生工作线程前取出裸指针按值捕获（避免 `thread_local` 变量在 lambda 中解析为子线程自身实例）；实际线程数按总字节数 `min(want_threads, total_bytes / 16384 + 1)` 自适应收敛，小批量不产生空转线程开销。`decode` 使用 `PySequence_Fast` 直读列表/元组底层指针（仍兼容任意可迭代对象），配合 `reserve` 一次分配拼接，省去逐 token 创建迭代器与临时 `PyLong` 的开销。

### 4. 二进制格式、惰性构建与 mmap

- **二进制布局（`BinHeader` / `BinReader`）**：魔数 `BPC20002` + 64 字节定长头部，后接 8 字节对齐的词表长度表、`is_str` 标记、`float64` 对数得分表、`uint64_t` 原始频数表（无频数记 `0`）、字符串 blob、Added Token 元数据（`BinSpecMeta` 利用原有的保留字节存储 `kFlagAtomic / kFlagSpecial`，`flags=0` 自动回退为旧版默认双开）以及完整的双数组 Trie 内存镜像。含频数表的布局版本号为 `3`；读取端同时接受旧版 `version = 2`（频数默认补 `0`），保证 `JSON ↔ BPK` 频数与得分严格无损互转。
- **毫秒级加载（`load_binary`）**：通过 `mmap` 映射文件后，Trie 指针直接指向映射页（页对齐保证所有 8 字节对齐段的内存访问安全）。词表仅记录轻量的 `PieceSlot { const char* ptr; uint32_t len; bool is_str; }`；`PyBytes`/`PyUnicode` 对象（`get_py_piece`）和反查哈希表（`ensure_piece2id`）全部**惰性构建**，因此 `encode` 场景下 24 万词表加载仅需约 1 毫秒。
- **Pickle 支持（`tokenizer.py` 的 `__reduce__` / `__setstate__`）**：`Tokenizer.__init__` 原生接受二进制缓冲区，直接以 `to_bytes()` 作为构造参数完成跨进程序列化，无需重新建 Trie。

---

## 二、训练引擎实现

训练入口在 `bytepiece/trainer.py` 的 `Trainer.train()`。整个训练管线在 C++ 侧收敛为**单个无状态函数 `_core.train(texts, max_vocab_sizes, ...)`**（`_core.cpp` 的 `py_train`），与外部词频去冗用的 `_core.prune`（由 `Tokenizer(..., prune=True)` 调用）对称；Python 侧只负责参数校验，并将返回的 `(piece, count)` 列表经 `_assign_ids` 与预留特殊符号合并 ID 后，直接构建并返回 `Tokenizer`（单尺寸返回 `Tokenizer`，多尺寸返回 `list[Tokenizer]`），全程无中间 JSON / base64 序列化。`verbose=True`（默认）时由 C++ RAII 结构 `Progress` 向 `stderr` 输出轻量阶段日志：语料扫描每批刷队列时检查一次计时，扫描与 `Coarse Prune` / `Fine Prune` 剪枝由 `ready()` 统一按 30 秒节流打印长阶段进度，阶段结束时 RAII 析构打印 `done` 汇总（扫描含 docs/MB/MB/s，剪枝含产出词片数）；`verbose=False` 完全静默、零计时开销。

所有阶段调度与内存生命周期都由 C++ 局部作用域（RAII）精确管理，不存在跨调用的中间状态或顺序约束。`direction` 取值为 `0='l2r'`、`1='r2l'`、`2='bi-am'`、`3='bi-gm'`。核心收集函数 `collect()` 按模式分两条路径：
- **单向（L2R / R2L）**：在局部作用域内创建 `ShardedPieceCounter` 跑一遍 `bnlm_pass`，返回 `counter.extract()` 时立即析构计数器（`extract()` 预分配输出并逐分片释放底层数组与 Arena，压低峰值内存）；
- **双向（BI-AM / BI-GM）**：依次调用 `coarse_pass(false)` 与 `coarse_pass(true)`——每个方向独立跑一遍 `bnlm_pass` 后，立即释放原始计数器 Arena 并调 `cpp_prune(..., &coarse)` 粗筛+去冗至 $`4K_{\max}`$，**全程不驻留正反并集的原始噪声池**；随后由 `fuse_coarse_pools(fwd, bwd, geometric)` 将两份收敛词表按字典序线性合并（`bi-am` 求和、`bi-gm` 取 $`\lfloor\sqrt{(C_L+1)(C_R+1)}-1\rfloor`$）。反向发射查表经 `reverse_ngram_key`（`bswap64` 右移后直接拼回长度头，省去冗余高位掩码）映射到共享正向子串表。（注：粗剪枝阶段受内存带宽限制，且单趟融合扫描或双方向并行粗剪都会导致两份原始候选池同时驻留、使大语料峰值内存近乎翻倍，因此刻意保持逐方向顺序执行。）

整体流程：
1. **第 1 遍（N-gram 统计）**：创建 `ShardedNGramModel model(ord, direction)`，经 `feed_texts_pipeline` 统计共享子串频次表，随后释放 GIL 执行 `model.prune`；
2. **初版预分词与边界校准**（默认 `boundary_calibration=True`）：调用 `collect()` 获取初版候选，释放 GIL 调 `cpp_prune` 剪出 `max(sizes)`（保底覆盖 3 个元符号 + 256 单字节）的共享初版词表 $`V_0`$；随后在 $`V_0`$ 上按方向分别调用 `model.calibrate_boundaries<false>(ref)` / `calibrate_boundaries<true>(ref)`，并置 `has_boundaries = true`；
3. **校准预分词与统一剪枝**：再次调用 `collect()` 以校准后的边界权重重切语料；离开外层作用域时 `model` 析构，最后由 `run_prune` 释放 GIL 执行多尺寸统一二分渐进剪枝并返回结果。

若传入 `boundary_calibration=False`，则跳过第 2 步直接执行一次 `collect()` 并剪枝（单向两遍、双向三遍）。默认 `direction='l2r'` 的训练结果与 `0.9.2` 严格逐位一致。

### 1. 流式多线程流水线（`feed_texts_pipeline`，`_core.cpp`）

旧版采用多进程 + Queue 序列化巨大 Python dict，内存随进程数成倍膨胀。新版采用**单生产者-多消费者线程模型**：

- **主线程（持有 GIL）**：从 Python 迭代器读取文本并执行 NFC；`isolate_digits=False` 时整篇直接入批，`True` 时由 `split_training_chunks` 按 Unicode 十进制数字（`Py_UNICODE_ISDECIMAL`）在 UTF-8 字节流上切出独立数字块。批次满 `batch_size` 条或累计满 4 MB（`kBatchBytes`）即推入有界阻塞队列 `BatchQueue`，防止大文档语料导致队列内存膨胀。
- **工作线程（无 GIL）**：从队列取出批次并行计算。主线程在队列等待时释放 GIL，实现 Python IO/JSON 解析与 C++ 计算的完全重叠，同时有界队列保证语料不会全部堆入内存。

### 2. 紧凑 N-gram 哈希表（`FlatU64Map` 与 `ShardedNGramModel`，`_core.cpp`）

- **键压缩（`pack_ngram`）**：对于 $`1 \le n \le 7`$ 阶 N-gram，将长度放入高 8 位、字节序放入低 $`8n`$ 位，打包为单个 `uint64_t`：`key = (len << 56) | payload`。键永远非零，可用 `0` 作为空槽标记。
- **开放寻址**：泛型模板 `FlatMap<Entry>` 统一实现线性探测与扩容（负载因子 0.7），N-gram 表（`U64Entry`，16 字节单缓存行槽位）与候选词表（`StrEntry`）共用同一套内核，热路径全部内联。默认 `order=6` 通过模板参数 `count_ngrams_chunk<6>` 在编译期完全展开内层循环。
- **本地缓冲 + 256 分片全局表（`ShardedTable<Map>`）**：每个线程持有固定大小（$`2^{17}`$ 槽）的本地表，每 256 字节预检一次容量，热循环内使用无分支 `add_fast`。刷出时由通用模板 `ShardedTable<Map>::flush_local` 按 `Map::shard_of(entry)` 聚合后逐分片加锁合并（N-gram 表与候选词表共用同一套分片逻辑），每次刷出最多 256 次锁。
- **自适应频次阈值（`auto_min_count`）**：当 `Trainer(min_count='auto')`（向 `_core.train` 传入 `min_count=0`）时，第 1 遍统计结束后直接利用已有的 `model.total_bytes`（$`N_0`$）与最大目标词数 $`K_{\max}`$ 按 $`\mathrm{round}(\max(2, \sqrt{N_0 / K_{\max}}))`$ 计算 BNLM 的 N-gram 阈值（推导见 [algorithm.md](algorithm.md) 3.3 节），无需额外扫描语料。
- **原地剪枝与正/反条件概率（`ShardedNGramModel::prune`）**：并行过滤低于 `min_count` 的项并原地改写为 `log(count)`；随后按阶数 $`n \to 1`$ 降序，正向发射减去**前缀键** `pack_ngram(k >> 8, len - 1)` 的 `log(count)`，反向发射减去**后缀键** `pack_ngram(k & mask, len - 1)` 的 `log(count)`，无锁并行且避免读写冲突。单向模式（`l2r` / `r2l`）以 `double` 存储对应方向对数概率；双向模式（`bi-am` / `bi-gm`，即 `direction >= 2`）将 `{float(log_p_fwd), float(log_p_bwd)}` 打包进同一个 `uint64_t` 槽位，**零额外哈希表内存**。
- **对称边界概率校准（`ShardedNGramModel::calibrate_boundaries<Backward>`）**：直接在共享初版词表 $`V_0`$ 上解析统计，无需再扫语料。边界状态按方向索引：`boundary[2][8]`（`0` 为正向 EOW 表、`1` 为反向 BOW 表）、`prior[2][2]` 与 `bow1[2][256]`（校准后的扫描首字节对数得分）：
  - **双表并行计数**：每个线程持有两个 $`2^{14}`$ 槽的本地表 `tot`（扫描前缀经过频次）与 `end`（词结束频次），达到阈值或结束时经 `flush_local` 刷入全局 256 分片表。正向从左往右读词、反向从右往左读词（`s[Backward ? slen - 1 - i : i]`），统一用滚动窗口 `w = (w << 8) | byte` 生成键 `pack_ngram(w, min(order, i + 1))`——因此反向表键天然就是扫描序后缀，与反向 DP 的滚动上下文键 `(w >> 8, j + 1)` **直接对齐，无需反转字符串**；
  - **首字节分布（`bow1`）**：取出 `table` 中的无条件单字节对数概率 $`\ln p(b)`$ 作为 Dirichlet 先验，将扫描首字节（正向为词首、反向为词尾）得分写为 `bow1[d][b] = log((N_first(b) + 256 * p(b)) / (n_tok + 256))`；`has_boundaries` 开启后，`lookup<Backward>` 对 1-gram 直接返回 `bow1[d][b]`，不再原地改写 `table`；
  - **按阶无锁递推与回退查询**：先由 $`q_0 = \mathrm{clamp}(n_{\mathrm{tok}} / n_{\mathrm{byte}}, 10^{-4}, 0.9999)`$ 算出兜底先验 `prior[d]`；再按 `len = 1..order` 升序构建 `boundary[d][len]`，写第 `len` 阶时只读已定稿的 `1..len-1` 阶表取后缀停止率 `q_suf = -expm1(lookup_boundary<Backward>(..., len-1).cont)`，计算 $`(N_{\mathrm{end}}(h) + q_{\mathrm{suf}}) / (N_{\mathrm{tot}}(h) + 1)`$。`pack_boundary` 将 `log(q)` 与 `log1p(-q)` 转为两个 `float` 打包进单个 `uint64_t` 槽位；查询沿 `len -> 1` 回退，全部未命中时返回 `prior[d]`。

### 3. 寄存器级 BNLM Viterbi（`bnlm_count_chunk`，`_core.cpp`）

数学上的 $`n \times n`$ 转移矩阵每行只有两个非 $`-\infty`$ 元素，因此无需矩阵运算，直接化简为固定长度的寄存器递推。经典模式与校准模式**共用同一套内层循环**，仅通过 `has_boundaries` 决定转移权重：

```cpp
for (int j = 0; j < ord; ++j) {
    if (prev[j] == NEG_INF) continue;  // 死状态跳过哈希查表
    const auto [le, lc] = model.has_boundaries ? model.lookup_boundary<Backward>(ctx, j + 1) : BoundaryScore{0.0, 0.0};
    cont[j] = prev[j] + lc;            // 延续分（经典模式 lc = 0）
    best_cut = max(best_cut, prev[j] + le);  // 切刀分（经典模式 le = 0，即 T_{u,v} = 0）
}
curr[0] = best_cut + nodes[0];  // 开始新词
for (int j = 1; j < ord; ++j)   // 延续当前词；j == ord - 1 时取 max(cont[j-1], cont[j]) 饱和
    curr[j] = cont[j - 1] + nodes[j];
```

其中 `ctx = w >> 8` 是扫描方向上位置 `i` 之前最近 `j + 1` 个字节，与建表时的上下文键完全一致；1-gram 发射 `nodes[0]` 统一读 `model.lookup<Backward>(pack_ngram(w, 1))`，校准后自动返回对应方向的首字节得分 `bow1`。回溯指针 `routes` 与 8 KB 汇聚滑窗逻辑在正反两个方向完全复用：
- **零拷贝反向视图（`bnlm_count_chunk<true>`）**：通过 `byte_at(idx) = text[n - 1 - idx]` 从右往左读字节；切出的扫描区间 `[s, e)` 直接映射为原文连续切片 `text[n - pos - e .. n - pos - s)` 写入候选表，无需反转任何字节串；
- **发射键翻转（`reverse_ngram_key`）**：反向滚动窗口经 `bswap64` 字节翻转并右移去掉原长度字节后重新 `pack_ngram`，即可查回正向子串频次表，已验证与“反转语料跑正向再反转词片”在所有阶数与校准模式下严格逐位一致；
- **反向 `ensure_unicode`**：在原文中禁止切在 UTF-8 后续字节之前，等价于反向扫描在 `byte_at(pos + i - 1)`（原文右侧相邻字节）为后续字节时禁止开新词，保证多字节词片边界与正向同样合法。

上下文键通过滚动窗口 `w = (w << 8) | byte` 逐字节生成。自 v0.8.1 引入有限惩罚分 `-1000.0`（v0.8.2 起由 `model.lookup` 统一返回 `MISSING_NGRAM_PENALTY`），配合 `ensure_unicode` 的后续字节开新词禁令，保证 DP 永不因低频字断流且不切碎字符（`ensure_unicode=False` 下结果与 $`-\infty`$ 等价）。切分出的候选词存入带内存块分配器（Arena）的 `FlatStrMap`，避免逐个 `malloc` 字符串。自 v0.8.2 起采用 **8 KB 状态汇聚滑窗**（将 `routes` 回溯表锁死在约 48 KB/线程）：非末窗将 `ord` 个状态沿 `routes` 同步回推，直至全部汇聚到同一 `(k, state)` 再退回词首（`state == 0`），仅提交已定型前缀；若未汇聚或回退至窗口起点仍未完成一个词（`k == 0`），则将窗口翻倍重算。死状态（`NEG_INF`）的哨兵指针只会使汇聚更保守，不会造成假汇聚。

### 4. 并行候选词剪枝（`cpp_prune` 与 `fuse_coarse_pools`，`_core.cpp`）

整个剪枝共享同一个 `DoubleArrayTrie` 实例以跨轮复用底层缓冲，且每轮只需对“词表内已有的短 piece”做确定性 Viterbi（直接整词解码，与跨行推理规则天然一致）。主流程为单条二分收缩轨迹：先滤除频次 `<2` 与超长词并回流一次；当词数 `> max(256, 4 * max_target)` 时，按频次用 $`O(n)`$ 的 `std::nth_element` 保留前一半（末轮对齐切换点）并回流；首次进入切换点后直接执行完整 `compact` 去冗（不做硬频次截断）——**双向模式下通过可选输出参数 `coarse_out` 在此截断返回单方向粗筛结果**，随后 `fuse_coarse_pools` 对两份已按词片排序的 $`4K_{\max}`$ 词表做双指针线性合并，再交回 `cpp_prune` 走标准细排。细排阶段对每个目标尺寸循环调用 `refine_to(max(target, n / 2))`——由 `deletion_costs` 并行计算精确删除熵损 $`\Delta\mathrm{NLL}`$，用 `nth_element + 半程 sort` 选出前一半（保持确定顺序）并执行 `compact`。

重切分复用 `unigram_decode<false, false>`（计数与顺序无关，跳过翻转）并由 `parallel_for` 分摊频次累加：自重分词去冗时跳过“最优切分即自身”的自命中写入，仅把非平凡拆分累积到线程局部 `FlatU64Map`；仅当被删词数达到 `vocab.size() * n_threads`（每线程更新足够稠密）时才切换为逐线程密集数组并按固定线程序并行归并，避免大词表下数百 MB 的稀疏清零开销（整数加法严格确定）。`compact` 在同一 Trie 结构上回流频次、刷新分数并迭代去冗；每次删除词片后仅停用终结节点与更新幸存 ID。随后 `deletion_costs` 直接复用去冗后的结构，通过 `refresh_unigram` 取得当前分数与总词次，不再重复建表。`deletion_costs`（v0.8.3 起）对每个多字节词运行禁用整词边 $`(0 \to |w|)`$ 的微型 Viterbi DP（`thread_local` 复用得分与回溯缓冲），回溯最优替代切分并合并重复子词重数，用 `log1p` 数值稳定地算出精确熵损；逐轮减半并配合 `compact` 回收频次与消除连带冗余词，既直接最小化 BPB 损失，又避免一次性硬切产生零频空槽位。整个过程与线程数无关，结果严格确定。

---

## 三、Python 外围管线（`tokenizer.py` / `pipeline.py` / `converters.py`）

`Tokenizer`（`tokenizer.py`）继承自 `_core.CoreTokenizer`。当不传入额外参数且无 `post_processor` 时，`encode` / `encode_batch` 直接调用 C++ 方法，仅有一次布尔判断的开销；启用高级特性时由 `_Options.pop_from` 统一提取 Python 侧参数，右截断场景由 `_early_truncate_length` 让 C++ 提前截断以减少无效计算，随后单条与批量均经由 `_apply_pipeline` 和 `_Encoded` 完成拼装、截断与填充：

| 组件 | 位置 | 实现要点 |
| :--- | :--- | :--- |
| `_Options` / `_pack_output` | `tokenizer.py` | 数据类统一吸收截断、填充、张量等 12 个选项；`_pack_output` 统一输出 tuple / dict / NumPy / PyTorch |
| Offset Mapping | `tokenizer.py` | C++ 记录字节区间；`_byte_offsets_to_char_offsets` 用 `cumsum` 向量化映射到字符下标，NFC 改变文本时用 `_align_nfc_chars` 对齐原串 |
| `AddedToken` / `add_tokens` / `add_special_tokens` | `pipeline.py` / `tokenizer.py` | 统一入口支持列表自动分配 ID 或字典指定 ID；`atomic × special` 正交控制匹配与解码行为 |
| `_Encoded` / `TemplateProcessor` | `pipeline.py` | `_Encoded` 仅封装随管线变化的 `ids`、`type_ids`、`offsets`（支持切片与 `padded`），`attention_mask` 在输出边界按需生成；`TemplateProcessor` 预编译模板步骤并拼装双句 |
| `FIMProcessor` / `IncrementalDecoder` | `pipeline.py` | 支持 PSM/SPM 代码填充；流式解码调用 C++ `utf8_valid_prefix_len`（仅检查末尾至多 3 字节）缓存残余 UTF-8 字节 |
| `apply_chat_template` | `tokenizer.py` | 支持 Jinja2 沙箱渲染或 Python callable；字符串模板按内容缓存编译结果（最多 32 个），每次独立渲染消息与参数，不缓存输出、不影响 pickle，Jinja2 仍按需导入；内置原生 AST 扩展 `GenerationExtension`，无需正则替换或哨兵字符串即可解析 `{% generation %}`，结合流式渲染字符区间与 `_Encoded.offsets` 一次生成 `assistant_masks` |
| `Trainer` 预留特殊符号 | `trainer.py` | `special_tokens` 固定占用 `3..3+K-1` 槽位，剪枝预算自动扣除 `K`，保证总词表精确等于 `max_vocab_size` 且跨尺寸 ID 稳定；`train()` 直接返回已注册好的 `Tokenizer` |
| 生态导出 | `converters.py` | `to_sentencepiece`；`to_hf_tokenizer` 通过 GPT-2 字节到 Unicode 映射 + 无正则 `ByteLevel` 实现无损 HF Unigram 导出（整段逐 token 一致）；`to_transformers` 包装为 `PreTrainedTokenizerFast` |
