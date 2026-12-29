[首页](../README.md) · [指南](guide.md) · [原理](algorithm.md) · [实现](implementation.md) · [基准](benchmarks.md) · [模型](../models/README.md) · **日志** · [测试](../tests/README.md) &nbsp;|&nbsp; [English](CHANGELOG_en.md)

# 更新日志

## [1.0.2]

### 高阶剪枝与文档前缀缓存

- `Trainer` 新增布尔参数 `cache`，默认 `True`。`order` 为大于 1 的整数或 `'inf'` 时，删词评分可利用当前文档中已经出现的词频和后缀匹配。指定 `cache=False` 使用 any-gram 0.2.0 的基座。默认的 `order=1` 使用内置一阶评分。
- Grow 按一阶收益选择合并。只指定 `min_compression` 时，高阶停止探针使用指定阶数的基座。`cache` 作用于随后至多两轮的高阶 Prune。最终词表可直接用于现有的分词、采样和导出接口。
- 高阶训练的可选依赖升级为 `any-gram>=0.2.0`，可用 `pip install -U "bytepiece[high-order]"` 安装。复现旧基座实验时使用 BytePiece 1.0.1 与 any-gram 0.1.3。
- [高阶评测脚本](../benchmarks/eval_high_order.py) 在同一份分词结果上给出基座和缓存的 BPB 与拆分增量统计。[性能基准](benchmarks.md#21-高阶语言模型剪枝)分别列出剪枝配置和留出集评分配置。

## [1.0.1] - 2026-12-22

**全面重构 C++/Python 核心架构，细化数字切分控制，并统一训练上限参数。** 1.0.1 对 C++ 引擎与 Python 管线做了系统性的模块化重写，同时将 `isolate_digits` 扩展为半角数字最大连长控制、统一用 `'inf'` 表示无上限，并修复若干训练与批处理边界问题。

### 从 1.0.0 升级

- `isolate_digits` 改为非负整数或 `'inf'`（默认 `0`），不再接受 `True`/`False`，且仅作用于 ASCII 数字 `0`–`9`：
  - `0` 无约束；
  - `1` 将每个 ASCII 数字单独分块；
  - `k >= 2` 将数字与非数字分块，每个数字词片最多 `k` 位；
  - `'inf'` 同样分块，数字词长仅受 `max_piece_length` 限制。
- `max_piece_length` 改为正整数或 `'inf'`（默认 `36`），不再接受 `None`、`math.inf` 或其他浮点数。
- 复用 `Trainer` 时，每次 `train()` 都重新读取并校验 `max_piece_length`、`isolate_digits` 和 `order`。

### 架构重构

- **C++17 核心引擎按九章重组（`bytepiece/_core.cpp`）**：按依赖顺序划分为基础设施、分词、分词器模型、语料遍历、词表生长、约束剪枝、留一评分、训练调度与 CPython 接口九章，将算法逻辑与 Python 绑定彻底解耦：
  - **共享分词与路径规则**：`forward_scores` 与 `traceback` 统一承载确定性 `Viterbi`、完美采样 `SamplePath` 以及剪枝替代切分 `alt_viterbi_split`（仅通过限制最大边长 `n - 1` 复用同一张词图）；`.bpk` 二进制写出与零拷贝加载共用同一份 `BinLayout` 布局计算。
  - **共享语料遍历与生长逻辑**：`CorpusReader::scan` 统一内存 slab、`pread` 溢盘与流式三种存储轨道，`PairRun` 统一第 0 轮字节对与后续轮词片对的不重叠重复计数，`MergeRanking::score` 统一稠密与分片词对评分。
  - **共享约束剪枝与多档调度**：以 `DeletionCost`、`PruneTarget`、`PruneRanking` 和 `solve_prune` 统一一阶与高阶剪枝的代价表示、预算分配与嵌套拆分校验；以 `TrainingTier` 和 `TrainingPlan` 清晰管理多档导出与压缩率生长探针。
- **Python 管线与词表管理统一（`pipeline.py` / `tokenizer.py` / `trainer.py` / `converters.py`）**：
  - 抽出 `_Options`、`_Encoded` 与 `_Pipeline`，单句、句对和批量编码共用同一套行级变换（偏移对齐、模板拼接、截断滑窗、填充掩码与输出打包），`Tokenizer` 精简为清晰的模型接口与原生快路径分发层。
  - 将内置符号、注册符号与普通词片的 ID 分配统一收口至 `_assign_ids` / `_number_pieces` / `_available_ids`；用 `_int_or_inf` 统一 `max_piece_length`、`isolate_digits` 与 `order` 的参数校验；各外部格式导出器共用 `_iter_pieces` 顺序遍历词表。
- **工程组织、原生测试与文档**：评测脚本统一移至 `benchmarks/` 目录；新增原生 C++ 数学对照测试 `tests/test_core.cpp`（逐项检验平局规则、回溯方向、一阶留一分母与逐词项、重复子词删词损失、小词表穷举最优剪枝与多档调度）；重写中英文 `implementation.md` 代码阅读导览，并由 `test_docs.py` 自动核对 `_core.cpp` 目录章节与文档一致性。

### 功能、修复与优化

- **数字切分与训练修复**：`split_training_chunks` 改为按 ASCII `'0'`–`'9'` 切分数字段，并在 Grow 合并时对数字段收紧长度上限至 `min(max_piece_length, isolate_digits)`；修复仅设 `min_compression` 时一阶生长探针的留一分母（扣除当前文档自身 token 数）。
- **批处理性能与正确性**：缓存硬件线程数、直接写入扁平偏移并按输出字节规模分配拷贝线程，`decode_batch` 复用字符串缓冲区并统一 Python 序列与整数缓冲区解码路径；修正未填充批量编码的注意力掩码，以及多线程批量编码报错时保证返回最小下标行错误。

## [1.0.0] - 2026-12-17

**同一个 Unigram 分词器，可以按不同阶数的预测目标训练。** 1.0.0 在 Prune 阶段引入文档级留一法，并支持用最小训练压缩率控制 token 数量。

| 需求 | 写法 |
| :--- | :--- |
| 一阶剪枝，设置词表上限 | `Trainer(max_vocab_size=64000)` |
| 高阶剪枝，设置词表上限 | `Trainer(max_vocab_size=64000, order='inf')` |
| 只设训练压缩率下限 | `Trainer(min_compression=4.0, order='inf')` |

### 从 0.9.x 升级

- 模型无需转换。`order` 现在指剪枝使用的语言模型阶数，高阶训练需要 `any-gram>=0.1.3`。
- `Trainer.train()` 自动分块，移除 `batch_size` 参数。
- `Tokenizer(..., prune=True)` 改为 `Tokenizer(..., drop_dead=True)`。

[使用指南](guide.md) · [训练原理](algorithm.md#3-grow-and-prune) · [实测结果](benchmarks.md#21-高阶语言模型剪枝)

<details>
<summary>算法与训练引擎</summary>

- **新增全阶统一文档级 LOO 剪枝与固定最小压缩率约束（`Trainer(order=..., min_compression=...)`）**：将词表上限 `max_vocab_size`（$`|V| \leq K`$）与训练最小压缩率 `min_compression`（$`B/\text{tok}(V) \geq C`$）统一为同一条纯不等式优化目标 $`\min_V \text{BPB-}n(V)`$，全阶（$`1 \le n \le \infty`$）共用唯一 KKT 一维对偶求解器 `solve_prune` 与现成 Trie 嵌套裂变保守上界 `eval_nested_inc`（零启发式过冲魔数，统一引擎硬件上限 $`2^{20} - 1`$；原理见 [algorithm.md](algorithm.md) 3.4～3.5 节）：
  - **1 阶文档级 LOO 闭式（$`\Phi_{\text{LOO}}`$，零外部依赖）**：在精确全局 1 阶重归一化闭式中引入单遍自洽直方图流式算得的文档级 LOO 修正 $`\delta\Phi(w) = \min(0,\, \Phi_{\text{LOO}}(w) - f_0\ln f_0)`$，自动清掉单文档过拟合词，在 96 MB / 300 MB / 900 MB 上同时刷新 1 阶留出集 `B/Tok` 与 $`\text{BPB-1}`$（900 MB 64k 达 `4.985 B/Tok` / `2.7346 BPB-1`）；
  - **高阶 2 轮等分约束剪枝（可选依赖 `any-gram>=0.1.3`，启动高阶训练时校验版本号与 C 接口）**：复用 1 阶快速 Grow 阶段，2 轮等分闭环经 `any-gram` 文档级 LOO 删词微扰清光有害粘连词；在 300 MB（$`\le 32\text{k}`$）/ 900 MB（$`\le 64\text{k}`$）上分别将混合 $`\text{BPB-}\infty`$ 较 `order=1` 降低 **5.04% / 5.81%**（900 MB 降至 **`1.6082`**，代码分域降至 **`1.1950`** / **-7.43%**），`order=6` 刷新 900 MB $`\text{BPB-6}`$ 最低纪录（**`1.6423`**）；
  - **固定最小压缩率自动定词表与双约束**：仅传 `min_compression=C` 时，全阶统一在跨过 $`B/\text{tok}(V) \geq C`$ 后监测留一目标 $`\mathrm{NLL}_{n,\text{LOO}}`$ 恶化拐点，再多生长 2 轮并经无分支 2 轮等分 KKT 剪枝自动确定最优词表大小 $`V^\ast`$（300 MB $`C=4.0`$ 下 一阶、三阶和无穷阶剪枝各自取得对应阶最低 BPB，无穷阶剪枝的 BPB-6 也略低于六阶剪枝；900 MB `min_compression=4.0, order='inf'` 自动收敛至 **`35,467` 词**，实际训练 `4.048` / 留出集 `3.878 B/Tok`，达 **`1.6472` BPB-6 / `1.6257` BPB-$`\infty`$**，以约一半词表在高阶 `BPB` 上全面领先所有第三方 64k 分词库与 200k `tiktoken`）；与 `max_vocab_size` 同时传入施加双约束（冲突时优先保 $`|V| \leq K`$ 并最大化压缩率）。支持单/多档沿途导出（各档与单训逐位一致），最终产物仍是标准 BytePiece Unigram 模型，推理速度、文件格式与完美采样完全不变。

</details>

<details>
<summary>正确性加固、性能与工程打磨</summary>

- **全面边界修复**：修复 `CoreTokenizer.decode` / `decode_batch` 忽略位置参数的偏移缺陷；`unigram_decode` 跳过不可达死状态并加固超长词表非末窗回退；`encode_stream` 流式模式按单调 `batch_idx` 归并消除线程顺序竞态，并将迭代器异常与临时文件 `pread` 错误严格向上传播；`_core.train` 校验 `anygram_config` 合法性；`Tokenizer` 拒绝将 `bool` 作为合法整数词频；修复无缓存环境下 `tests/test_regression.py` 回退分支残留已移除参数 `min_count` 的问题。
- **无损训练与编解码加速（输出逐位一致）**：① `PackedPairMap` 与 256 分片锁结构体按 64 字节缓存行对齐消除多线程刷写伪共享，线程局部表扩至 2 MiB，1 阶与高阶生长阶段提速 **6%～14.6%**；② `decode` / `decode_batch` 新增一维连续整数缓冲区（NumPy `int32`/`int64`/`uint32`/`uint64`、`array.array`、`memoryview`）零拷贝解码通道，NumPy `int32` 解码提速 **4.2×**（19.7 → **82.0 M tok/s**，单线程批量达 **271.1 MB/s**）；③ 纯 `return_offsets=True` 编码对 NFC 未改文本直接在 C++ 内原地计算字符偏移（非 NFC 自动回退原对齐路径），32 线程批量偏移编码提速 **2.7×**（15.2 → **40.8 MB/s**）；④ 大数组操作系统直管分配器 `BigAlloc`（`mmap` / `VirtualAlloc` + Linux 透明大页，释放即归还内核）消除多线程 `malloc` arena 内存滞留，常规词表下峰值内存下降 **5%～20%**（900 MB 64k `order=1` 由 2.30 GB 降至 1.96 GB，96 MB 50k 由 0.75 GB 降至 0.62 GB）；⑤ `DoubleArrayTrie::build` 引入多孩子独立游标 `multi_free`，消除大词表半满密集区线性扫描退化，50 万词表建 Trie 由 **48.3 秒降至 0.98 秒（提速 49×）**；⑥ `encode_stream` 并行化词频与 $`\Phi_{\text{LOO}}`$ 分片归约，`solve_prune` 在纯压缩率步预过滤有害词子集以加速拉格朗日二分。
- **统一命名与极致工程精简**：统一术语为 **Grow-and-Prune** 与 **`drop_dead`**，内部双剪枝引擎对称命名为 `unigram_prune` / `anygram_prune`（日志统一为 `[Prune (K=..., C>=...)]`）；`encode_stream` 三轨（RAM / `pread` / 流式）统一按批 `FlatBatch` 并行合并释放并提前通过 `release_grow_state` 释放生长态内存；`Utf8Text::init` 在 Python 3.9+ 改用 `PyObject_Vectorcall` 提升非 ASCII 推理吞吐约 3%～4.6%；抽取 `run_threads`、`for_each_spill_batch`、`build_vocab_trie` 与 `finish_export` 消除内部重复模板代码。
- **移除 `Trainer.train()` 的冗余参数 `batch_size` 并统一去死词接口**：内部流水线队列已由 `kBatchDocs = 1000` 与 `kBatchBytes = 4 MiB` 自动控制分块粒度，`train()` 签名精简为 `train(texts, workers=1, verbose=True)`；`Tokenizer` 构造参数 `prune` 统一更名为 `drop_dead`（删除重复的 `_prune_counts` 并收口进 `_build_items`），底层导出同步更名为 `_core.unigram_prune(pieces, max_vocab_sizes=None, ...)`。
- **测试与文档**：新增 `tests/test_high_order.py`（全测试套件扩至 12 套、参数矩阵增至 69 组、全部纳入 ASan+UBSan / LSan / TSan 压测），中英文档同步补齐高阶原理、实现、指南与三档规模基准。

</details>

## [0.9.4] - 2026-12-14

用 Grow-and-Prune 替代 BNLM，移除旧训练参数。

<details>
<summary>完整更新记录</summary>

### 算法与训练引擎（重大升级）
- **正式移除 BNLM，切换为自下向上 Grow-and-Prune 最小熵训练引擎**：彻底删除历史 BNLM 6-gram 哈希表、预切分、边界校准与双向融合代码，回归并工程化局部最小熵合并准则——从 256 个单字节起步，经多轮满核流式单遍 Viterbi 解码与 1 阶合并熵损 $`\Delta\mathrm{NLL}_{\text{merge}}(u, v)`$ 沿无截断 $`1.5\times`$ 几何轨迹生长，在首个满足 $`|V| \ge 1.5 K`$ 的生长节点经精确删除熵损 `cpp_prune` 清理过渡残片并导出目标词表（原理见 [algorithm.md](algorithm.md) 第 3 节）：
  - **单多档严格逐位一致（零额外扫描）**：多档导出（如 `[200k, 150k, 100k, 50k]`）在主线沿途跨过各 $`1.5 K_i`$ 节点时直接复用本轮已算出的精确全语料 Viterbi 频次分叉精剪，不增加任何全语料扫描，且每一档与各自单独训练 100% 逐位一致。
  - **四维全规模全面反超 `0.9.3`**：在 96 MB（50k）/ 300 MB（50k）/ 900 MB（100k）三个规模上，32 线程训练耗时降至 **`3.12s / 6.86s / 24.27s`**（64 线程 900 MB 仅 **`18.65s`**），峰值内存降至 **`0.61 / 1.07 / 2.46 GB`**；混合压缩率 `B/Tok` 跃升至 **`4.864 / 4.925 / 5.550`**（300 MB 与 900 MB 双双反超调优版 `SP-BPE-Raw` 的 `4.904 / 5.544`）；混合 `BPB` 刷新至 **`2.7277 / 2.7074 / 2.5407`**。在 **10 GB** 语料上一次训练导出 `200k / 150k / 100k / 50k` 四档仅需 **`213.9s / 6.19 GB`**（较 `0.9.2` 省 81.6% 内存），四档混合 `B/Tok` 与 `BPB` 分别达 **`6.191 / 5.898 / 5.540 / 4.927`** 与 **`2.4268 / 2.4778 / 2.5554 / 2.7223`**。
  - **推理回溯加速**：`unigram_decode` 对常规长度文本（$`n \le 65536`$）直接通过 `best_node` O(1) 回溯免重走 Trie，单线程/32 线程推理吞吐额外提升 **6%～9%**（超长单文本仍自动切回 1 字节 `best_len` 保护内存）。
  - **6 态 UTF-8 合法前缀合并门控（`ensure_unicode=True`）**：热循环仅需 1 条指令即可允许 2～4 字节字符逐轮合法闭合、同时在源头封杀跨字符残字节拼接，末尾极少数未闭合过渡前缀频次守恒回流至单字节，保证 0 非法 UTF-8 词片。
  - **极致低内存工程**：第 0 轮零 Viterbi 稠密 `256×256` 计数；4 GB 以内采用 16 MiB 定长 RAM 分块（消除 `std::vector` 2× 扩容峰值），超出 4 GB 自动落入匿名 `unlink` 临时文件经 `pread` 顺序流式读取（避免 `mmap` 页表 `VmHWM` 膨胀）；单遍整段精确免翻转解码（16 MiB 安全封顶，与推理完全一致）+ 8 字节单字紧凑分片哈希表 `PackedPairMap` + 256 分片无损鸽巢截断；跨线程数与跨存储模式（RAM / `pread` / 流式）严格逐位一致。

### API 精简（破坏性变更）
- **精简 `Trainer.__init__` 参数**：移除已成历史的 BNLM 专属参数 `order`、`min_count`、`direction`、`boundary_calibration` 以及内部函数 `_core.auto_min_count`，`Trainer` 现仅保留 `max_vocab_size`、`max_piece_length=36`、`isolate_digits=False`、`ensure_unicode=True`、`special_tokens=None` 五个正交参数，零方向偏好、零频次阈值调参负担；`Tokenizer` 推理、序列化与 `.bpk` / `.json` 格式保持 100% 向后兼容。

</details>

## [0.9.3] - 2026-12-07

引入双向预分词与延迟融合，调整模型存储。

<details>
<summary>完整更新记录</summary>

### 算法与训练
- **双向 BNLM 预分词与全延迟融合（`Trainer(direction=...)`，新特性）**：新增 `direction` 四种模式——`'l2r'`（L2R，从左往右，默认与 `0.9.2` 逐位一致）、`'r2l'`（R2L，从右往左镜像）、`'bi-am'`（BI-AM，双向算术融合）与 `'bi-gm'`（BI-GM，双向 Laplace 平滑几何融合）。双向模式旨在**尽可能消除单向预分词的方向偏好**：共享同一张子串频次表（L2R 除前缀、R2L 除后缀，`min_count='auto'` 公式不变），两方向各自独立完成经典/校准 BNLM 预分词与粗筛去冗至 $`4K_{\max}`$ 后，再对称融合进入 $`\Delta\mathrm{NLL}`$ 细排（共 5 遍，关校准为 3 遍，零新增超参；历史归档见 [benchmarks.md](benchmarks.md) 6.3 节）：
  - **BI-AM（$`C_L+C_R`$）**：足额保留两方向互补长词召回，混合语料交叉熵（BPB）最低——96 / 300 / 900 MB 混合 BPB 较 L2R 下降 **0.58% / 0.52% / 0.32%**，且三档中、英、代码分域 BPB 全部同时优于 L2R；
  - **BI-GM（$`\lfloor\sqrt{(C_L+1)(C_R+1)}-1\rfloor`$）**：对角线恒等 $`f(C,C)=C`$，对单边证据做亚线性折扣、奖励双向互证——三档混域中文分域 `B/Tok` 提升 **1.14%～1.62%**、`BPB` 下降 **1.44%～2.14%**，96 / 300 MB 混合 BPB 亦优于 L2R；
  - **内存与推理**：全程不驻留正反原始候选并集，900 MB 双向峰值内存较原始池直接合并由 5,095 MiB 降至 **2,920 MiB**（300 MB 档甚至低于 L2R）；训练耗时约为单向 1.8～1.9 倍，双向与单向产出的模型结构完全一致，推理速度与随机采样不受影响（实测与消融见 [benchmarks.md](benchmarks.md) 6.3 节）。
- **候选池提取内存优化**：`ShardedTable::extract()` 预分配输出并逐分片释放底层数组与字符串 Arena，消除提取期双倍驻留（900 MB 单向峰值内存由 2,774 MiB 降至 2,659 MiB，结果逐位不变）。
- **移除 `tqdm` 依赖，内置 C++ 阶段进度日志**：删除 Python 侧 `_Corpus` 包装，`verbose` 直接传入 `_core.train`，由 C++ RAII 结构 `Progress` 输出轻量日志——覆盖 N-gram 统计/剪枝、预分词、粗剪/细剪（`Coarse Prune` / `Fine Prune`，此前剪枝期间无任何输出）与边界校准全流程；每阶段结束打印耗时汇总（扫描含精确 docs/MB/MB/s，剪枝含产出词片数），超过 30 秒的阶段每 30 秒打印一次进度；`verbose=False` 完全静默。运行时第三方依赖仅剩 **`numpy`**。

### 格式与序列化
- **统一 `Tokenizer` 内存词表输入为 `dict`**：`Tokenizer(pieces)` 与 `Tokenizer(pieces, prune=True)` 的内存词表输入统一仅接受 `{词片: 频次}` 字典（含 JSON 词条字典；`str` 与 `bytes` 键归一后自动合并频次），不再接受 `[(词片, 频次)]` 列表；文件路径、文件对象与二进制缓冲区加载方式不变。
- **JSON 与 `.bpk` 统一保留原始整数频数，双向严格无损互转**：`Tokenizer.save('x.json')` 第三列恢复为训练/剪枝得到的**原始整数频数**（与 `0.6.3`～`0.9.1` 的 `.model` 格式一致，便于人工查阅词频）；`.bpk` 二进制升级为 `version 3`，在对数得分表后紧跟 `uint64_t` 原始频数表（80k 模型仅增加约 0.64 MB，读取端保留对旧版 `version 2` `.bpk` 的兼容）。无论从 `Trainer`、`.bpk`、`pickle` 还是 JSON 导出，词表文件完全一致，`JSON ↔ BPK` 往返后的词片、ID、频数与对数得分**严格逐位一致**（加载统一按 `math.log(c) - math.log(sum(c))` 归一化，消除 `exp → log` 往返误差）；新增 `Tokenizer.piece_count(piece)` 查询原始频数（无频数时返回 `0`）。仅当从浮点权重或无频数旧 `.bpk` 构建时，JSON 第三列回退为归一化概率，新旧 `.model` / `.json` 文件均无缝兼容。

</details>

## [0.9.2] - 2026-12-07

根据语料统计自动选择频次阈值。

<details>
<summary>完整更新记录</summary>

### 算法与训练
- **自适应 BNLM 频次阈值（`Trainer(min_count='auto')`，新默认）**：基于 BNLM 候选生成的信噪权衡、N-gram 存活标度 $`D(N_0, m) \propto N_0^a / m^b`$ 与 Heaps 词表律 $`K \propto D^c`$，在第一遍 N-gram 统计后零额外扫描地自动确定无参数阈值 $`m = \mathrm{round}\big(\max(2, \sqrt{N_0 / K})\big)`$（推导见[博客解读](https://kexue.fm/archives/12042)，实测归档见 [benchmarks.md](benchmarks.md) 6.3 节）：
  - **多规模多领域稳定降低 BPB**：在 96 MB～3.65 GB 的混合语料（50k/100k/200k）、中/英/日/俄/数学/代码单域，以及 10 GB 留出验证（一次导出 50k～200k）上，`BPB` 较旧默认 `min_count=2` 全面下降 **0.49%～2.61%**；14 组精确实跑相对各任务实测最优点的平均遗憾仅 **0.040%**；
  - **提速降内存且无需手工调参**：同口径开源基准（96 / 300 / 900 MB）下，较 `0.9.1` 训练提速 **33% / 35% / 28%**（**5.65 / 12.72 / 39.99 秒**）、峰值内存降低 **11% / 24% / 15%**，三档混合 `B/Tok` 全面提升（**4.661 / 4.659 / 5.276**）；小语料自动退化为 `2`。
- **剪枝阶段彻底移除 `min_count` 截断**：候选词按频次二分粗筛回流至 $`4K_{\max}`$ 后，不再做 `min_count` 底线过滤，直接执行去冗（Wasted Pieces 消除）并切换到精确删除熵损 $`\Delta\mathrm{NLL}`$ 精选。`min_count` 语义由此澄清为**仅控制 BNLM 的 N-gram 最低频次**；`_core.prune` 同步移除 `min_count` 参数。回归测试锚点全部改为开源语料切片（不再依赖非公开的悟道 10k）。

</details>

## [0.9.1] - 2026-12-05

统一渐进剪枝流程并加固边界处理。

<details>
<summary>完整更新记录</summary>

### 算法与训练
- **统一二分渐进剪枝（替代旧的单次 `min_count` 硬切 + 4 轮等比熵损剪枝）**：将“频次预筛”与“精确删除熵损截断”融合为唯一一条候选词数逐轮减半的收缩轨迹——先从频次 $`\ge 2`$ 起步回流一次；当候选词数 $`n \gt \max(256, 4K_{\max})`$ 时，每轮按当前频次保留前一半并回流被删词计数（频次分位阈值随语料规模与目标预算自适应上升，冗余项吸不到计数故中间轮免去冗）；首次进入 $`4K_{\max}`$ 以内时执行 `min_count` 底线过滤与完整去冗；随后按精确删除熵损 $`\Delta\mathrm{NLL}(w)`$ 逐轮减半并回流去冗，直至目标尺寸 $`K`$。开启边界校准时同时作用于初版校准词表 $`V_0`$ 与最终候选池，训练结果不再与 `0.9.0` 逐位对齐：
  - **开源混合语料全面降低 BPB**：96 MB（50k）/ 300 MB（50k）/ 900 MB（100k）混合 `BPB` 分别由 `2.7987 / 2.7657 / 2.6254` 降至 **`2.7493 / 2.7270 / 2.5634`**（**-1.77% / -1.40% / -2.36%**）；900 MB 档 `B/Tok` 同步提升至 **5.276（+0.48%）**，96 MB / 300 MB 档以约 0.35%～0.69% 的等权 `B/Tok` 微调换取更优概率分布；96 MB 上以 `[200k, 100k, 50k]` 一次校准多档导出时，50k 档 `B/Tok` **4.6815**、`BPB` **2.7486**，双指标均优于单训 50k；
  - **单域与 10 GB 大规模验证**：300 MB 非维基单域（中/英/日/俄/数学）`BPB` 全部下降 **1.02%～6.55%**，其中 4 域 `B/Tok` 与 `BPB` 双升；10 GB 四档导出 `[50k, 100k, 150k, 200k]` 全部双升（`BPB` 下降 **0.56%～1.90%**）；
  - **关闭边界校准的消融验证**：经典两遍模式下，`0.9.1` 相比 `0.9.0`（等价 `0.8.3`）在 96 / 300 / 900 MB 混合语料上 `B/Tok` 提升 **4.70% / 3.02% / 6.61%**、`BPB` 下降 **5.95% / 4.67% / 6.96%**，两遍 `BPB` 已低于 `0.9.0` 开校准的三遍结果；单域最高提升压缩率 **24.4%**、降低 `BPB` **13.0%**（详见 `benchmarks` 6.3 节）；
  - **训练开销**：更多频次回流轮次增加工作量，单次建 Trie 复用减少重复建表；完整耗时取决于语料和词表预算，应按同一测试入口比较。模型格式与解码、采样算法不变。

### 优化与工程加固
- **修复批量临时输入生命周期**：`Utf8Text` 持有输入缓冲区所属对象的强引用，防止生成器产出的临时 ASCII / bytes 在批量解码前被释放；不复制输入文本，覆盖普通批量、Flat 与采样路径。
- **训练期 Trie 与剪枝热路径优化**：剪枝直接复用标准 `DoubleArrayTrie` 构建，每次剪枝只建一次拓扑，后续删词仅停用终结节点并重编号 ID，词频变化时以 $`O(|V|)`$ 原地刷新分数，去冗与熵损计算共用该结构；熵损排序改为 `nth_element + 半程 sort`，稠密累加仅在每线程更新足够密集（`items.size() >= vocab.size() * n_threads`）时启用，避免大候选池下数百 MB 的稀疏清零开销。
- **Chat 模板编译缓存**：按模板内容最多缓存 32 个编译结果，避免重复解析同一 Jinja2 模板；消息、动态参数和渲染结果不进入缓存，保持沙箱、回答掩码与序列化行为。
- **小词表单字节闭合保底**：当 `max_vocab_size` 小于 `259 + 预留特殊符号数` 时，学习词数预算统一保底为 256 个单字节，杜绝极限小词表裁掉高位单字节导致 UTF-8 无法闭合编码的边界情况。

</details>

## [0.9.0] - 2026-12-04

新增词边界校准，精简训练接口。

<details>
<summary>完整更新记录</summary>

### 算法与训练
- **BNLM 引入显式边界校准（BOW/EOW Calibration，`boundary_calibration=True` 默认开启）**：针对经典 BNLM 将合法转移恒置 $`T_{u,v}=0`$、词首发射分使用全局无条件字节频率 $`\log p(c_i)`$ 所导致的跨词短语粘连与词表长不满问题，借鉴 Goldwater et al. (2006) 式 (4) 的词结束生成模型与层级回退思想：
  - **生成式修正**：保持 $`n`$ 状态 Viterbi 递推不变，将 $`E(i,0)`$ 修正为词首字节分布 $`\log p_{\text{bow}}(c_i)`$，并将切刀/延续转移分别修正为 $`\log q(h_u)`$ 与 $`\log(1-q(h_u))`$；
  - **跨模型解析校准**：先运行经典两遍 BNLM 并剪出最大目标尺寸的初版 Unigram 词表 $`V_0`$，在 $`V_0`$ 上直接解析估计带 Dirichlet 先验的 BOW 分布与**层级后缀回退平滑**的 EOW 概率 $`q(h)`$（无需额外扫描语料，避免首轮碎片自举的正反馈偏差），随后进行第 3 遍重切分生成高质量候选池；
  - **压缩率与 BPB 同步大幅改善**（开源留出集，对比 `0.8.3`）：96 MB（50k）混合 `BPB` **2.9629 → 2.7987（-5.54%）**、混合 `B/Tok` **4.365 → 4.627（+6.0%）**；300 MB（50k）`BPB` **2.8943 → 2.7657（-4.44%）**；900 MB（100k）`BPB` **2.7904 → 2.6254（-5.91%）**、`B/Tok` **4.923 → 5.251（+6.67%）**；32 MB 非维基单域语料（中/英/日/俄/数学/竞赛代码）`BPB` 下降 **7%～17%**、压缩率提升 **11%～26%**，彻底解决单域语料“词表长不满”短板（如竞赛代码长满 50k，`B/Tok` **5.21 → 6.55**）；10 GB 四档（50k～200k）`BPB` 分别下降 **2.29% / 3.91% / 4.79% / 5.58%**（200k 达 **2.4954**，压缩率 **5.558 → 5.837**）；
  - **训练开销与推理零改动**：96 MB 训练 **6.66 秒**（峰值内存 **910 MB**）；支持以最大档词表校准一次后一键导出多尺寸词表（96 MB / 300 MB 导出 50k 仅损失 0.15%～0.22% BPB）；最终模型仍为纯 Unigram 词表，推理速度、模型格式与完美采样完全不变；传入 `boundary_calibration=False` 时与 `0.8.3` 训练结果逐位一致。
  - **SP 基线公平性扩展（默认配置与压缩调优并列对比）**：经超参消融排查，`docs/run_benchmark.py` 默认同时评测 SP **默认切分配置**（`sp_unigram_default` / `sp_bpe_default` / `sp_bpe_raw_default`）与**压缩调优配置**（`sp_unigram` / `sp_bpe` / `sp_bpe_raw`，启用 `split_by_unicode_script=False, split_by_number=False, allow_whitespace_only_pieces=True, max_sentencepiece_length=36, treat_whitespace_as_suffix=True`）。压缩调优使 SP-BPE 混合压缩率提升 31%、SP-Unigram 提升 36%；调优后 SP-BPE-Raw 在混合压缩率上反超 BytePiece（96 MB `4.892 vs 4.627`），SP-Unigram 在单域小语料 BPB 上领先；BytePiece `0.9.0` 在 96 MB～900 MB 混合语料上保持**混合 BPB 第一（`2.7987 / 2.7657 / 2.6254`）**，且训练比调优 SP-Unigram 快 **12.4～21.9 倍**、峰值内存低 1.5～6.8 GB。

### API 精简与职责归位（破坏性变更）
- **`Trainer` 直接返回 `Tokenizer`**：`Trainer.train()` 不再缓存中间词频字典 `trainer.pieces`，而是直接返回训练好的 `Tokenizer`（多尺寸时返回 `list[Tokenizer]`，同时存于 `trainer.tokenizers`）；移除 `Trainer.to_tokenizer()`、`Trainer.save()` 与 `Trainer.dump()`。
- **保存统一收口到 `Tokenizer.save()`**：`Tokenizer.save_binary()` 更名为 `Tokenizer.save()`，按扩展名（或 `format=`）支持写出原生 `.bpk` 二进制（含预建 Trie 与全部 Added Token，逐位无损、毫秒级 mmap 加载）与**可读 JSON**（统一使用 `.json` 后缀或 `format='json'`，`{base64词片: [id, 可读文本, 概率]}`，方便用文本编辑器人工审查词表；`models/` 下全部预训练模型压缩包内文件已同步更名为 `.json`，旧版 `.model` 文件仍按内容自动识别读取）。
- **外部词频导入并入 `Tokenizer(..., prune=True)`**：移除模块级 `convert_to_bytepiece()`；向 `Tokenizer` 传入 `{词: 频次}` 字典并设 `prune=True`，即可自动完成 Unigram 冗余词消除与 256 单字节兜底补齐。
- **移除 C++ 侧被遮蔽的 `CoreTokenizer.from_bytes`**：Python 的 `Tokenizer.from_bytes()` 保持不变。

### 优化与工程加固
- **跨 Python / NumPy 版本严格确定性**：`Tokenizer` 从词频或 JSON 构建时的对数概率归一化由 `np.log` 改为标准库 `math.log`（与 C++ 引擎 `std::log` 同源，整数词频走任意精度求和），彻底消除 NumPy 1.x/2.x 间 1 ULP 舍入差导致的平局切分翻转；训练产出、JSON 加载与 `.bpk` 加载在同一平台上分数与切分逐位一致（与 `0.8.x` 仅存在 ≤1 ULP 的 `np.log` 舍入差异，纯 C++ 词表与频次仍与 `0.8.3` 逐位一致）。
- **按阶无锁 EOW 表与死状态跳过**：`calibrate_boundaries` 采用按阶分表 `eow_len[1..n]`，升序构建时仅读已定稿的低阶表做后缀平滑，消除跨分片读写竞争；`log(q)` 与 `log1p(-q)` 以双 `float` 打包进 `uint64_t`；DP 中对 `NEG_INF` 死状态跳过哈希查表，并为 `FlatU64Map::find` 补充空表保护；统一经典/校准 DP 状态递推，校准词表保底覆盖 256 单字节；内部 C++ 训练接口由有状态的 `CoreTrainer` 三方法收敛为单个无状态函数 `_core.train`，利用局部作用域（RAII）在重切与最终剪枝前自动释放未剪枝候选池和 N-gram 表以降低峰值内存；Python 侧 `_Corpus` 自动为各遍切换进度条标题，`docs/run_benchmark.py` 新增 `--no-boundary-calibration` 消融开关。
- **测试与文档**：`test_regression.py` 同时锁定经典两遍模式（`0.8.3` 锚点）与校准三遍模式的新锚点；`test_audit_round2.py` 新增经典/校准 BNLM（含 >8 KB 滑窗）的纯 Python 数学参考实现逐位对照，`test_all_params.py` 与 LeakSanitizer 纯 C++ 压测覆盖新参数与边界校准路径；中英文档（`algorithm`、`implementation`、`guide`、`benchmarks`、`README`）同步补充数学推导与开源实测。
- **基准脚本健壮性**：`docs/run_benchmark.py` 的 `TreeRssMonitor` 在容器无 `/proc` 或未装 `psutil` 时自动回退到内核 `resource.getrusage` 峰值内存统计；SP-Unigram 长文下溢重试分块升级为“最多 32 行且不超过 2 KB（按 UTF-8 字符边界切分）”，避免超长单行维基表格/代码引发单线程病态格拖死训练。

</details>

## [0.8.3] - 2026-11-30

用删除熵损选择词片，扩展评测。

<details>
<summary>完整更新记录</summary>

### 算法与训练
- **词表截断升级为“精确删除熵损”准则（$`\Delta\mathrm{NLL}`$）**：去冗后超出 `max_vocab_size` 的截断不再按裸频次一刀切，而是对每个候选词在禁用自身整词边的约束下求最优替代切分，精确计算删除该词（含子词频次转移与全局重归一化）导致的总 NLL 增量 $`\Delta\mathrm{NLL}(w)`$，按收益降序分 4 轮几何步长截断并逐轮回收频次：
  - **BPB 全规模下降**：96 MB（50k）混合 BPB **2.9798 → 2.9629（-0.57%）**；300 MB（50k）**2.9311 → 2.8943（-1.26%）**；900 MB（100k）**2.8069 → 2.7904（-0.59%）**；10 GB 50k～200k 四档分别下降 **2.21% / 1.48% / 1.13% / 0.91%**（50k 达 **2.8103**），中、英、代码三域全部同步改善；
  - **槽位利用率与耗时**：分轮回收消除了连带冗余，各档实际词表精确用满（如 50,000 / 100,000）；96 MB 训练 **3.14 秒**（峰值内存 **957 MB**），300 MB **7.82 秒**，900 MB **22.65 秒**；
  - **指标权衡说明**：该准则以最小化 BPB 为最高优先级，会让少量名额从“子词极便宜的短符号对”（如 `'= '`）转向“子词较贵的长词”，因此压缩率（`B/Tok`）较 `0.8.2` 略有回调（96 MB 混合 4.467 → 4.365，900 MB 5.019 → 4.923），仍显著高于所有对比基线；
  - **回归锚点修正**：更正 `test_regression.py` 旧词表推理锚点 `LEGACY_SHA256`（`0.8.2` 中间提交误记为 `std::log` 路径哈希，现恢复为 JSON 加载 `np.log` 路径的 `477be14c...`，仅差 `ppp` 1 ULP 平局）。

### 优化与简化
- **剪枝与加载精简提速**：`retokenize_counts` 与 `deletion_costs` 共用 `build_unigram_trie`，微型 DP 统一 Trie 步进循环并精简回溯缓冲，修复 `target+1` 近目标空转；`TokenizerCore::init` 去除重复 Trie 初始化（200k JSON 加载提速约 14%）；特殊符号索引改用透明比较器 `std::map`，按 `string_view` 零堆分配查找；移除被 Python 遮蔽的 C++ `get_special_tokens`。
- **测试自包含与交叉验证**：`test_special_fix.py` 移除无断言的 `tiktoken` 打印对照；`test_audit_round2.py` 新增精确删除熵损的纯 Python 数学参考实现逐位对照（覆盖重复子词、`target+1` 边界、超长词与多档导出）。

### 评测体系与文档
- **确立压缩率 + `BPB` 双指标评测标准**：压缩率统一以 **`B/Tok`（Bytes-Per-Token，越高越好）** 为表头单位，并新增交叉熵码长 **`BPB`（Bits-Per-Byte，表头单位 `Bit/B`，$`-\frac{1}{L}\sum_i \log_2 p(w_i)`$，越低越好）**。`docs/run_benchmark.py` 对所有可训练模型（Unigram 与 BPE）自动输出留出集压缩率与 BPB（随机采样模式不计 BPB；无公开训练语料的 `tiktoken` 仅评压缩率）：
  - **Unigram 模型**：读取生成对数概率，剔除哨兵分数为 `0.0` 的特殊 token 与 SP `<0xXX>` 占位符后统一做 $`\ln Z`$ 重归一化（消除 SP/HF 剪枝截断后的未归一化惩罚），并严格对齐 SP 内部 `<unk>` 逐字符代价；
  - **BPE 模型**（`sp_bpe`、`sp_bpe_raw`、`hf_bpe`）：训练计时外扫描训练集拟合 token 分词频次（一阶经验熵），对零频次“幽灵 token”施加 `min_logprob - 10` 惩罚并输出诊断统计；
- `benchmarks` 与 `README` 中英文档全面接入双指标对比（含 BPE 与 Unigram 的压缩率/BPB 背离分析、英文排名反转分析）、10 GB 语料 50k～200k 词表规模效应、900 MB 保留 `\n` 的公平 SP BPB 数据，以及开放词表 `<unk>` 与归一化敏感度审计（`algorithm` 同步补充字节级闭合概率模型说明）。

</details>

## [0.8.2] - 2026-11-29

允许跨换行分词，推理改用整段解码。

<details>
<summary>完整更新记录</summary>

### 算法与压缩率
- **解除换行硬边界，训练状态汇聚滑窗 + 推理整段精确解码**：
  - **跨行成词**：换行符 `\n` 不再作为强制分块边界，与普通字节一样参与统计与切分，`:\n    `、`\n    if ` 等跨行结构自然成词，消除了旧版大量“行尾字符 + `\n`”碎片词及缩进粘连问题。
  - **训练滑窗**：不再预切长文，由 BNLM 内部 8 KB 窗口将 `ord` 个状态同步回推至汇聚点与词首后提交（未汇聚自动翻倍重算），基于马尔可夫无后效性保证与无窗 BNLM 数学等价，`routes` 锁死在约 48 KB/线程。
  - **推理整段精确解码**：采用 512 B 环形分数缓冲 + 1 字节长度回溯（`max_len > 255` 自动回退 4 字节节点），直接整段解码（仅 >1 GB 极端单段退回滑窗防 `int32_t` 溢出），确定性与随机分词均严格等于全长无界解；旧版词表编码与 `0.6.3` 逐比特一致。无换行超长文本的 DP 工作内存由 `0.8.1` 的 12 字节/字节降至 **1 字节/字节**（64 MB 长串由 768 MB 降至 **64 MB**），单线程吞吐达 **126.4 MB/s**。
  - **实测提升**（开源中英代码 1:1:1 混合语料，32 线程，对比 `0.8.1`）：96 MB（50k）混合压缩率 **4.417 → 4.467 B/Tok（+1.13%）**，代码 **4.731 → 4.820（+1.9%）**，训练 **3.77 秒 / 930 MB**；300 MB（50k）训练约 10 秒 → **8.20 秒**，混合压缩率 **4.532 → 4.618（+1.9%）**，代码 **4.980 → 5.148（+3.4%）**；900 MB（100k）训练 **24.36 秒**，混合压缩率 **5.019**。单线程确定性分词中/英/代码 **53.6 / 26.5 / 33.8 MB/s**（宿主机约五成背景负载下实测，空闲时中文约 60 MB/s）；随机分词（`alpha=0.2`）中/英/代码 **28.8 / 9.6 / 8.9 MB/s**，整段全长保持精确玻尔兹曼采样与跨线程可复现性。

### 优化与简化
- **统一缺失 N-gram 惩罚值为 `-1000.0`**：取消按 `ensure_unicode` 区分 `-1000.0` 与 $`-\infty`$ 的分支，无论 `ensure_unicode` 开关如何，查表缺失的 N-gram 统一取 `-1000.0`。当 `ensure_unicode=False` 时，单字节重开始终优于跨缺失延续（即使计入高阶上下文损失，在任何实际语料规模下也远小于 1000），因此训练结果与 `0.8.1` 完全一致；提取为具名常量 `MISSING_NGRAM_PENALTY`，简化了 `ShardedNGramModel::lookup` 与 `bnlm_count_chunk` 的实现。
- **流水线与导出精简**：训练批次增加 4 MB 字节上限（`kBatchBytes`），防止大文档语料下队列内存膨胀；移除未在内部使用的遗留辅助函数 `normalize`；HF 导出（`to_hf_tokenizer`）移除 `\n+` 预切分，仅保留无正则 `ByteLevel`。

</details>

## [0.8.1] - 2026-11-28

修复低频 UTF-8 字符的切分问题。

<details>
<summary>完整更新记录</summary>

### 修复（算法）
- **修复 BNLM 训练中 `ensure_unicode=True` 的低频字 DP 断流问题**：
  - **问题**：此前若某个多字节字符的内部 N-gram 因 `< min_count` 被剪除，而 `ensure_unicode=True` 又禁止在后续字节开新词，会导致该处 DP 状态全为 $`-\infty`$，使整行后续文本退化为单字节切分（在悟道 10k / `min_count=32` 上约 88.6% 文档受影响）。
  - **方案**：当 `ensure_unicode=True` 时，将**查表缺失的 N-gram 得分设为有限惩罚值 `-1000.0`**（结构性 $`-\infty`$ 如非法状态跳步、句首无上下文、后续字节开新词禁令保持不变），并放开块首字节状态 0 以兼容含孤立后续字节的原始 `bytes` 输入。DP 不再断流，低频字以完整字符进入剪枝阶段并被 `min_count` 自然剔除，词表多字节词片 100% 为合法 Unicode。
  - **兼容性**：`ensure_unicode=False` 的训练结果与 `0.6.3` / `0.8.0` 逐比特一致；分词推理行为完全不变，直接加载旧模型编码零差异。

### 性能与压缩率
- **压缩率提升**（相同语料与超参，对比 `0.8.0` 的 `ensure_unicode=True`）：
  - 悟道 10k（约 20 MB，目标 50k，`min_count=32`）：有效词表由 14,103 增至 27,404，中文真实留出集（第 10,000～15,000 篇）压缩率 **4.126 → 4.753 B/Tok（+15.2%）**（勘误：此前记录的 `4.193 → 4.869` 因评测脚本 `zip(range(10000, 15000), f)` 未跳过前 10,000 行，误测了训练集前 5,000 篇）；
  - 开源 96 MB 混合语料（50k，`min_count=16`）：中文 **4.330 → 4.360**，混合 **4.410 → 4.417 B/Tok**；
  - 开源 300 MB 混合语料（50k，`min_count=16`）：中文 **4.255 → 4.285**，混合 **4.523 → 4.532 B/Tok**。
- **完美采样提速**：采样热路径通过代数恒等变换将每条候选边的 2 次 `exp` + 1 次除法化简为 1 次 `exp` + 乘加，单线程随机分词提速 **13%～25%**（中/英/代码达 **29.8 / 10.2 / 9.7 MB/s**，为 SP `0.2.3` 全路径采样的 **4.4～6.0 倍**）。

### 文档与示例
- 快速上手示例（`README` 与 `docs/guide.md` / `guide_en.md`）替换为 4 句多样化迷你语料，可直接切出 `['今天', '天气', '不错']`；移除原先具有误导性的 `* 50` 重复句示例，并说明语料多样性对 BNLM 的重要性。
- 更新 `algorithm`、`implementation`、`benchmarks` 中英文档，新增 `ensure_unicode` 修复前后及开关对比实测数据。

### 构建与发布
- CI 统一设置 `MACOSX_DEPLOYMENT_TARGET=11.0`（移除 `setup.py` 中硬编码的 `-mmacosx-version-min=10.14`，修复 macOS 15 Intel runner 上 `delocate-wheel` 失败）。
- Windows 预编译 wheel 聚焦 `AMD64`（移除实验性的 `win_arm64` 交叉编译，规避 `delvewheel repair` 报错）。
- PyPI 发布支持 `v*` 标签推送自动触发，并开启 `skip-existing: true` 防止重复发布报错。

</details>

## [0.8.0] - 2026-11-28

迁移至 C++17，移除 Cython 和 pyahocorasick 依赖。

<details>
<summary>完整更新记录</summary>

### 核心引擎与依赖
- **全面迁移至内置 C++17 引擎**，**彻底移除 `pyahocorasick` 与 `Cython` 依赖**，运行时仅依赖 `numpy` 与 `tqdm`，源码构建仅需 C++17 编译器（支持 Python 3.8～3.14）。
- **分词引擎**：以异或寻址的双数组 Trie（Double-Array Trie）替代旧版 AC 自动机，采用 L1 根节点直连表、独立 `fwd_score` 数组、主/尾分区扫描与零拷贝回溯直接输出 token ID；确定性 Viterbi 与完美采样共用编译期模板（`SplitMix64` + 水塘采样）。
- **训练引擎**：单生产者-多消费者有界流水线（释放 GIL）、$`1 \sim 7`$ 阶 N-gram 打包为单个 `uint64_t` 键的开放寻址 Flat Hash、每线程本地缓冲 + 256 分片合并、寄存器级 BNLM 状态递推、多线程双数组 Trie 重切分剪枝，训练结果与线程数严格无关。

### 性能对比（96 MB 开源混合语料，50k 词表，32 并发，对比 `0.6.3`）
- **训练**：耗时 **75.38 秒 → 3.14～3.60 秒（约 20.9 倍）**；父子进程树峰值内存 **42.4 GB → 约 890 MB（降至 1/48）**；相同超参下压缩率与 `0.6.3` 完全一致（混合 **4.410 B/Tok**）。
- **分词**：中文单线程 **3.9 → 57.1～60.3 MB/s（约 14.6 倍）**，中文长文 **79.5 MB/s**；32 线程零拷贝 NumPy 接口 `encode_batch_flat` 三域达 **610～657 MB/s**。

### 新增功能
- **模型存储与序列化**：新增紧凑二进制格式 `.bpk`（`BPC20002`），默认 `mmap` 零拷贝毫秒级加载（50k 模型约 1.55 ms）；原生支持 `pickle`；新增 `save_pretrained` / `from_pretrained`。
- **特殊符号**：正交双属性 `atomic × special` 控制符（`AddedToken` 支持 `lstrip`/`rstrip`），`allowed_special` / `disallowed_special` / `split_special_tokens` 匹配与防注入控制，ID 冲突校验与原子回滚，训练期 `special_tokens` 预留固定 ID。
- **下游管线**：`TemplateProcessor` 单/双句模板、`FIMProcessor`（PSM/SPM）、Jinja2 / Callable Chat Template 及原生 `{% generation %}` SFT 回答掩码（`assistant_masks`）。
- **结构化输出**：字符级 / 字节级 Offset Mapping（自动对齐 NFC）、左/右截断与滑窗溢出（`stride`）、Padding 与 `pad_to_multiple_of`、`attention_mask` / `token_type_ids`、NumPy / PyTorch 张量输出、多线程批量 `encode_batch` / `tokenize_batch` 与零拷贝 `encode_batch_flat`。
- **流式解码**：`IncrementalDecoder` / `decode_stream` 缓存不完整 UTF-8 字节，适配 LLM 逐 token 生成。
- **生态导出**：无损导出 HuggingFace `tokenizer.json`（`to_hf_tokenizer` / `convert_to_hf`）、`PreTrainedTokenizerFast`（`to_transformers`）与 SentencePiece 模型（`convert_to_sentencepiece`）。

### 基准、测试与文档
- 新增基于 HuggingFace 中英维基与 GitHub Python 开源语料的一键复现脚本 `docs/run_benchmark.py`。
- 建立 10 套正式测试套件（51 组全参数矩阵、13,000 轮模糊压测、完美采样统计分布检验、SHA256 回归锚点）及 ASan + UBSan / LSan / TSan 压测脚本。
- 全套文档中英双语化：`README`、`guide`、`algorithm`、`implementation`、`benchmarks`、`tests/README`；接入 `cibuildwheel` 跨平台 wheel 构建与 PyPI OIDC 自动发布。

</details>
