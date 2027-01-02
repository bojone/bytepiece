[首页](../README.md) · [指南](guide.md) · [原理](algorithm.md) · [实现](implementation.md) · [基准](benchmarks.md) · [模型](../models/README.md) · **日志** · [测试](../tests/README.md) &nbsp;|&nbsp; [English](CHANGELOG_en.md)

# 更新日志

## [1.0.3] - 开发中

以下改动已合入 `main` 分支，尚未正式发版；当前基准文档中的实测数据仍对应 [1.0.2](https://github.com/bojone/bytepiece/tree/v1.0.2)。

### 训练内存与平台兼容

- **候选对表分配。** `MergeRanking::Pairs` 改用项目已有的 `BigVec` 分配器，回收 Grow 排序后滞留在线程分配器中的大块候选表，降低高阶训练峰值内存，导出模型逐字节不变。
- **训练扫描与一阶 LOO 提速。** 在 `bytepiece/_core.cpp` 中为训练期 Viterbi 前向扫描引入无分支转移与紧凑 8 字节回溯记录（`TrackLen`），早期小词表轮次使用线程内稠密 `V×V` 对计数板，一阶 `unigram_loo` 改用代数戳去重取代逐篇排序，并在非 Windows 构建中启用可移植 `-fno-math-errno -fno-trapping-math`；900 MB 语料 Grow 与一阶训练提速 ~13%–15%，导出 `.bpk` 逐字节完全一致。
- **训练期 Viterbi、无锁分片归并与无 GIL 预备流水线。** 在 `bytepiece/_core.cpp` 中将训练期前向扫描改为显式无分支位掩码选择、32 位紧缩回溯记录 `(node<<8)|len` 及非紧缩窗口扁平打分数组；稀疏对计数改为每线程按预算无锁暂存后分片独占并行归并，`MergeRanking` 预计算 `WordStats` 并配合精确上界剪枝与尾校验回退；在 UCD 15.0 环境下为紧凑字符串引入无 GIL 线程侧保守 NFC 判定与 UTF-8 直编流水线；16 核 900 MB 一阶端到端训练再提速 **15.1%**（`1.177×`），高阶训练提速 **2.5%–3.8%**，导出 `.bpk` 逐字节完全一致。
- **整数宽度兼容。** CPython 绑定中的整型参数与线程数改用 `int64_t`（`PyLong_AsLongLong`）解析后再限幅，修复 Windows LLP64 平台的宽度差异。

### 高阶依赖契约与校验

- **严格版本与符号检查。** 收紧 `Trainer._build_anygram_config` 对 `any-gram>=0.2.0` 的版本格式校验，拒绝缺失版本号、不合规版本串或缺少任一回调符号的情况；补充 C++ `static_assert` 回调类型检查及探针、剪枝故障传播测试。

### 构建、测试与文档校验

- **分层工作流。** 区分拉取请求源码包测试、`main` 三平台 CPython 3.12 wheel 验证、手动或正式标签五平台 42 份 wheel 矩阵与 Linux Python 3.8 源码安装验证，仅在版本匹配的正式标签推送时发布 PyPI。
- **基准文档核对。** 修正基准文档中历史分段计时与 `ag_bp_splits_v1` 回调口径的说明；在 `tests/test_docs.py` 中新增中英文基准数值对齐、CSV 复算、模型摘要跨表一致性及剪枝对比图标签校验。

## [1.0.2] - 2026-12-31

### 从 1.0.1 升级

`Trainer` 新增布尔参数 `cache=True`，**只在高阶 Prune 时默认启用文档前缀缓存**。`order` 取 `2` 到 `2**31 - 1` 的整数时使用有限阶，取 `'inf'` 时使用无穷阶。

**高阶训练的错误处理。** 若 any-gram 拟合或评分失败，`train()` 会停止训练并抛出 `RuntimeError`，指出错误发生在生长探测还是剪枝阶段。此前剪枝评分失败时会退回一阶剪枝。

| 用途 | 操作 |
| :--- | :--- |
| 继续用默认的一阶剪枝 | 保留 `order=1`。内置评分器不使用 `cache`，也无需安装 any-gram。 |
| 使用新版高阶剪枝 | 运行 `pip install -U "bytepiece[high-order]"`，安装 `any-gram>=0.2.0`。沿用原来的高阶 `order` 即可启用缓存。 |
| 只用新版基座评分 | 设 `cache=False`。例如，搭配 any-gram 0.2.0 时，`Trainer(order='inf', cache=False)` 使用 0.2.0 的无穷阶基座。 |
| 复现 1.0.1 的旧基座实验 | 同时固定 `bytepiece==1.0.1` 和 `any-gram==0.1.3`。 |

### 高阶剪枝与文档前缀缓存

- **Grow：合并哪些相邻词片？** 各阶都按一阶合并收益排序。只指定 `min_compression` 时，达到目标 B/Tok 后，停止探针逐轮比较留一代价。高阶探针使用指定阶数的基座，不使用文档前缀缓存。
- **Prune：删除哪些词片？** 高阶剪枝至多进行两轮删词评分。文档级留一时，基座从全局统计中扣除当前文档。启用缓存后，还能利用本篇已读前缀中的词频和后缀匹配结果。每次先预测、后更新，换篇时清空缓存。
- **导出与使用。** 导出的仍是 BytePiece Unigram 词表，可直接用现有接口分词、采样和导出。训练示例见[使用指南](guide.md)。

### 训练与编码

- **压缩率预算。** 一阶剪枝按实际 token 数计算可用预算，排除未出现字节的平滑计数。每个 token 至少占一个字节，因此 `min_compression=1` 无需限制剪枝。
- **偏移与回答掩码。** 修正长组合字符序列的原文偏移。回答掩码按原文字符区间计算，忽略空的回答区间，也可同时返回字节偏移。自定义后处理函数先处理完整序列、再截断；如需偏移或回答掩码，请使用 `TemplateProcessor` 或省略后处理器。
- **并行错误处理。** 训练、剪枝和批量编码遇到线程创建失败或工作线程异常时，先回收已启动的线程，再向 Python 调用方报告错误。

### 高阶评测

[评测脚本](../benchmarks/eval_high_order.py) 对同一份留出集分词结果分别报告基座 BPB 和启用缓存后的 BPB。比较剪枝方式时，请固定评测器的版本、阶数和缓存设置，见[性能基准](benchmarks.md#21-高阶语言模型剪枝)。

- 只有加上 `--audit` 才输出拆分增量统计。脚本用待测分词器重新编码训练集，只考察实际出现过、能用其他普通词片拆分的多字节普通词片。两种模式都按无穷阶文档级留一估计代价增量；负值表示拆分后预计代价下降。
- `--dedup-eval` 在所有评测文件之间按 NFC 规范化后的文档去重。留出集指标和 `--stability-docs` 启用的边界稳定性样本都取自去重后的文档。

## [1.0.1] - 2026-12-22

### 从 1.0.0 升级

`isolate_digits` 改为非负整数或 `'inf'`，不再接受 `True` 或 `False`。它只处理 ASCII 数字 `0`–`9`。分块决定数字能否与其他文本合并，长度上限决定每个数字词片最多有几位。

| `isolate_digits` | 训练时怎样分块 | 数字词片的长度上限 |
| :--- | :--- | :--- |
| `0`（默认） | 不单独处理数字 | `max_piece_length` |
| `1` | 每位数字单独成块 | 1 位 |
| `k >= 2` | 连续数字与其他文本分块 | `min(max_piece_length, isolate_digits)` 位 |
| `'inf'` | 连续数字与其他文本分块 | `max_piece_length` |

- `max_piece_length` 接受正整数或 `'inf'`，默认 `36`。原来用 `None` 或 `math.inf` 表示无上限的地方改用 `'inf'`；其他浮点数也不再接受。
- 复用 `Trainer` 时，每次 `train()` 都重新读取并校验 `max_piece_length`、`isolate_digits` 和 `order`。

### 功能、修复与优化

- `split_training_chunks` 按 ASCII 数字段分块。Grow 在数字段内合并时同时检查数字位数和词片字节数。
- 只设 `min_compression` 时，一阶 Grow 停止探针在计算留一概率的分母时扣除当前文档的 token 数。
- 修正未填充批次的 `attention_mask`。多线程批量编码遇到多行错误时，报告输入下标最小的一行。
- 批量编码缓存硬件线程数，直接写入扁平偏移，按输出字节数分配复制线程。`decode_batch` 复用字符串缓冲区，Python 序列与整数缓冲区共用解码逻辑。

<details>
<summary>核心重构、测试与文档</summary>

### 架构重构

`bytepiece/_core.cpp` 按依赖顺序分为九章：基础设施、分词、分词器模型、语料遍历、词表生长、约束剪枝、留一评分、训练调度和 CPython 接口。C++17 算法与 Python 绑定分开组织。

- **分词与存储。** `Viterbi`、完美采样 `SamplePath` 和 `alt_viterbi_split` 共用 `forward_scores` 与 `traceback`。对长度为 `n` 的词片求替代切分时，将最大边长限制为 `n - 1`。`.bpk` 写出与零拷贝加载共用 `BinLayout`。
- **遍历与合并。** `CorpusReader::scan` 统一遍历内存块、`pread` 临时文件和流式输入。`PairRun` 对第 0 轮的字节对和后续的词片对按同一规则统计不重叠次数。稠密表和分片表共用 `MergeRanking::score`。
- **剪枝与调度。** 一阶和高阶共用 `DeletionCost`、`PruneTarget`、`PruneRanking` 和 `solve_prune` 表示代价、分配预算、检查嵌套拆分。`TrainingTier` 和 `TrainingPlan` 调度多档导出与压缩率探针。

Python 侧的改动分布在 `pipeline.py`、`tokenizer.py`、`trainer.py` 和 `converters.py`：

- `_Options`、`_Encoded` 和 `_Pipeline` 让单句、句对与批量编码共用偏移对齐、模板、截断滑窗、填充、掩码和张量打包流程。`Tokenizer` 负责模型接口与原生快速路径的分派。
- `_assign_ids`、`_number_pieces` 和 `_available_ids` 统一分配内置符号、注册符号与普通词片的 ID。`_int_or_inf` 校验三个整数或 `'inf'` 参数。SentencePiece、Hugging Face 和 Transformers 导出器通过 `_iter_pieces` 按相同顺序读取词表。

**测试与文档。**

- `tests/test_core.cpp` 新增原生 C++ 数学对照，核对平局规则、回溯方向、一阶留一分母与逐词片贡献、重复子词片的删除损失和多档调度，并在小词表上穷举剪枝方案。
- 评测脚本移至 `benchmarks/`。中英文实现导览（`implementation.md`、`implementation_en.md`）按新章节重写，`test_docs.py` 自动核对导览与源码目录。

</details>

## [1.0.0] - 2026-12-17

`Trainer` 开始用文档级留一评分选择要删除的词片。`order` 决定剪枝采用的预测阶数。除了限制词表大小，还可以给训练集的每 token 字节数（B/Tok）设置下限。

| 需求 | 写法 |
| :--- | :--- |
| 一阶剪枝，设置词表上限 | `Trainer(max_vocab_size=64000)` |
| 高阶剪枝，设置词表上限 | `Trainer(max_vocab_size=64000, order='inf')` |
| 只设训练压缩率下限 | `Trainer(min_compression=4.0, order='inf')` |

### 从 0.9.x 升级

- 现有模型可直接加载。重新训练时，`order` 指剪枝语言模型的阶数，含义与旧版 BNLM 参数不同。1.0.0 的高阶训练依赖 `any-gram>=0.1.3`，启动时校验版本和 C 接口。
- 从 `Trainer.train()` 调用中移除 `batch_size`。新签名为 `train(texts, workers=1, verbose=True)`，内部按 `kBatchDocs = 1000` 和 `kBatchBytes = 4 MiB` 自动分批。
- 将 `Tokenizer(..., prune=True)` 改为 `Tokenizer(..., drop_dead=True)`。

[使用指南](guide.md) · [训练原理](algorithm.md#3-grow-and-prune) · [实测结果](benchmarks.md#21-高阶语言模型剪枝)

<details>
<summary>算法、训练预算与留出集结果</summary>

**删掉一个词片，预测代价会怎样变化？** `Trainer(order=..., min_compression=...)` 用训练集的文档级留一统计估计这个增量。评测时再用独立留出集比较每字节比特数（BPB）。BPB 越低，预测代价越小；B/Tok 越高，同一段原文切出的 token 越少。

- **一阶。** 内置评分器先按子词片频次回流和全局重归一化计算样本内增量，再近似修正留一效应。设快照频次为 $`f_0`$，逐篇统计得到的留一贡献为 $`\Phi_{\text{LOO}}(w)`$，修正量为 $`\delta\Phi(w)=\min(0,\Phi_{\text{LOO}}(w)-f_0\ln f_0)`$。频次集中在单篇中的词片更容易被删除。
- **高阶。** Grow 仍按一阶收益合并。Prune 用 any-gram 估计将某个词片的全部出现替换为子词片序列后的代价变化。删除名额和 token 预算按剩余轮数分配，至多评分两轮。
- **输出。** 多档导出共享 Grow。该版测试中，各档结果与单独训练逐位一致。输出为标准的 BytePiece Unigram 模型，沿用原有文件格式、推理和完美采样算法。

**怎样控制词表与序列长度？** 设训练集有 $`B`$ 字节，切分得到 $`T`$ 个 token，扣除预留项后的词片预算为 $`K`$。训练目标是在给定预算下减小指定阶数的预测代价。

- `max_vocab_size` 对应 $`|V|\le K`$；`min_compression=C` 对应 $`B/T\ge C`$。同时指定而两者冲突时，优先满足词表上限，再尽量提高压缩率。
- 只指定 `min_compression` 时，达到目标后开始比较各轮留一代价。首次上升时，按满额增长约两轮设置导出门槛，普通词片数上限为 $`2^{20}-1`$。剪枝后得到实际词表大小。
- 各阶共用 `solve_prune`，通过一维对偶搜索给额外 token 定价。`eval_nested_inc` 用 Trie 同时屏蔽拟删除的词片，检查嵌套拆分的 token 增量。实际 B/Tok 以整篇重新分词为准，见[算法原理](algorithm.md) §3.3～3.5。

**1.0.0 的留出集结果。** 高阶实验使用 any-gram 0.1.3。BPB 后缀表示评测阶数。

- 相比 0.9.4，一阶剪枝在 96、300、900 MB 三组跨版本对照中均提高了 B/Tok、降低了 BPB。另在 900 MB、词表上限 64k 的阶数对照中，一阶剪枝为 4.985 B/Tok、2.7346 BPB-1。
- 相对 `order=1`，无穷阶剪枝使 300 MB（上限 32k）和 900 MB（上限 64k）的混合 BPB-∞ 分别下降 5.04% 和 5.81%。900 MB 的混合 BPB-∞ 为 1.6082，代码为 1.1950（下降 7.43%）。同组 `order=6` 的混合 BPB-6 为 1.6423。
- 300 MB、只设训练压缩率下限 `C=4.0` 时，`order=1`、`order=3` 和 `order='inf'` 分别取得该组最低的 BPB-1、BPB-3 和 BPB-∞。无穷阶剪枝的 BPB-6 也略低于六阶剪枝（`order=6`）。
- 900 MB、只设 `min_compression=4.0, order='inf'` 时，词表有 35,467 项。训练集为 4.048 B/Tok，留出集为 3.878 B/Tok。留出集 BPB-6 为 1.6472，BPB-∞ 为 1.6257，均低于该次对照中的第三方 64k 词表和约 200k 的 `tiktoken`。

</details>

<details>
<summary>修复、性能与测试</summary>

**正确性。**

- 修正 `CoreTokenizer.decode` 和 `decode_batch` 读取位置参数时的偏移。`unigram_decode` 跳过不可达状态，修正超长词片下非末窗口的回溯。
- `encode_stream` 按递增的 `batch_idx` 合并流式批次，避免结果受线程完成顺序影响。迭代器异常和临时文件 `pread` 错误传回调用方。
- `_core.train` 校验 `anygram_config`。`Tokenizer` 拒绝把 `bool` 当作整数频次。`tests/test_regression.py` 在缺少缓存时也移除了已废弃的 `min_count` 参数。

**性能。** 下列优化在对照测试中保持输出逐位一致。

- `PackedPairMap` 和 256 个分片锁结构按 64 字节缓存行对齐，减少伪共享。线程局部表扩至 2 MiB。一阶与高阶训练的 Grow 提速 6%～14.6%。
- `decode` 和 `decode_batch` 可零拷贝读取一维连续整数缓冲区，支持 NumPy `int32`、`int64`、`uint32`、`uint64` 及 `array.array`、`memoryview`。`int32` 解码吞吐从 19.7 升至 82.0 M tok/s（4.2 倍），单线程批量解码达 271.1 MB/s。
- 仅请求 `return_offsets=True` 时，若 NFC 未改变文本，C++ 直接计算字符偏移，否则走原对齐流程。32 线程 `encode_batch(return_offsets=True)` 吞吐从 15.2 提升到 40.8 MB/s（2.7 倍）。
- `BigAlloc` 通过 `mmap` 或 `VirtualAlloc` 分配大数组，释放时把页面归还内核，减少 `malloc` 内存滞留。Linux 上支持透明大页。常规词表峰值内存下降 5%～20%：900 MB、64k、`order=1` 从 2.30 降至 1.96 GB，96 MB、50k 从 0.75 降至 0.62 GB。
- `DoubleArrayTrie::build` 为有多个子节点的节点单设游标 `multi_free`，减少稠密区域的重复扫描。500k 词表建树耗时从 48.3 秒降至 0.98 秒（约 49 倍）。
- `encode_stream` 并行归约分片中的频次与 $`\Phi_{\text{LOO}}`$。仅有压缩率约束时，`solve_prune` 先筛出预计删除有利的词片，再做拉格朗日乘子的二分搜索。
- Python 3.9 及以上的 `Utf8Text::init` 改用 `PyObject_Vectorcall`，非 ASCII 文本推理提速约 3%～4.6%。

**接口与测试。**

- 训练流程统一称为 Grow-and-Prune。一阶与高阶入口分别为 `unigram_prune` 和 `anygram_prune`，日志格式为 `[Prune (K=..., C>=...)]`。
- `Tokenizer(..., prune=...)` 的参数更名为 `drop_dead`，`_prune_counts` 并入 `_build_items`。外部词表剪枝入口改为 `_core.unigram_prune(pieces, max_vocab_sizes=None, ...)`。
- `encode_stream` 在内存、`pread` 和流式模式下都按 `FlatBatch` 合并并释放数据。`release_grow_state` 提前释放生长阶段的内存。公共逻辑移入 `run_threads`、`for_each_spill_batch`、`build_vocab_trie` 和 `finish_export`。
- 新增 `tests/test_high_order.py`，共 12 套测试、69 组参数组合，纳入 ASan + UBSan、LSan 和 TSan 压测。中英文文档补充高阶原理、实现、用法和三种训练规模的基准。

</details>

## [0.9.4] - 2026-12-14

训练器从 BNLM 切换到自下而上的 Grow-and-Prune。升级时请从 `Trainer` 中移除 `order`、`min_count`、`direction` 和 `boundary_calibration`。`Tokenizer` 可继续加载已有的 `.bpk` 和 `.json` 模型。

<details>
<summary>完整更新记录</summary>

### 算法与训练引擎

1. **Grow。** 从 256 个单字节出发，第 0 轮直接用 `256×256` 稠密表统计字节对。随后每轮流式扫描语料一次，按 Viterbi 切分统计相邻词片，再按一阶合并收益 $`\Delta\mathrm{NLL}_{\text{merge}}(u,v)`$ 排序。每轮以词表大小的 1.5 倍为增长目标。
2. **Prune。** 对普通词片预算 $`K`$，首次达到 $`|V|\ge 1.5K`$ 时，`cpp_prune` 按删除造成的负对数似然（NLL）增量筛选词片。BNLM 的 6-gram 哈希表、预切分、边界校准和双向融合随之移除。现行算法见[算法原理](algorithm.md) §3。
3. **多档导出。** 例如 `[200k, 150k, 100k, 50k]`，每档在跨过各自的 $`1.5K_i`$ 时，从该轮已有的全语料 Viterbi 频次单独剪枝。该版无需为多档额外扫描语料，各档与单独训练逐位一致。

**混合语料实测。** 相比 0.9.3 默认配置，以下三组的训练耗时、峰值内存和 BPB 下降，B/Tok 上升。

| 训练集 | 词表上限 | 训练耗时（32 线程） | 峰值内存 | B/Tok | BPB |
| :--- | ---: | ---: | ---: | ---: | ---: |
| 96 MB | 50k | 3.12 秒 | 0.61 GB | 4.864 | 2.7277 |
| 300 MB | 50k | 6.86 秒 | 1.07 GB | 4.925 | 2.7074 |
| 900 MB | 100k | 24.27 秒 | 2.46 GB | 5.550 | 2.5407 |

900 MB 组用 64 线程训练耗时 18.65 秒。调优后的 SP-BPE-Raw 在 300 MB 和 900 MB 两组分别为 4.904 和 5.544 B/Tok。

10 GB 语料一次导出四档，用时 213.9 秒，峰值内存 6.19 GB，比 0.9.2 低 81.6%。各档混合留出集结果如下：

| 词表上限 | 200k | 150k | 100k | 50k |
| :--- | ---: | ---: | ---: | ---: |
| B/Tok | 6.191 | 5.898 | 5.540 | 4.927 |
| BPB | 2.4268 | 2.4778 | 2.5554 | 2.7223 |

**实现细节。**

- `ensure_unicode=True` 时，六种状态控制 UTF-8 前缀合并。2～4 字节字符可逐轮拼齐，未闭合前缀不能与下一字符拼接。导出前，未闭合的多字节词片将频次按组成字节回流，输出的多字节词片均可按 UTF-8 解码。
- 语料在 4 GiB 以内按 16 MiB 定长块存入内存，避免 `std::vector` 扩容时容量翻倍。超出后使用经 `unlink` 移除目录项的临时文件，以 `pread` 顺序读取，减少 `mmap` 映射文件的驻留页对峰值内存（`VmHWM`）的影响。
- 训练时每个窗口最多 16 MiB，Viterbi 可直接回溯统计。`PackedPairMap` 每项占 8 字节，按鸽巢原理在 256 个分片内预筛。不同线程数和存储模式（内存、`pread`、流式）的测试结果逐位一致。
- 推理时，`unigram_decode` 对 $`n\le 65536`$ 字节的输入记录 `best_node`，每步回溯用常数时间直接取得节点。单线程和 32 线程吞吐提高 6%～9%；长文本改存 1 字节的 `best_len` 以节省内存。

### API 精简（破坏性变更）

0.9.4 的 `Trainer.__init__` 保留五个参数：`max_vocab_size`、`max_piece_length=36`、`isolate_digits=False`、`ensure_unicode=True`、`special_tokens=None`。内部函数 `_core.auto_min_count` 随 BNLM 移除。分词与序列化接口向后兼容。

</details>

## [0.9.3] - 2026-12-07

BNLM 新增双向预分词。JSON 和 `.bpk` 可保存原始整数频次。直接从内存创建 `Tokenizer` 时，请将 `[(词片, 频次)]` 列表改为字典。

<details>
<summary>完整更新记录</summary>

### 算法与训练

`Trainer(direction=...)` 可选择扫描方向或融合方式。设同一词片从左到右和从右到左得到的频次分别为 $`C_L`$ 和 $`C_R`$。

| `direction` | 计算方式 |
| :--- | :--- |
| `'l2r'`（L2R，默认） | 从左到右，以前缀频次为分母，结果与 0.9.2 逐位一致。 |
| `'r2l'`（R2L） | 从右到左，以后缀频次为分母。 |
| `'bi-am'`（BI-AM） | 算术融合 $`C_L+C_R`$，保留两个方向的计数。 |
| `'bi-gm'`（BI-GM） | 拉普拉斯平滑后做几何融合：$`\lfloor\sqrt{(C_L+1)(C_R+1)}-1\rfloor`$。 |

两个方向共享子串频次表和 `min_count='auto'` 规则。各自完成经典或校准预分词，粗剪至最大预算的 4 倍并去冗，最后才融合频次，按 $`\Delta\mathrm{NLL}`$ 细剪。双向模式启用校准时扫描 5 遍，关闭时扫描 3 遍。

**相对 L2R 的结果。** 三组训练规模依次为 96、300、900 MB，详见[性能基准](benchmarks.md) §6.3。

- BI-AM 的混合 BPB 分别下降 0.58%、0.52%、0.32%，在四种模式中最低。三组的中文、英文和代码 BPB 均低于 L2R。
- BI-GM 在两方向频次相等时满足 $`f(C,C)=C`$，只在一侧出现时得分随频次次线性增长。三组中文 B/Tok 提高 1.14%～1.62%，BPB 下降 1.44%～2.14%。96 和 300 MB 两组混合 BPB 也低于 L2R。
- 双向训练耗时约为单向的 1.8～1.9 倍。延迟融合避免同时保留两个原始候选池，900 MB 组峰值内存从直接合并的 5,095 MiB 降到 2,920 MiB，300 MB 组低于 L2R。两种方向设置导出相同结构的模型，共用推理和采样流程。

**内存与进度日志。**

- `ShardedTable::extract()` 预分配输出，逐分片释放数组和字符串内存池。900 MB 单向峰值内存从 2,774 降至 2,659 MiB，结果逐位一致。
- 移除 Python `_Corpus` 包装和 `tqdm`，运行时依赖只剩 `numpy`。`verbose` 直接传入 `_core.train`，设 `verbose=False` 可关闭输出。
- C++ `Progress` 记录 N-gram 统计与剪枝、预分词、边界校准、粗剪和细剪（`Coarse Prune`、`Fine Prune`）。各阶段的 `done` 行报告耗时，扫描另报文档数、MB 和 MB/s，剪枝另报保留的词片数。长阶段每 30 秒报告一次进度。

### 格式与序列化

- `Tokenizer(pieces)` 和 `Tokenizer(pieces, prune=True)` 的内存词表只接受 `{词片: 频次}` 或 JSON 词条字典。`str` 和 `bytes` 键转成相同字节时合并频次。仍可从路径、文件对象和二进制缓冲区加载。
- `Tokenizer.save('x.json')` 的第三列恢复记录训练或剪枝后的整数频次，与 0.6.3～0.9.1 的 `.model` 一致。若来源是浮点权重或没有频次的旧 `.bpk`，该列保存归一化概率。两种 `.model` 和 `.json` 都能读取。
- `.bpk` 升至 `version 3`，在对数得分表后增加 `uint64_t` 频次表，80k 词表约增加 0.64 MB。读取端兼容 `version 2`。`Tokenizer.piece_count(piece)` 返回原始频次，缺失时返回 `0`。
- 有整数频次时，加载统一按 `math.log(c) - math.log(sum(c))` 计算得分，避免 `exp → log` 往返误差。训练结果、`.bpk`、`pickle` 和 JSON 导出的 JSON 一致，JSON 与 `.bpk` 往返保留词片、ID、频次和逐位一致的对数得分。

</details>

## [0.9.2] - 2026-12-07

`Trainer(min_count='auto')` 成为默认设置。`min_count` 只控制 BNLM 的 N-gram 最低频次，候选词片剪枝不再另设这道门槛。

<details>
<summary>完整更新记录</summary>

### 算法与训练

第一遍统计结束时，训练器按语料规模 $`N_0`$ 和目标词表大小 $`K`$ 计算 $`m=\mathrm{round}\big(\max(2,\sqrt{N_0/K})\big)`$。小语料下取 2，计算阈值无需再扫描语料。

这个经验规则考虑了候选生成的信噪比、保留下来的 N-gram 数量 $`D(N_0,m)\propto N_0^a/m^b`$ 和 Heaps 词表律 $`K\propto D^c`$。推导见[博客](https://kexue.fm/archives/12042)，消融见[性能基准](benchmarks.md) §6.3。

粗剪按频次逐轮减半并回流计数。候选数降到 $`4K_{\max}`$ 以内时，直接去冗并按删除造成的 $`\Delta\mathrm{NLL}`$ 细剪。`_core.prune` 移除 `min_count` 参数。回归测试改用开源语料切片，替代非公开的悟道 10k。

**阈值对照。** 实验覆盖 96 MB～3.65 GB 的语料、50k／100k／200k 词表，以及中文、英文、日文、俄文、数学和代码单域。另用 10 GB 训练，一次导出 50k～200k 四档，在留出集上验证。

- 与旧默认值 `min_count=2` 对照时，本版记录的 BPB 降幅为 0.49%～2.61%。
- 与各任务实测的最佳阈值对照时，14 组实验中自动阈值的 BPB 比各自最低值平均高 0.040%。

**与 0.9.1 的资源对照。** 下表沿用本版发布时的开源混合语料测试记录。

| 训练集 | 训练耗时 | 耗时降幅 | 峰值内存降幅 | 混合 B/Tok |
| :--- | ---: | ---: | ---: | ---: |
| 96 MB | 5.65 秒 | 33% | 11% | 4.661 |
| 300 MB | 12.72 秒 | 35% | 24% | 4.659 |
| 900 MB | 39.99 秒 | 28% | 15% | 5.276 |

</details>

## [0.9.1] - 2026-12-05

剪枝改为逐轮减半，先按频次粗筛，再按删除代价细选。重新训练得到的词表可能与 0.9.0 不同。模型格式、解码与采样算法沿用旧版。

<details>
<summary>完整更新记录</summary>

### 算法与训练

以下流程替代一次 `min_count` 截断和 4 轮等比剪枝。开启边界校准时，初版词表 $`V_0`$ 和最终候选池都使用这套流程。

1. 从频次至少为 2 的词片开始，将淘汰词片的频次回流给替代词片。记当前候选数为 $`n`$，最大目标预算为 $`K_{\max}`$。
2. 当 $`n\gt\max(256,4K_{\max})`$ 时，每轮按当前频次保留前一半，再回流计数。频次门槛随候选池变化。冗余词片得不到回流计数，粗筛的中间轮可跳过去冗。
3. 进入细剪时执行一次 `min_count` 过滤和完整去冗。随后按单个词片的删除代价 $`\Delta\mathrm{NLL}(w)`$ 逐轮减半，每轮都回流并去冗，直到目标大小 $`K`$。

**开源混合语料。** 表中箭头表示 0.9.0 → 0.9.1。最后两列是两版都关闭边界校准时的相对变化。

| 训练集（词表） | 校准后 BPB | BPB 变化 | 关闭校准：B/Tok 变化 | 关闭校准：BPB 变化 |
| :--- | :--- | ---: | ---: | ---: |
| 96 MB（50k） | 2.7987 → 2.7493 | −1.77% | +4.70% | −5.95% |
| 300 MB（50k） | 2.7657 → 2.7270 | −1.40% | +3.02% | −4.67% |
| 900 MB（100k） | 2.6254 → 2.5634 | −2.36% | +6.61% | −6.96% |

- 开启校准时，900 MB 组 B/Tok 升至 5.276（+0.48%），96 和 300 MB 两组等权 B/Tok 下降约 0.35%～0.69%。96 MB 一次校准导出 `[200k, 100k, 50k]` 时，50k 档为 4.6815 B/Tok、2.7486 BPB，两项均优于单独训练 50k。
- 300 MB 非维基单域实验中，中文、英文、日文、俄文和数学的 BPB 下降 1.02%～6.55%，其中四域的 B/Tok 也提高。10 GB 导出的 `[50k, 100k, 150k, 200k]` 四档 B/Tok 均提高，BPB 下降 0.56%～1.90%。
- 关闭校准时，0.9.0 对应 0.8.3 的经典两遍流程。上表三组中，0.9.1 两遍的 BPB 也低于 0.9.0 校准三遍的结果。单域对照中 B/Tok 增幅最高 24.4%，BPB 降幅最高 13.0%，见[性能基准](benchmarks.md) §6.3。

### 优化与工程加固

- **批量输入。** `Utf8Text` 持有输入缓冲区所有者的强引用，防止生成器产生的临时 ASCII 文本或 `bytes` 在处理前释放。普通批量、扁平输出和采样都无需复制文本。
- **小词表。** 当 `max_vocab_size` 小于 `259 + 预留特殊符号数` 时，仍保留 256 个单字节，避免裁掉高位字节后无法完整编码 UTF-8 文本。
- **剪枝。** 新流程增加了频次回流轮数，但每次剪枝只构建一次 `DoubleArrayTrie`。删除时停用终结节点并重排 ID，频次变化后以 $`O(|V|)`$ 原地刷新得分。去冗与删除代价计算共用这棵树，总耗时取决于语料和预算。
- **排序与累加。** `nth_element` 划分候选后只对保留的一半 `sort`。仅当 `items.size() >= vocab.size() * n_threads` 时使用稠密累加，减少大候选池上稀疏更新的清零开销。
- **对话模板。** 按内容最多缓存 32 个编译后的 Jinja2 模板。消息、动态参数和渲染结果每次单独处理，沿用原有沙箱、回答掩码和序列化规则。

</details>

## [0.9.0] - 2026-12-04

BNLM 默认启用词边界校准。`Trainer.train()` 直接返回分词器，保存模型改用 `Tokenizer.save()`。

<details>
<summary>完整更新记录</summary>

### API 精简与职责归位（破坏性变更）

- 单档训练返回 `Tokenizer`，多档返回 `list[Tokenizer]`，结果也保存在 `trainer.tokenizers`。移除中间频次字典 `trainer.pieces` 以及 `Trainer.to_tokenizer()`、`Trainer.save()`、`Trainer.dump()`。
- `Tokenizer.save_binary()` 更名为 `Tokenizer.save()`，按扩展名或 `format=` 选择格式。`.bpk` 包含预建 Trie 和所有注册符号，可逐位还原并通过 `mmap` 在毫秒级加载。
- `.json` 或 `format='json'` 导出可读的 `{base64词片: [id, 可读文本, 概率]}`。`models/` 下预训练压缩包中的文件改用 `.json` 后缀，旧 `.model` 仍可按内容识别。
- 导入外部 `{词: 频次}` 字典改用 `Tokenizer(..., prune=True)`，自动去掉冗余词片并补齐 256 个单字节。移除模块级 `convert_to_bytepiece()`。
- 移除被 Python 方法遮蔽的 C++ `CoreTokenizer.from_bytes`，继续使用 `Tokenizer.from_bytes()`。

### 算法与训练

经典 BNLM 把合法转移分数设为 $`T_{u,v}=0`$，用全局字节分布 $`\log p(c_i)`$ 给词首打分。它容易把跨词短语连成一个词片，在部分单域语料上也难以填满词表。`boundary_calibration=True` 借鉴 Goldwater 等（2006）式 (4) 的词结束模型和层级回退思想：

1. 先运行经典两遍 BNLM，按最大目标规模剪出初版 Unigram 词表 $`V_0`$。用它估计带 Dirichlet 先验的词首（BOW）分布和按后缀层级回退的词尾（EOW）概率 $`q(h)`$。估计时无需再扫描语料，也避免直接用首轮碎片校准。
2. 第三遍重新切分。保留 $`n`$ 状态 Viterbi 递推，将词首发射分 $`E(i,0)`$ 改为 $`\log p_{\text{bow}}(c_i)`$，切分和延续的转移分分别为 $`\log q(h_u)`$ 与 $`\log(1-q(h_u))`$。
3. 导出标准 Unigram 词表，沿用原有推理、模型格式和完美采样。设 `boundary_calibration=False` 可复现 0.8.3 的 C++ 词表与频次。

**开源留出集，0.8.3 → 0.9.0。**

| 训练集（词表） | 混合 BPB | BPB 变化 | 混合 B/Tok |
| :--- | :--- | ---: | :--- |
| 96 MB（50k） | 2.9629 → 2.7987 | −5.54% | 4.365 → 4.627（+6.0%） |
| 300 MB（50k） | 2.8943 → 2.7657 | −4.44% | — |
| 900 MB（100k） | 2.7904 → 2.6254 | −5.91% | 4.923 → 5.251（+6.67%） |

- 32 MB 非维基单域（中、英、日、俄、数学、竞赛代码）的 BPB 下降 7%～17%，B/Tok 提高 11%～26%。其中竞赛代码填满了 50k 词表，B/Tok 从 5.21 升至 6.55。
- 10 GB 的 50k、100k、150k、200k 四档 BPB 分别下降 2.29%、3.91%、4.79%、5.58%。200k 档为 2.4954 BPB，B/Tok 从 5.558 升至 5.837。
- 96 MB 训练耗时 6.66 秒，峰值内存 910 MB。多档训练只在最大档校准一次。在 96 和 300 MB 两组中，这样导出的 50k 词表比单独训练的 BPB 高 0.15%～0.22%。

**SentencePiece（SP）对照。** `docs/run_benchmark.py` 增加两组并列配置：

| 切分配置 | Unigram | BPE | BPE Raw |
| :--- | :--- | :--- | :--- |
| 默认 | `sp_unigram_default` | `sp_bpe_default` | `sp_bpe_raw_default` |
| 压缩调优 | `sp_unigram` | `sp_bpe` | `sp_bpe_raw` |

调优参数为 `split_by_unicode_script=False, split_by_number=False, allow_whitespace_only_pieces=True, max_sentencepiece_length=36, treat_whitespace_as_suffix=True`。

- 调优后，SP-BPE 和 SP-Unigram 的混合 B/Tok 分别提高 31% 和 36%。96 MB 组调优 SP-BPE-Raw 为 4.892 B/Tok，BytePiece 为 4.627。小规模单域语料上 SP-Unigram 的 BPB 较低。
- 上表三组混合语料中，BytePiece 的 BPB 在本次对照中最低。相对调优 SP-Unigram，训练速度为其 12.4～21.9 倍，峰值内存低 1.5～6.8 GB。

### 优化与工程加固

- **归一化。** 从频次或 JSON 构建 `Tokenizer` 时，整数频次以任意精度求和。对数由 `np.log` 改用与 C++ `std::log` 同源的 `math.log`，避免 NumPy 1.x 与 2.x 间 1 个末位单位（ULP）的舍入差改变平局切分。
- **加载一致性。** 同一平台上，训练后直接使用、从 JSON 加载和从 `.bpk` 加载的得分与切分逐位一致。与 0.8.x 的 `np.log` 得分相差至多 1 ULP。
- **校准。** `calibrate_boundaries` 按阶建立 `eow_len[1..n]`，只读已建好的低阶表做后缀平滑，避免跨分片读写竞争。`log(q)` 和 `log1p(-q)` 以两个 `float` 打包到一个 `uint64_t`。校准词表保留 256 个单字节。
- **动态规划。** 经典和校准路径共用递推循环。`NEG_INF` 状态跳过哈希查询，`FlatU64Map::find` 增加空表检查。
- **内存与进度。** 有状态的 `CoreTrainer` 三个方法合并为无状态 `_core.train`。利用 C++ 作用域在重切分、最终剪枝前分别释放未剪枝候选池和 N-gram 表。Python `_Corpus` 按扫描轮次切换进度条标题。
- **评测。** `docs/run_benchmark.py` 增加 `--no-boundary-calibration`。缺少 `/proc` 或 `psutil` 时，`TreeRssMonitor` 改用 `resource.getrusage` 记录峰值内存。SP-Unigram 数值下溢后按 UTF-8 边界分块重试，每块最多 32 行、2 KB，限制超长表格或代码行产生的词图大小。
- **测试。** `test_regression.py` 记录经典两遍（0.8.3）与校准三遍的 SHA256 锚点。`test_audit_round2.py` 用纯 Python 参考实现逐位核对两种 BNLM，覆盖超过 8 KB 的滑窗。`test_all_params.py` 和纯 C++ LeakSanitizer 压测覆盖边界校准。
- **文档。** 中英文 `algorithm`、`implementation`、`guide`、`benchmarks` 和 `README` 补充推导与开源语料实测。

</details>

## [0.8.3] - 2026-11-30

词表超过上限时，优先保留拆开后预测代价增加较多的词片。评测开始同时报告 B/Tok 和 BPB。

<details>
<summary>完整更新记录</summary>

### 算法与训练

去冗后若仍超过 `max_vocab_size`，从按频次截断改为按删除代价筛选：

1. 每次禁用一个候选词片的整词边，求它的最优替代切分。
2. 固定其他词界，计入子词片频次转移与全局重归一化，计算删除该词片的负对数似然增量 $`\Delta\mathrm{NLL}(w)`$。
3. 优先保留增量大的词片，分 4 轮等比缩减，每轮回流频次并清理新增冗余。

**与 0.8.2 对照。** 该准则会把部分名额从拆分代价低的短符号对（如 `'= '`）转给拆分代价较高的长词片。混合留出集的 BPB 和 B/Tok 都有所下降：预测代价更小，序列略长。此次测试的 50,000 和 100,000 个名额均用满。

| 训练集（词表） | 混合 BPB | BPB 变化 | 混合 B/Tok | 本版记录的训练耗时 |
| :--- | :--- | ---: | :--- | ---: |
| 96 MB（50k） | 2.9798 → 2.9629 | −0.57% | 4.467 → 4.365 | 3.14 秒 |
| 300 MB（50k） | 2.9311 → 2.8943 | −1.26% | — | 7.82 秒 |
| 900 MB（100k） | 2.8069 → 2.7904 | −0.59% | 5.019 → 4.923 | 22.65 秒 |

96 MB 组峰值内存为 957 MB。10 GB 的 50k、100k、150k、200k 四档 BPB 分别下降 2.21%、1.48%、1.13%、0.91%，50k 档为 2.8103。中文、英文和代码三个域的 BPB 均下降。

### 优化与简化

- `retokenize_counts` 和 `deletion_costs` 共用 `build_unigram_trie`。小规模动态规划共用 Trie 步进循环，缩减回溯缓冲区，并修复候选数为 `target+1` 时的空转。
- `TokenizerCore::init` 去除重复建树，200k JSON 加载提速约 14%。特殊符号索引用透明比较器的 `std::map`，可通过 `string_view` 查询而无需堆分配。移除被 Python 方法遮蔽的 C++ `get_special_tokens`。
- `test_regression.py` 的 `LEGACY_SHA256` 恢复为 JSON 加载路径 `np.log` 的 `477be14c...`。0.8.2 开发时误记了 `std::log` 路径的哈希，两者只在 `ppp` 相差 1 ULP 的平局上出现不同切分。
- `test_special_fix.py` 移除只打印结果的 `tiktoken` 对照。`test_audit_round2.py` 新增纯 Python 删除代价参考实现，逐位核对重复子词片、`target+1`、超过 255 字节的词片和多档导出。

### 评测体系与文档

`docs/run_benchmark.py` 在留出集上报告每 token 字节数 B/Tok（越高越好）和每字节比特数 BPB（表头 `Bit/B`，越低越好）。对共 $`L`$ 字节、切分为 $`w_i`$ 的文本，一阶 BPB 为 $`-\frac{1}{L}\sum_i\log_2 p(w_i)`$。随机采样和缺少公开训练语料的 `tiktoken` 只报告 B/Tok。

- **Unigram。** 读取模型的对数概率，排除分数为 `0.0` 的特殊符号与 SP `<0xXX>` 占位符，再减去 $`\ln Z`$ 重新归一化，以校正 SP 和 Hugging Face 剪枝后的概率总和。`<unk>` 按 SP 内部的逐字符代价计分。
- **BPE。** 对 `sp_bpe`、`sp_bpe_raw` 和 `hf_bpe`，在训练计时之外扫描训练集，以 token 频次拟合一阶分布。零频 token 的对数概率取 `min_logprob - 10`，脚本另报拟合诊断。

中英文 `benchmarks` 和 `README` 讨论了 BPE 与 Unigram 在两项指标上的差异、英文排名反转、10 GB 上 50k～200k 词表的规模效应、900 MB 保留 `\n` 的 SP 结果，以及 `<unk>` 和归一化方法的影响。`algorithm` 补充字节覆盖与词片概率归一化的说明。

</details>

## [0.8.2] - 2026-11-29

换行符 `\n` 和其他字节一样参与统计与切分。`:\n    `、`\n    if ` 等跨行结构可以成为词片，减少行尾碎片和缩进粘连。推理改为整段解码。

<details>
<summary>完整更新记录</summary>

### 算法与压缩率

- **训练。** BNLM 从 8 KB 窗口开始，对 `ord` 个状态同步回溯，只提交所有路径已汇聚到同一词首的前缀。若未汇聚，窗口翻倍重算。这样可保留无窗递推的切分结果，常规窗口的 `routes` 约占 48 KB／线程。
- **推理。** 用 512 B 环形分数缓冲区和每位置 1 字节的长度记录回溯。`max_len > 255` 时改用 4 字节节点。整段内直接求 Viterbi 路径或按玻尔兹曼分布采样。单段超过 1 GiB 时分窗，防止 `int32_t` 溢出。旧词表的编码测试与 0.6.3 逐位一致。
- **内存。** 无换行长文本的动态规划工作区从 0.8.1 的每输入字节 12 字节降到 1 字节。64 MB 长串从 768 MB 降至 64 MB，单线程吞吐达 126.4 MB/s。

**开源混合语料，0.8.1 → 0.8.2。** 中文、英文和代码按 1:1:1 混合，训练使用 32 线程。

| 训练集（词表） | 混合 B/Tok | 代码 B/Tok | 训练耗时 |
| :--- | :--- | :--- | ---: |
| 96 MB（50k） | 4.417 → 4.467（+1.13%） | 4.731 → 4.820（+1.9%） | 3.77 秒 |
| 300 MB（50k） | 4.532 → 4.618（+1.9%） | 4.980 → 5.148（+3.4%） | 约 10 秒 → 8.20 秒 |
| 900 MB（100k） | 5.019 | — | 24.36 秒 |

96 MB 组峰值内存为 930 MB。宿主机背景负载约 50% 时，单线程确定性分词在中文、英文和代码上分别为 53.6、26.5、33.8 MB/s，空闲时中文约 60 MB/s。随机分词（`alpha=0.2`）分别为 28.8、9.6、8.9 MB/s，测试中可跨线程数复现。

### 优化与简化

- `ShardedNGramModel::lookup` 和 `bnlm_count_chunk` 统一使用 `MISSING_NGRAM_PENALTY`。缺失 N-gram 一律计 `-1000.0`。`ensure_unicode=False` 时，测试语料中从单字节重新开始的得分高于跨缺失项延续，训练结果与 0.8.1 逐位一致。
- 增加 4 MB 批次字节阈值 `kBatchBytes`，限制长文档输入时队列占用的内存。移除未使用的 `normalize` 辅助函数。`to_hf_tokenizer` 导出时去掉 `\n+` 预切分，只保留关闭正则的 `ByteLevel`。

</details>

## [0.8.1] - 2026-11-28

修复 `ensure_unicode=True` 时，单个低频 UTF-8 字符可能使本行余下文本都按单字节切分的问题。

<details>
<summary>完整更新记录</summary>

### 修复（算法）

- **原因。** 若多字节字符内部的 N-gram 因频次 `< min_count` 被剪掉，BNLM 无法延续当前路径。续字节又不能作为词片起点，于是该处所有动态规划状态都变成 $`-\infty`$。在悟道 10k、`min_count=32` 的实验中，约 88.6% 的文档受影响。
- **处理。** 查表缺失改计有限惩罚 `-1000.0`。非法跳步、句首缺少必要上下文和从续字节起始等结构性禁令仍用 $`-\infty`$。块首允许状态 0，以兼容开头是孤立续字节的原始 `bytes`。
- **结果。** 低频字符可以完整进入剪枝，再按 `min_count` 筛选。测试中多字节词片均为合法 UTF-8。`ensure_unicode=False` 的训练结果与 0.6.3 和 0.8.0 逐位一致，旧模型的推理编码一致。

### 性能与压缩率

相同语料和参数下，开启 `ensure_unicode=True`，比较 0.8.0 → 0.8.1。目标词表均为 50k。

| 训练集 | 频次阈值 | 中文 B/Tok | 混合 B/Tok |
| :--- | :--- | :--- | :--- |
| 悟道 10k（约 20 MB） | `min_count=32` | 4.126 → 4.753（+15.2%） | — |
| 开源混合 96 MB | `min_count=16` | 4.330 → 4.360 | 4.410 → 4.417 |
| 开源混合 300 MB | `min_count=16` | 4.255 → 4.285 | 4.523 → 4.532 |

**悟道数据勘误。** 有效词表从 14,103 增至 27,404 项。上表使用跳过前 10,000 篇后的 5,000 篇留出集（下标 `[10000, 15000)`）。旧记录 `4.193 → 4.869` 误用了训练集前 5,000 篇，因为 `zip(range(10000, 15000), f)` 只改变编号，文件仍从首行读取。

**完美采样。** 每条候选边从 2 次 `exp` 和 1 次除法化简为 1 次 `exp` 和乘加。单线程吞吐提高 13%～25%，中文、英文和代码分别为 29.8、10.2、9.7 MB/s，是 SP 0.2.3 全路径采样的 4.4～6.0 倍。

### 文档与示例

- `README` 和中英文使用指南（`docs/guide.md`、`guide_en.md`）改用 4 个不同句子演示 `['今天', '天气', '不错']` 的切分，替换 `* 50` 的重复句示例，解释上下文多样性对 BNLM 的影响。
- 中英文 `algorithm`、`implementation` 和 `benchmarks` 补充修复前后及开关 `ensure_unicode` 的对照数据。

### 构建与发布

- CI 统一设置 `MACOSX_DEPLOYMENT_TARGET=11.0`，移除 `setup.py` 中硬编码的 `-mmacosx-version-min=10.14`，修复 macOS 15 Intel 环境的 `delocate-wheel` 失败。
- Windows 预编译 wheel 面向 `AMD64`。因 `delvewheel repair` 报错，移除实验性的 `win_arm64` 交叉编译。
- 推送 `v*` 标签时自动发布到 PyPI，设置 `skip-existing: true` 以跳过已发布文件。

</details>

## [0.8.0] - 2026-11-28

训练与分词迁移到内置 C++17 引擎，移除 `pyahocorasick` 和 `Cython`。该版支持 Python 3.8～3.14，运行时依赖 `numpy` 和 `tqdm`，源码构建需要 C++17 编译器。

<details>
<summary>完整更新记录</summary>

### 核心引擎与依赖

- **分词。** 异或寻址的双数组 Trie 替代 Aho–Corasick 自动机。引擎用一级根节点直连表和独立的 `fwd_score` 数组，分开扫描主体与尾部，回溯时直接输出 token ID。确定性 Viterbi 与完美采样共用编译期模板，采样使用 `SplitMix64` 和水塘采样。
- **训练。** 释放 GIL 后，单生产者和多消费者通过有界队列交换批次。1～7 阶字节 N-gram 打包成 `uint64_t` 键，存入开放寻址哈希表。线程局部缓冲区分批合并到 256 个分片。BNLM 在寄存器中递推状态，剪枝用双数组 Trie 并行重切分。不同线程数的训练结果一致。

### 性能对比（96 MB 开源混合语料，50k 词表，32 并发，对比 `0.6.3`）

- 训练耗时从 75.38 秒降至 3.14～3.60 秒（约 20.9 倍加速），进程树峰值内存从 42.4 GB 降至约 890 MB（约为原来的 1/48）。相同参数下，两版混合 B/Tok 均为 4.410。
- 中文单线程吞吐从 3.9 提升到 57.1～60.3 MB/s（约 14.6 倍），中文长文达 79.5 MB/s。32 线程零拷贝 NumPy 接口 `encode_batch_flat` 在中英代码三域达到 610～657 MB/s。

### 新增功能

- **模型存储。** 新增 `.bpk` 二进制格式（`BPC20002`），默认通过 `mmap` 零拷贝加载，50k 词表约需 1.55 ms。支持 `pickle`、`save_pretrained` 和 `from_pretrained`。
- **特殊符号。** `atomic` 与 `special` 分别控制整体匹配和特殊符号属性。`AddedToken` 支持 `lstrip` 和 `rstrip`。训练时可用 `special_tokens` 预留固定 ID，注册遇到 ID 冲突时整批回滚。
- **匹配策略。** `allowed_special`、`disallowed_special` 和 `split_special_tokens` 控制哪些特殊符号可以整体匹配、拒绝或拆分，供调用方防范控制符注入。
- **下游管线。** `TemplateProcessor` 支持单句和句对，`FIMProcessor` 支持 PSM 和 SPM 顺序。对话模板可使用 Jinja2 或可调用对象，`{% generation %}` 可标记监督微调中的回答区域，输出 `assistant_masks`。
- **结构化输出。** 支持与 NFC 对齐的字符和字节偏移、左右截断、`stride` 滑窗、填充及 `pad_to_multiple_of`、`attention_mask` 和 `token_type_ids`。可输出 NumPy 数组与 PyTorch 张量，提供多线程 `encode_batch`、`tokenize_batch` 和零拷贝 `encode_batch_flat`。
- **流式解码。** `IncrementalDecoder` 和 `decode_stream` 在逐 token 生成时缓存末尾未拼齐的 UTF-8 字节。
- **格式导出。** `to_hf_tokenizer` 和 `convert_to_hf` 支持 Hugging Face `tokenizer.json`，`to_transformers` 生成 `PreTrainedTokenizerFast`，`convert_to_sentencepiece` 导出 SentencePiece 模型。

### 基准、测试与文档

- 新增 `docs/run_benchmark.py`，用 Hugging Face 上的中英文维基百科和 GitHub Python 语料复现基准。
- 建立 10 套测试，覆盖 51 组参数组合、13,000 轮模糊测试、完美采样分布检验和 SHA256 回归锚点。增加 ASan + UBSan、LSan、TSan 压测脚本。
- `README`、`guide`、`algorithm`、`implementation`、`benchmarks` 和 `tests/README` 提供中英文版。通过 `cibuildwheel` 构建跨平台 wheel，通过 OIDC 自动发布到 PyPI。

</details>
