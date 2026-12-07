[中文|[English](CHANGELOG_en.md)]

# 更新日志（Changelog）

本文件记录 BytePiece 自 **`0.8.0`** 起的版本变更（最新版本在最上方）；后续新版本均在此追加，`0.6.3` 及更早版本的历史请查阅 Git 提交记录。

---

## [0.9.3] - 开发中（Unreleased）

### 格式与序列化
- **JSON 与 `.bpk` 统一保留原始整数频数，双向严格无损互转**：`Tokenizer.save('x.json')` 第三列恢复为训练/剪枝得到的**原始整数频数**（与 `0.6.3`～`0.9.1` 的 `.model` 格式一致，便于人工查阅词频）；`.bpk` 二进制升级为 `version 3`，在对数得分表后紧跟 `uint64_t` 原始频数表（80k 模型仅增加约 0.64 MB，读取端保留对旧版 `version 2` `.bpk` 的兼容）。无论从 `Trainer`、`.bpk`、`pickle` 还是 JSON 导出，词表文件完全一致，`JSON ↔ BPK` 往返后的词片、ID、频数与对数得分**严格逐位一致**（加载统一按 `math.log(c) - math.log(sum(c))` 归一化，消除 `exp → log` 往返误差）；新增 `Tokenizer.piece_count(piece)` 查询原始频数（无频数时返回 `0`）。仅当从浮点权重或无频数旧 `.bpk` 构建时，JSON 第三列回退为归一化概率，新旧 `.model` / `.json` 文件均无缝兼容。

---

## [0.9.2] - 2026-12-07

### 算法与训练
- **自适应 BNLM 频次阈值（`Trainer(min_count='auto')`，新默认）**：基于 BNLM 候选生成的信噪权衡、N-gram 存活标度 $`D(N_0, m) \propto N_0^a / m^b`$ 与 Heaps 词表律 $`K \propto D^c`$，在第一遍 N-gram 统计后零额外扫描地自动确定无参数阈值 $`m = \mathrm{round}\big(\max(2, \sqrt{N_0 / K})\big)`$（推导见 [algorithm.md](algorithm.md) 3.3 节及[博客解读](https://kexue.fm/archives/12042)）：
  - **多规模多领域稳定降低 BPB**：在 96 MB～3.65 GB 的混合语料（50k/100k/200k）、中/英/日/俄/数学/代码单域，以及 10 GB 留出验证（一次导出 50k～200k）上，`BPB` 较旧默认 `min_count=2` 全面下降 **0.49%～2.61%**；14 组精确实跑相对各任务实测最优点的平均遗憾仅 **0.040%**；
  - **提速降内存且无需手工调参**：同口径开源基准（96 / 300 / 900 MB）下，较 `0.9.1` 训练提速 **33% / 35% / 28%**（**5.65 / 12.72 / 39.99 秒**）、峰值内存降低 **11% / 24% / 15%**，三档混合 `B/Tok` 全面提升（**4.661 / 4.659 / 5.276**）；小语料自动退化为 `2`。
- **剪枝阶段彻底移除 `min_count` 截断**：候选词按频次二分粗筛回流至 $`4K_{\max}`$ 后，不再做 `min_count` 底线过滤，直接执行去冗（Wasted Pieces 消除）并切换到精确删除熵损 $`\Delta\mathrm{NLL}`$ 精选。`min_count` 语义由此澄清为**仅控制 BNLM 的 N-gram 最低频次**；`_core.prune` 同步移除 `min_count` 参数。回归测试锚点全部改为开源语料切片（不再依赖非公开的悟道 10k）。

---

## [0.9.1] - 2026-12-05

### 算法与训练
- **统一二分渐进剪枝（替代旧的单次 `min_count` 硬切 + 4 轮等比熵损剪枝）**：将“频次预筛”与“精确删除熵损截断”融合为唯一一条候选词数逐轮减半的收缩轨迹——先从频次 $`\ge 2`$ 起步回流一次；当候选词数 $`n > \max(256, 4K_{\max})`$ 时，每轮按当前频次保留前一半并回流被删词计数（频次分位阈值随语料规模与目标预算自适应上升，冗余项吸不到计数故中间轮免去冗）；首次进入 $`4K_{\max}`$ 以内时执行 `min_count` 底线过滤与完整去冗；随后按精确删除熵损 $`\Delta\mathrm{NLL}(w)`$ 逐轮减半并回流去冗，直至目标尺寸 $`K`$。开启边界校准时同时作用于初版校准词表 $`V_0`$ 与最终候选池，训练结果不再与 `0.9.0` 逐位对齐：
  - **开源混合语料全面降低 BPB**：96 MB（50k）/ 300 MB（50k）/ 900 MB（100k）混合 `BPB` 分别由 `2.7987 / 2.7657 / 2.6254` 降至 **`2.7493 / 2.7270 / 2.5634`**（**-1.77% / -1.40% / -2.36%**）；900 MB 档 `B/Tok` 同步提升至 **5.276（+0.48%）**，96 MB / 300 MB 档以约 0.35%～0.69% 的等权 `B/Tok` 微调换取更优概率分布；96 MB 上以 `[200k, 100k, 50k]` 一次校准多档导出时，50k 档 `B/Tok` **4.6815**、`BPB` **2.7486**，双指标均优于单训 50k；
  - **单域与 10 GB 大规模验证**：300 MB 非维基单域（中/英/日/俄/数学）`BPB` 全部下降 **1.02%～6.55%**，其中 4 域 `B/Tok` 与 `BPB` 双升；10 GB 四档导出 `[50k, 100k, 150k, 200k]` 全部双升（`BPB` 下降 **0.56%～1.90%**）；
  - **关闭边界校准的消融验证**：经典两遍模式下，`0.9.1` 相比 `0.9.0`（等价 `0.8.3`）在 96 / 300 / 900 MB 混合语料上 `B/Tok` 提升 **4.70% / 3.02% / 6.61%**、`BPB` 下降 **5.95% / 4.67% / 6.96%**，两遍 `BPB` 已低于 `0.9.0` 开校准的三遍结果；单域最高提升压缩率 **24.4%**、降低 `BPB` **13.0%**（详见 `benchmarks` 3.4 节）；
  - **训练开销**：更多频次回流轮次增加工作量，单次建 Trie 复用减少重复建表；完整耗时取决于语料和词表预算，应按同一测试入口比较。模型格式与解码、采样算法不变。

### 优化与工程加固
- **修复批量临时输入生命周期**：`Utf8Text` 持有输入缓冲区所属对象的强引用，防止生成器产出的临时 ASCII / bytes 在批量解码前被释放；不复制输入文本，覆盖普通批量、Flat 与采样路径。
- **训练期 Trie 与剪枝热路径优化**：剪枝直接复用标准 `DoubleArrayTrie` 构建，每次剪枝只建一次拓扑，后续删词仅停用终结节点并重编号 ID，词频变化时以 $`O(|V|)`$ 原地刷新分数，去冗与熵损计算共用该结构；熵损排序改为 `nth_element + 半程 sort`，稠密累加仅在每线程更新足够密集（`items.size() >= vocab.size() * n_threads`）时启用，避免大候选池下数百 MB 的稀疏清零开销。
- **Chat 模板编译缓存**：按模板内容最多缓存 32 个编译结果，避免重复解析同一 Jinja2 模板；消息、动态参数和渲染结果不进入缓存，保持沙箱、回答掩码与序列化行为。
- **小词表单字节闭合保底**：当 `max_vocab_size` 小于 `259 + 预留特殊符号数` 时，学习词数预算统一保底为 256 个单字节，杜绝极限小词表裁掉高位单字节导致 UTF-8 无法闭合编码的边界情况。

---

## [0.9.0] - 2026-12-04

### 算法与训练
- **BNLM 引入显式边界校准（BOW/EOW Calibration，`boundary_calibration=True` 默认开启）**：针对经典 BNLM 将合法转移恒置 $`T_{u,v}=0`$、词首发射分使用全局无条件字节频率 $`\log p(c_i)`$ 所导致的跨词短语粘连与词表长不满问题，借鉴 Goldwater et al. (2006) 式 (4) 的词结束生成模型与层级回退思想：
  - **生成式修正**：保持 $`n`$ 状态 Viterbi 递推不变，将 $`E(i,0)`$ 修正为词首字节分布 $`\log p_{\text{bow}}(c_i)`$，并将切刀/延续转移分别修正为 $`\log q(h_u)`$ 与 $`\log(1-q(h_u))`$；
  - **跨模型解析校准**：先运行经典两遍 BNLM 并剪出最大目标尺寸的初版 Unigram 词表 $`V_0`$，在 $`V_0`$ 上直接解析估计带 Dirichlet 先验的 BOW 分布与**层级后缀回退平滑**的 EOW 概率 $`q(h)`$（无需额外扫描语料，避免首轮碎片自举的正反馈偏差），随后进行第 3 遍重切分生成高质量候选池；
  - **压缩率与 BPB 同步大幅改善**（开源留出集，对比 `0.8.3`）：96 MB（50k）混合 `BPB` **2.9629 → 2.7987（-5.54%）**、混合 `B/Tok` **4.365 → 4.627（+6.0%）**；300 MB（50k）`BPB` **2.8943 → 2.7657（-4.44%）**；900 MB（100k）`BPB` **2.7904 → 2.6254（-5.91%）**、`B/Tok` **4.923 → 5.251（+6.67%）**；32 MB 非维基单域语料（中/英/日/俄/数学/竞赛代码）`BPB` 下降 **7%～17%**、压缩率提升 **11%～26%**，彻底解决单域语料“词表长不满”短板（如竞赛代码长满 50k，`B/Tok` **5.21 → 6.55**）；10 GB 四档（50k～200k）`BPB` 分别下降 **2.29% / 3.91% / 4.79% / 5.58%**（200k 达 **2.4954**，压缩率 **5.558 → 5.837**）；
  - **训练开销与推理零改动**：96 MB 训练 **6.66 秒**（峰值内存 **910 MB**）；支持以最大档词表校准一次后一键导出多尺寸词表（96 MB / 300 MB 导出 50k 仅损失 0.15%～0.22% BPB）；最终模型仍为纯 Unigram 词表，推理速度、模型格式与完美采样完全不变；传入 `boundary_calibration=False` 时与 `0.8.3` 训练结果逐位一致。
  - **SP 基线公平性扩展（默认配置与压缩调优并列对比）**：经超参消融排查，`docs/run_benchmark.py` 默认同时评测 SP **默认切分配置**（`sp_unigram_default` / `sp_bpe_default` / `sp_bpe_raw_default`）与**压缩调优配置**（`sp_unigram` / `sp_bpe` / `sp_bpe_raw`，启用 `split_by_unicode_script=False, split_by_number=False, allow_whitespace_only_pieces=True, max_sentencepiece_length=36, treat_whitespace_as_suffix=True`）。压缩调优使 SP-BPE 混合压缩率提升 31%、SP-Unigram 提升 36%；调优后 SP-BPE-Raw 在等权压缩率上反超 BytePiece（96 MB `4.892 vs 4.627`），SP-Unigram 在单域小语料 BPB 上领先；BytePiece `0.9.0` 在 96 MB～900 MB 混合语料上保持**混合 BPB 第一（`2.7987 / 2.7657 / 2.6254`）**，且训练比调优 SP-Unigram 快 **12.4～21.9 倍**、峰值内存低 1.5～6.8 GB。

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

---

## [0.8.3] - 2026-11-30

### 算法与训练
- **词表截断升级为“精确删除熵损”准则（$`\Delta\mathrm{NLL}`$）**：去冗后超出 `max_vocab_size` 的截断不再按裸频次一刀切，而是对每个候选词在禁用自身整词边的约束下求最优替代切分，精确计算删除该词（含子词频次转移与全局重归一化）导致的总 NLL 增量 $`\Delta\mathrm{NLL}(w)`$，按收益降序分 4 轮几何步长截断并逐轮回收频次：
  - **BPB 全规模下降**：96 MB（50k）混合 BPB **2.9798 → 2.9629（-0.57%）**；300 MB（50k）**2.9311 → 2.8943（-1.26%）**；900 MB（100k）**2.8069 → 2.7904（-0.59%）**；10 GB 50k～200k 四档分别下降 **2.21% / 1.48% / 1.13% / 0.91%**（50k 达 **2.8103**），中、英、代码三域全部同步改善；
  - **槽位利用率与耗时**：分轮回收消除了连带冗余，各档实际词表精确用满（如 50,000 / 100,000）；96 MB 训练 **3.14 秒**（峰值内存 **957 MB**），300 MB **7.82 秒**，900 MB **22.65 秒**；
  - **指标权衡说明**：该准则以最小化 BPB 为最高优先级，会让少量名额从“子词极便宜的短符号对”（如 `'= '`）转向“子词较贵的长词”，因此等权压缩率（`B/Tok`）较 `0.8.2` 略有回调（96 MB 混合 4.467 → 4.365，900 MB 5.019 → 4.923），仍显著高于所有对比基线；
  - **回归锚点修正**：更正 `test_regression.py` 旧词表推理锚点 `LEGACY_SHA256`（`0.8.2` 中间提交误记为 `std::log` 路径哈希，现恢复为 JSON 加载 `np.log` 路径的 `477be14c...`，仅差 `ppp` 1 ULP 平局）。

### 优化与简化
- **剪枝与加载精简提速**：`retokenize_counts` 与 `deletion_costs` 共用 `build_unigram_trie`，微型 DP 统一 Trie 步进循环并精简回溯缓冲，修复 `target+1` 近目标空转；`TokenizerCore::init` 去除重复 Trie 初始化（200k JSON 加载提速约 14%）；特殊符号索引改用透明比较器 `std::map`，按 `string_view` 零堆分配查找；移除被 Python 遮蔽的 C++ `get_special_tokens`。
- **测试自包含与交叉验证**：`test_special_fix.py` 移除无断言的 `tiktoken` 打印对照；`test_audit_round2.py` 新增精确删除熵损的纯 Python 数学参考实现逐位对照（覆盖重复子词、`target+1` 边界、超长词与多档导出）。

### 评测体系与文档
- **确立压缩率 + `BPB` 双指标评测标准**：等权压缩率统一以 **`B/Tok`（Bytes-Per-Token，越高越好）** 为表头单位，并新增交叉熵码长 **`BPB`（Bits-Per-Byte，表头单位 `Bit/B`，$`-\frac{1}{L}\sum_i \log_2 p(w_i)`$，越低越好）**。`docs/run_benchmark.py` 对所有可训练模型（Unigram 与 BPE）自动输出留出集压缩率与 BPB（随机采样模式不计 BPB；无公开训练语料的 `tiktoken` 仅评压缩率）：
  - **Unigram 模型**：读取生成对数概率，剔除哨兵分数为 `0.0` 的特殊 token 与 SP `<0xXX>` 占位符后统一做 $`\ln Z`$ 重归一化（消除 SP/HF 剪枝截断后的未归一化惩罚），并严格对齐 SP 内部 `<unk>` 逐字符代价；
  - **BPE 模型**（`sp_bpe`、`sp_bpe_raw`、`hf_bpe`）：训练计时外扫描训练集拟合 token 分词频次（一阶经验熵），对零频次“幽灵 token”施加 `min_logprob - 10` 惩罚并输出诊断统计；
- `benchmarks` 与 `README` 中英文档全面接入双指标对比（含 BPE 与 Unigram 的压缩率/BPB 背离分析、英文排名反转分析）、10 GB 语料 50k～200k 词表规模效应、900 MB 保留 `\n` 的公平 SP BPB 数据，以及开放词表 `<unk>` 与归一化敏感度审计（`algorithm` 同步补充字节级闭合概率模型说明）。

---

## [0.8.2] - 2026-11-29

### 算法与压缩率
- **解除换行硬边界，训练状态汇聚滑窗 + 推理整段精确解码**：
  - **跨行成词**：换行符 `\n` 不再作为强制分块边界，与普通字节一样参与统计与切分，`:\n    `、`\n    if ` 等跨行结构自然成词，消除了旧版大量“行尾字符 + `\n`”碎片词及缩进粘连问题。
  - **训练滑窗**：不再预切长文，由 BNLM 内部 8 KB 窗口将 `ord` 个状态同步回推至汇聚点与词首后提交（未汇聚自动翻倍重算），基于马尔可夫无后效性保证与无窗 BNLM 数学等价，`routes` 锁死在约 48 KB/线程。
  - **推理整段精确解码**：采用 512 B 环形分数缓冲 + 1 字节长度回溯（`max_len > 255` 自动回退 4 字节节点），直接整段解码（仅 >1 GB 极端单段退回滑窗防 `int32_t` 溢出），确定性与随机分词均严格等于全长无界解；旧版词表编码与 `0.6.3` 逐比特一致。无换行超长文本的 DP 工作内存由 `0.8.1` 的 12 字节/字节降至 **1 字节/字节**（64 MB 长串由 768 MB 降至 **64 MB**），单线程吞吐达 **126.4 MB/s**。
  - **实测提升**（开源中英代码 1:1:1 混合语料，32 线程，对比 `0.8.1`）：96 MB（50k）混合压缩率 **4.417 → 4.467 B/Tok（+1.13%）**，代码 **4.731 → 4.820（+1.9%）**，训练 **3.77 秒 / 930 MB**；300 MB（50k）训练约 10 秒 → **8.20 秒**，混合压缩率 **4.532 → 4.618（+1.9%）**，代码 **4.980 → 5.148（+3.4%）**；900 MB（100k）训练 **24.36 秒**，混合压缩率 **5.019**。单线程确定性分词中/英/代码 **53.6 / 26.5 / 33.8 MB/s**（宿主机约五成背景负载下实测，空闲时中文约 60 MB/s）；随机分词（`alpha=0.2`）中/英/代码 **28.8 / 9.6 / 8.9 MB/s**，整段全长保持精确玻尔兹曼采样与跨线程可复现性。

### 优化与简化
- **统一缺失 N-gram 惩罚值为 `-1000.0`**：取消按 `ensure_unicode` 区分 `-1000.0` 与 $`-\infty`$ 的分支，无论 `ensure_unicode` 开关如何，查表缺失的 N-gram 统一取 `-1000.0`。当 `ensure_unicode=False` 时，单字节重开始终优于跨缺失延续（即使计入高阶上下文损失，在任何实际语料规模下也远小于 1000），因此训练结果与 `0.8.1` 完全一致；提取为具名常量 `MISSING_NGRAM_PENALTY`，简化了 `ShardedNGramModel::lookup` 与 `bnlm_count_chunk` 的实现。
- **流水线与导出精简**：训练批次增加 4 MB 字节上限（`kBatchBytes`），防止大文档语料下队列内存膨胀；移除未在内部使用的遗留辅助函数 `normalize`；HF 导出（`to_hf_tokenizer`）移除 `\n+` 预切分，仅保留无正则 `ByteLevel`。

---

## [0.8.1] - 2026-11-28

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

---

## [0.8.0] - 2026-11-28

### 核心引擎与依赖
- **全面迁移至内置 C++17 引擎**，**彻底移除 `pyahocorasick` 与 `Cython` 依赖**，运行时仅依赖 `numpy` 与 `tqdm`，源码构建仅需 C++17 编译器（支持 Python 3.8～3.14）。
- **分词引擎**：以异或寻址的**双数组 Trie（Double-Array Trie）**替代旧版 AC 自动机，采用 L1 根节点直连表、独立 `fwd_score` 数组、主/尾分区扫描与零拷贝回溯直接输出 token ID；确定性 Viterbi 与完美采样共用编译期模板（`SplitMix64` + 水塘采样）。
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
