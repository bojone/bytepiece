[首页](../README.md) · [使用指南](guide.md) · **算法原理** · [代码实现](implementation.md) · [性能基准](benchmarks.md) · [更新日志](CHANGELOG.md) &nbsp;|&nbsp; **中文** / [English](algorithm_en.md)

# BytePiece 算法数学原理

BytePiece 是一个基于字节（Byte-based）的 Unigram 分词器。它的核心设计包含三部分：**以 UTF-8 字节为基本单元**、**以最大概率路径（Viterbi）进行分词**、**以自下而上的 Grow-and-Prune 最小熵算法进行无监督训练**。此外，它还提供了一种与 Subword Regularization 等价的线性复杂度随机分词算法（完美采样）。

本文档系统介绍这些组件的数学推导与性质。对应的代码实现解析见 [implementation.md](implementation.md)。

---

## 1. 基本单元与预处理

### 1.1 为什么选择字节（Byte）

设输入文本的 UTF-8 编码为字节序列 $`\boldsymbol{c} = (c_1, c_2, \dots, c_l)`$，其中 $`c_i \in \{0, 1, \dots, 255\}`$。以字节为基本单元有两个关键优势：

1. **无 OOV 与无损重构**：词表中固定包含全部 256 个单字节 token，任何输入都能被切分并逐字节无损还原；不同字节的信息熵相对均匀，避免了字符级（Char-based）建模中“一个汉字与一个英文字母表面长度相同、信息量却相差 2～3 倍”的偏置。
2. **语言无关**：不依赖空格、标点或特定语言的正则规则来定义“词”，完全由语料的统计规律驱动。

### 1.2 归一化与分块策略

在训练和分词前，文本统一先做 **NFC 归一化**（$`x \mapsto \mathrm{NFC}(x)`$），保证组合字符（如 `e` + `\u0301` 与 `é`）有一致的编码。

**换行符 `\n` 不具有任何特殊边界地位**，与空格、标点一样作为普通字节参与统计与切分，`:\n    `、`\n    ` 等跨行结构可自然合并为单个 token。训练与推理按各自的最优性质处理长文本：

- **推理：整段精确解码**：确定性与随机分词均直接对特殊符号之间的整段纯文本做无界 DP（仅对超过 1 GB 的极端单段退回 1 GB 回溯滑窗，防止索引溢出并封顶回溯内存）。由于每个起点只向其后 $`L_{\max}`$ 字节（最长 token 长度）松弛，前向分数只需 $`\mathcal{O}(L_{\max})`$ 的环形缓冲，回溯表仅占 1 字节/字节；因此常规长度文本的确定性切分严格等于全局最优 Viterbi，随机切分严格等于全长玻尔兹曼采样，不存在窗口边界近似。
- **训练：整段精确单遍解码（16 MiB 安全封顶）**：除文档边界与 `isolate_digits` 外不做任何正则或空白预切分。每轮全语料 Viterbi 与推理共享完全一致的整段精确解码器——对一切常规文档（$`\le 16`$ MiB）一次解完、无窗口边界近似；仅对极端超长单段（$`\gt 16`$ MiB）按安全上限回退到距末尾至少 $`L_{\max}`$ 字节处分块并在块边界无缝衔接相邻 token 对，兼顾理论严格性与多核内存安全。

此外有两个可选的训练约束：

- **`ensure_unicode`（默认开启）**：在 Grow 阶段启用 **6 态 UTF-8 合法前缀门控**（见 3.2 节），允许 2～4 字节字符沿合法字节前缀逐轮闭合，同时禁止一切跨字符残字节拼接，并在进入 Prune 阶段前将极少数未闭合过渡前缀的频次守恒回流至单字节，从而保证所有多字节 token 都是合法的独立 Unicode 字符串。
- **`isolate_digits`（默认关闭）**：将所有十进制数字单独作为最小分块单位，使词表中不会出现包含多位数字或数字与文字混合的 token。

---

## 2. 分词算法：Unigram 模型与 Viterbi Decoding

### 2.1 最大似然目标

设词表为 $`V`$，每个 token $`w \in V`$ 具有概率 $`p(w)`$（训练中由归一化频次估计）。对于字节序列 $`\boldsymbol{c} = c_1 c_2 \cdots c_l`$，记其所有可能切分方案的集合为 $`\Omega(\boldsymbol{c})`$。Unigram 分词选择联合概率最大的切分方案 $`\boldsymbol{w} = (w_1, w_2, \dots, w_k)`$：

$$\boldsymbol{w}^{\ast} = \mathop{\arg\max}_{\boldsymbol{w} \in \Omega(\boldsymbol{c})} P(\boldsymbol{w}) = \mathop{\arg\max}_{(w_1,\dots,w_k)} \prod_{i=1}^{k} p(w_i)$$

从信息论角度看，$`-\log P(\boldsymbol{w}) = \sum_i [-\log p(w_i)]`$ 正是该切分方案在概率模型下的编码码长（最小描述长度），因此最大化联合概率等价于**最小化交叉熵码长（BPB）**，也与大语言模型的最大似然训练目标一致。

**字节级闭合性**：由于全部 256 个单字节始终在词表内且共同参与归一化（$`\sum_{w \in V} p(w) = 1`$），任意字节串均可被切分，无需 `<unk>`。因此 BytePiece 在整个字节串空间上定义了**严格归一化的完备概率模型**；相比之下，开放字符集的 Unigram 模型需为无穷未知字符集合额外引入 $`P(\langle\text{unk}\rangle) \cdot Q(w \mid \langle\text{unk}\rangle)`$ 近似，若将集合概率直接视为单个未知字的概率，会导致总概率泄漏（$`\gt 1`$）。

### 2.2 动态规划求解

在对数空间下，令 $`s(w) = \log p(w)`$（若 $`w \notin V`$，则 $`s(w) = -\infty`$）。记 $`S^{\ast}(e)`$ 为前缀 $`c_1 c_2 \cdots c_e`$ 的最优切分得分，$`S^{\ast}(0) = 0`$，则有递推式：

$$S^{\ast}(e) = \max_{0 \le s < e} \Big[ S^{\ast}(s) + s(c_{s+1} \cdots c_e) \Big]$$

同时记录取得最大值的起点 $`r(e) = \arg\max_s [\cdots]`$，从 $`e = l`$ 回溯即可还原最优切分。若词表中最长 token 的字节数为 $`L_{\max}`$，利用 Trie 或双数组 Trie 在每个起点扫描所有在词表中的前缀匹配，总时间复杂度为 $`\mathcal{O}(l \cdot L_{\max})`$，关于文本长度 $`l`$ 是严格线性的。

**平局规则**：当多种切分得分严格相等时，在同一终点 $`e`$ 处优先保留**更长**的 token（对应更小的起点 $`s`$，即使用严格大于 `>` 更新最大值）。

---

## 3. 训练算法：Grow-and-Prune

BytePiece 采用基于[《最小熵原理（二）：“当机立断”之词库构建》](https://kexue.fm/archives/5476)的两阶段 **Grow-and-Prune**（先批量生长、再精细剪枝）无监督训练算法：**Grow 阶段**从 256 个单字节起步，按 $`1.5\times`$ 几何步长经多轮全语料 Viterbi 切分与合并熵损批量吸收新词；**Prune 阶段**在词表越过目标门槛后，按文档级留一法（LOO）删除熵损精准清理过渡碎片与过拟合长词，导出最终词表。整个流程不依赖任何人工正则预切分，也没有频次截断阈值需要手工调参。

![BytePiece 1.0.0 全阶统一 Grow-and-Prune 训练架构](assets/architecture.svg)

为便于对照，下文统一记：词表为 $`V`$，词片 $`w, u, v \in V`$ 在全语料中的出现次数为 $`C_w`$，在第 $`d`$ 篇文档中的出现次数为 $`C_{d,w}`$，全语料切分后的总 token 数为 $`T = \sum_{x \in V} C_x`$，原始 UTF-8 总字节数为 $`B`$，并记 $`\phi(x) = x \ln x`$（约定 $`\phi(0) = 0`$）。

### 3.1 Grow 阶段目标：1 阶合并熵损

用当前第 $`r`$ 轮词表 $`V_r`$（初始 $`V_0 = \{0, 1, \dots, 255\}`$）对全语料做确定性全局 Viterbi 切分后，以频率估计概率 $`p(x) = C_x / T`$，全语料的 1 阶经验负对数似然（NLL，以自然对数计，单位：nat）为：

$$\mathrm{NLL}_1(V_r) = -\sum_{x \in V_r} C_x \ln \frac{C_x}{T} = T \ln T - \sum_{x \in V_r} C_x \ln C_x = \phi(T) - \sum_{x \in V_r} \phi(C_x)$$

将上式除以常数 $`B \ln 2`$ 即得每字节交叉熵 $`\text{BPB-1}`$（单位：bit/byte），因此最小化 $`\mathrm{NLL}_1`$ 严格等价于最小化 $`\text{BPB-1}`$。

在当前切分流上，统计所有相邻 token 对 $`(u, v)`$ 的共现次数 $`C_{uv}`$（当 $`u = v`$ 时，对连续相同 token 段采用不重叠配对计数，如 `aaa` 记 1 次、保证 $`2 C_{uu} \le C_u`$）。假设将 $`(u, v)`$ 合并为一个新词 $`w = u \circ v`$，有效合并次数为 $`f = \min(C_{uv}, C_u, C_v)`$（当 $`u = v`$ 时为 $`f = \min(C_{uu}, \lfloor C_u / 2 \rfloor)`$）。合并后：
- 总 token 数由 $`T`$ 减少为 $`T - f`$；
- 新增词 $`w`$ 的频次为 $`f`$；
- 原词频次分别变为 $`C_u - f`$ 与 $`C_v - f`$（当 $`u = v`$ 时，$`C_u`$ 变为 $`C_u - 2f`$）。

其余词的频次不变，因此合并带来的 1 阶 NLL 下降量（合并熵损，$`\Delta\mathrm{NLL}_{\text{merge}}(u, v) = \mathrm{NLL}_1(V_r) - \mathrm{NLL}_1(V_r \cup \{w\})`$）可以精确写成：

$$
\Delta\mathrm{NLL}_{\text{merge}}(u, v) = \phi(T) - \phi(T - f) + \phi(f) - \begin{cases}
\phi(C_u) - \phi(C_u - f) + \phi(C_v) - \phi(C_v - f), & u \neq v \\
\phi(C_u) - \phi(C_u - 2 f), & u = v
\end{cases}
$$

为了看清上式的统计直觉，在通常满足的 $`f \ll C_u, C_v \ll T`$ 条件下，对 $`\phi(x) = x \ln x`$ 作一阶泰勒展开 $`\phi(x) - \phi(x - f) \approx f \phi'(x) = f(\ln x + 1)`$，分别代入 $`T, C_u, C_v`$ 三项（常数项 $`1 - 1 - 1 = -1`$）：

$$\Delta\mathrm{NLL}_{\text{merge}}(u, v) \approx f(\ln T + 1) + f \ln f - f(\ln C_u + 1) - f(\ln C_v + 1) = f \left(\ln \frac{f \cdot T}{C_u C_v} - 1\right) = f\big(\mathrm{PMI}(u, v) - 1\big)$$

其中 $`\mathrm{PMI}(u, v) = \ln \frac{p(u, v)}{p(u)\, p(v)} = \ln \frac{f \cdot T}{C_u C_v}`$ 是相邻对 $`(u, v)`$ 的**点互信息（Pointwise Mutual Information）**，衡量 $`u`$ 与 $`v`$ 的共现紧密程度远超独立随机组合的倍数。这正是[《最小熵原理（二）：“当机立断”之词库构建》](https://kexue.fm/archives/5476)的核心结论——合并熵损天然自带“频次 $`f`$ 与凝聚度 $`\mathrm{PMI} > 1`$”双重门控：词内部强绑定的字节/字对自动获得高正分，跨越词边界的松散共现对（$`\mathrm{PMI} < 1`$）自动得到负分被拒之门外，因此无需任何人工正则预切分即可自动发现完整词语与跨行缩进结构。

### 3.2 Grow 阶段流程：几何生长与 6 态 UTF-8 合法前缀门控

设传入的各目标词表尺寸（扣减 `<pad>`、`<bos>`、`<eos>` 及训练期预留特殊符号后）为 $`K_1, K_2, \dots`$，各自的过冲门槛为 $`K_{\text{grow}, i} = \lceil 1.5 K_i \rceil`$（纯单字节档 $`K_i \le 256`$ 直接由第 0 轮单字节频次导出），最大门槛为 $`K_{\text{grow}} = \max_i K_{\text{grow}, i}`$。算法从 $`V_0`$ 出发沿固定 $`1.5\times`$ 几何轨迹迭代生长（不因具体 $`K_i`$ 中途截断步长），直到首次满足 $`|V_r| \ge K_{\text{grow}}`$：

1. **第 0 轮（256 单字节稠密统计）**：不执行 Viterbi，直接单遍扫描原始字节流，用 $`256 \times 256`$ 稠密计数表求得全部 2 字节相邻对的频次与 $`\Delta\mathrm{NLL}_{\text{merge}}`$，选出前 256 个最高收益对加入词表（规模达 512）。
2. **第 $`r`$ 轮（$`|V_r| < K_{\text{grow}}`$，批量几何步长 $`g = 1.5`$）**：
   - 用当前词表对全语料执行**单遍全局 Viterbi 解码**，在同一遍扫描中同步累加每个词的频次 $`C_x`$ 与所有相邻对频次 $`C_{uv}`$；
   - 清理本轮 Viterbi 下频次归零的“幽灵”多字节词（即已被更优切分完全遮蔽、一次未被切出的词片），得到存活词表 $`V_r^{\text{alive}}`$（将其记入已尝试集合不再重复添加；因其在任何相邻对中均未出现，直接移除不影响本轮统计）；
   - 将满足 $`\Delta\mathrm{NLL}_{\text{merge}}(u, v) > 0`$ 且拼接长度 $`|u| + |v| \le L_{\max}`$ 的候选对按合并熵损、共现频次与字节字典序确定性降序排列，取前 $`\max(|V_r^{\text{alive}}| + 1, \lfloor 1.5 |V_r^{\text{alive}}| \rfloor) - |V_r^{\text{alive}}|`$ 个尚未尝试过的新词加入词表（不对 $`K_{\text{grow}}`$ 做硬截断）。
3. **6 态 UTF-8 合法前缀门控（`ensure_unicode=True`）**：
   多字节 UTF-8 字符（3 字节汉字、4 字节 Emoji）通过两两合并必然经历 2 字节或 3 字节的过渡前缀（例如汉字“中”的 UTF-8 编码为 `E4 B8 AD`，须经历 `E4` $`\to`$ `E4 B8` $`\to`$ `E4 B8 AD`）。为了既允许合法字符逐轮闭合、又彻底封杀跨字符残字节拼接（如 `续字节 + 合法字` 或 `合法字 + 半截字`），算法为每个词片预计算 6 态标记 $`k(w) \in \{0, 1, 2, 3, 4, 5\}`$：
   - $`k = 0`$（`COMPLETE`）：合法完整 UTF-8 串（含 ASCII 与完整多字节字符/词）；
   - $`k = 1`$（`CONT`）：单个 UTF-8 续字节（`0x80`～`0xBF`）；
   - $`k = 2, 3, 4`$（`NEED1 / NEED2 / NEED3`）：单个合法多字节字符的真前缀，尚缺 $`k - 1`$ 个续字节闭合；
   - $`k = 5`$（`INVALID`）：非法字节或过长/代理区前缀。

   仅当两相邻词片 $`(u, v)`$ 满足如下条件时才允许合并：

$$(k(u) = 0 \;\wedge\; k(v) = 0) \;\;\vee\;\; (2 \le k(u) \le 4 \;\wedge\; k(v) = 1)$$

4. **沿途分叉与末轮同步**：每个目标 $`K_i`$ 在词表规模首次满足 $`|V_r| \ge K_{\text{grow}, i}`$ 的节点处导出——直接复用该节点已算出的全语料 Viterbi 频次（若最高档的最后一轮新词尚未经过重切分同步，则先执行一次不计相邻对的纯 Viterbi 频次同步再导出）。导出前若 `ensure_unicode=True`，剔除极少数仍未闭合的过渡前缀（$`k(w) \neq 0`$ 的多字节项），并将其频次守恒加回对应的单字节词片。

### 3.3 Prune 阶段（1 阶）：文档级留一法与删除熵损

两两自底向上合并在 Grow 阶段不可避免会产生两类多余词片：一是**过渡中间块**（如长词的局部片段，在完整词形成后仅在罕见语境残余几次出现）；二是**单文档过拟合词**（例如某篇日志反复出现 50 次 `实验编号1024`，样本内总频次看似很高，但出了这篇文档就再也不会出现）。

为了同时识别这两类词片，Prune 阶段引入**文档级留一法（Document-level Leave-One-Out, LOO）**：在评估第 $`d`$ 篇文档上词 $`w`$ 的概率时，先从全局计数 $`C_w`$ 中扣除该文档自身的贡献 $`C_{d,w}`$，改用剩余语料的留一计数 $`C_w - C_{d,w} + \varepsilon`$（其中平滑常数 $`\varepsilon = 10^{-4}`$ 防止单文档词出现 $`\ln 0`$ 发散）。直观来看：
- 对广泛出现在大量文档中的通用词，单篇文档占比极小，$`C_w - C_{d,w} \approx C_w`$，几乎不受影响；
- 对只出现在单篇文档里的模板长串，$`C_w - C_{d,w} = 0`$，留一概率骤降，立刻暴露出零泛化价值。

在**首个满足 $`|V_r| \ge K_{\text{grow}, i}`$ 的几何生长节点**进入 Prune 阶段后（多档导出 `[200k, 150k, 100k, 50k]` 只需在主线跨过各 $`K_{\text{grow}, i}`$ 时顺路分叉，零额外语料扫描即可保证每一档与单训 100% 逐位一致），算法交替执行两步：

1. **死词消除（`drop_dead`）**：用当前词表 $`V`$ 构建 Unigram 模型 $`s(w) = \ln(C_w / T)`$，对每个词片自身做 Viterbi 分词；若 $`w`$ 的最优切分不是它本身（即存在子词切分 $`w = u_1 \circ u_2 \circ \cdots`$ 使得 $`\prod_i p(u_i) > p(w)`$），说明它在任何文本中都永远不会被切出来，将其移除并将频次按最优切分回流给子词，迭代直至收敛。
2. **删除熵损剪枝（$`|V| \to K`$）**：衡量删除单个多字节词 $`w`$ 会使全局 NLL 上升多少（删除熵损越大说明该词越重要；若为负数则说明删除该词反而降低留一交叉熵）。

下面推导删除词 $`w`$ 的精确 1 阶删除熵损。在禁用整词边的前提下，求 $`w`$ 的最优替代切分 $`\mathrm{alt}(w) = (u_1, \dots, u_k)`$（$`k \ge 2`$，各子词 $`u`$ 出现重数 $`m_u`$，满足 $`\sum_u m_u = k`$）。删除 $`w`$ 后，原来 $`C_w`$ 次出现全部变为替代切分：总词次由 $`T`$ 增至 $`T' = T + (k - 1) C_w`$，每个子词 $`u`$ 的频次由 $`C_u`$ 增至 $`C_u + m_u C_w`$。

先看样本内 MLE 的全局 NLL 增量：

$$\Delta\mathrm{NLL}_{\text{MLE}}(w) = \mathrm{NLL}_1(V \setminus \{w\}) - \mathrm{NLL}_1(V) = \big[\phi(T') - \phi(T)\big] + \phi(C_w) - \sum_{u} \big[\phi(C_u + m_u C_w) - \phi(C_u)\big]$$

现在将词 $`w`$ 自身在删词前的样本内贡献 $`\phi(C_w) = C_w \ln C_w`$ 替换为文档级留一贡献：

$$\Phi_{\text{LOO}}(w) = \sum_{d:\, C_{d,w} > 0} C_{d,w}\, \ln\big(C_w - C_{d,w} + \varepsilon\big), \qquad \delta\Phi(w) = \min\big(0,\, \Phi_{\text{LOO}}(w) - C_w \ln C_w\big)$$

其中 $`\delta\Phi(w) \le 0`$ 就是词 $`w`$ 的文档级 LOO 修正量（通过单遍自洽直方图流扫算得，多轮剪枝中沿用初值避免重扫全语料；外部无语料 `Tokenizer(..., drop_dead=True)` 时取 $`\varepsilon = 0,\; \delta\Phi(w) = 0`$ 退化为纯 MLE）。记平滑总词次 $`\tilde{T} = T + \varepsilon |V|`$、平滑子词频次 $`\tilde{C}_u = C_u + \varepsilon`$，将 $`C_w \ln \tilde{T}`$ 与 $`\sum_u m_u C_w \ln \tilde{T} = k C_w \ln \tilde{T}`$ 配对提出以消除大数相减误差，即得精确的全局 1 阶文档级 LOO 删除熵损（单位：nat）：

$$\Delta\mathrm{NLL}_{\text{del}}^{(1)}(w) = C_w \ln\frac{C_w}{\tilde{T}} + \delta\Phi(w) + \big[T + (k - 1) C_w\big]\ln\left(1 + \frac{(k - 1) C_w}{\tilde{T}}\right) - \sum_{u} \left[\tilde{C}_u \ln\left(1 + \frac{m_u C_w}{\tilde{C}_u}\right) + m_u C_w \ln\frac{\tilde{C}_u + m_u C_w}{\tilde{T}}\right]$$

所有 256 个单字节恒取 $`+\infty`$ 保底保留。当 $`|V| > K`$ 时，每轮按上式（并结合 3.5 节约束求解器）逐轮减半至 $`\max(K, \lfloor |V| / 2 \rfloor)`$、回流频次并消除死词，到达 $`|V| \le K`$ 后再执行至多 2 轮等分约束清理，清除剩余 $`\Delta\mathrm{NLL}_{\text{del}}^{(1)}(w) < 0`$ 的过拟合词。

### 3.4 Prune 阶段（高阶）：$`\text{BPB-}n`$ 与高阶 LOO 删词微扰

#### 为什么需要高阶指标 $`\text{BPB-}n`$ 与 $`\text{BPB-}\infty`$

压缩率（`B/Tok`）和 1 阶交叉熵（$`\text{BPB-1}`$）都假设相邻 token 相互独立，但下游自回归大语言模型（LLM）优化的是**给定前文上下文的下一个 token 条件概率**。为了在不训练完整神经网络的前提下衡量词表与下游 LLM 目标的契合度，我们引入高阶条件交叉熵 $`\text{BPB-}n`$（Bits Per Byte at order $`n`$）：

设分词器 $`\tau`$ 将每篇文档 $`d`$（原始 UTF-8 字节长度为 $`L_d`$）确定性地切分为 token 序列 $`(x_1, x_2, \dots, x_{T_d})`$。先用 $`\tau`$ 对训练集分词，在其 token 序列上拟合一个词级 $`n`$-gram 统计语言模型 $`P^{(n)}`$（BytePiece 采用 [`any-gram`](https://github.com/bojone/any-gram) 的 Shrinkage-MKN 模型——一种能对任意长度低频上下文做自动平滑回退的统计语言模型），再在留出测试集上计算每字节平均条件负对数似然（单位：bit/byte）：

$$\text{BPB-}n(\tau) = -\frac{1}{\sum_{d} L_d} \sum_{d} \sum_{t=1}^{T_d} \log_2 P^{(n)}\big(x_t \mid x_{\max(1,\, t - n + 1) : t - 1}\big)$$

这一指标有三条核心性质：
- **跨分词器公平可比**：分母是原始 UTF-8 字节总数 $`\sum_d L_d`$ 而非 token 数，因此不同词表大小、不同算法（Unigram / BPE / 纯字节级）的得分处于同一尺度，越低越好；
- **从 1 阶到无穷阶的统一谱系**：$`n = 1`$ 时退化为忽略上下文的传统 1 阶交叉熵 $`\text{BPB-1}`$；$`n \ge 2`$ 利用最长 $`n - 1`$ 个前文 token 的条件依赖；$`n = \infty`$（$`\text{BPB-}\infty`$）则利用文档内全部可用前文，作为轻量、可复现的下游 LLM 探针；
- **揭示 1 阶与高阶的优化分歧**：1 阶模型为了减少独立预测步数，倾向把较长短语直接粘成一个低频整词；而在有限训练语料下，这些过度粘连的长词会割裂子词间的上下文共享，反而推高留出集的条件交叉熵 $`\text{BPB-}n`$ / $`\text{BPB-}\infty`$。

![一阶与高阶排名倒置及全阶对角对齐](assets/bpb_rank_inversion.svg)

#### 高阶剪枝流程

当用户指定 `order=n`（正整数 $`n \ge 2`$ 或 `'inf'`）时，BytePiece 保持 **1 阶 $`1.5\times`$ Grow 阶段完全不变**，仅在 Prune 阶段将 1 阶文档级 LOO 删词代价自然推广为高阶 $`n`$-gram 文档级 LOO 删词一阶微扰：

1. **全语料编码与后缀自动机建模**：用当前候选词表 $`V`$ 对全语料做确定性全局 Viterbi 编码得到文档级 token 序列，并在其上通过 `any-gram` 构建后缀自动机（SAM，一种在线性时间与线性空间内支持查询任意长度前文频次的数据结构）及全阶平滑折扣参数。
2. **高阶文档级 LOO 删词微扰**：对每个已出现的多字节词 $`w \in V`$，同样在禁用整词边的前提下求 1 阶最优替代切分 $`\mathrm{alt}(w) = (u_1, \dots, u_k)`$（$`k \ge 2`$）。在语料中 $`w`$ 的每一处出现 $`(\dots, h_t, w, y_t, \dots)`$ 上（$`h_t`$ 为文档内位于 $`w`$ 之前的历史前文序列，$`y_t`$ 为紧邻的后继 token，$`u_{ < j } = (u_1, \dots, u_{j-1})`$ 为替代切分中位于 $`u_j`$ 之前的子词，$`P^{(n)}_{\text{LOO}}`$ 为扣除当前文档计数后的 $`n`$-gram 条件概率），将 $`w`$ 替换为 $`(u_1, \dots, u_k)`$ 对文档级 LOO 负对数似然（单位：bit）的一阶微扰增量为：

$$\Delta\mathrm{NLL}^{(n)}_{\text{del}}(w) = -\sum_{t:\, x_t = w} \Big(\underbrace{\log_2 P^{(n)}_{\text{LOO}}(w \mid h_t) - \sum_{j=1}^{k} \log_2 P^{(n)}_{\text{LOO}}(u_j \mid h_t, u_{ < j })}_{\text{左侧项：自身替换}} + \underbrace{\log_2 P^{(n)}_{\text{LOO}}(y_t \mid h_t, w) - \log_2 P^{(n)}_{\text{LOO}}(y_t \mid h_t, u_1, \dots, u_k)}_{\text{右侧项：后继上下文刷新}}\Big)$$

   其中文档末尾处右侧项为 0（当 $`n \ge 3`$ 或 $`n = \infty`$ 时，实际实现对下游最多 $`\min(8,\, n - 1)`$ 个后继 token 累加桥接上下文刷新，上式展示主导的首个后继项）。左侧项衡量“把词 $`w`$ 拆开成 $`k`$ 个子词后，预测这段内容本身的直接代价变化”，右侧项衡量“把后继 token 的前文上下文从冷门整词 $`w`$ 换为更常见子词 $`(u_1, \dots, u_k)`$ 带来的泛化收益”；基准与微扰查询严格共用同一文档级 LOO 扣减（详细推导见 [any-gram 算法文档](https://github.com/bojone/any-gram/blob/main/docs/algorithm.md) 第 6 节）。
3. **2 轮等分约束剪枝与去死词**：与 1 阶下绝大多数词为正不同，高阶微扰下大量低频跨词粘连词呈现 $`\Delta\mathrm{NLL}^{(n)}_{\text{del}}(w) < 0`$（删除反而直接降低高阶交叉熵）。BytePiece 执行 **2 轮等分迭代剪枝**（结合 3.5 节统一约束求解器）：不仅裁掉超出 $`K`$ 的最弱词片，还将所有剩余 $`\Delta\mathrm{NLL}^{(n)}_{\text{del}}(w) < 0`$ 的有害粘连词一并清除，两轮重编码后收敛至高阶最优无害子集（256 个单字节始终保留，同分在 $`10^{-6}`$ bit 量化后按词长与字节字典序确定性决胜），最后刷新词频并迭代去死词收尾。最终产物仍是标准 BytePiece Unigram 词表，推理速度、文件格式与完美采样与 1 阶完全一致。

### 3.5 统一约束优化：词表上限与最小压缩率

实际训练大语言模型时，我们不仅关心模型预测难度（$`\text{BPB-}n`$），也关心**词表上限** $`K`$（决定 Embedding 层参数量）和**最小训练压缩率** $`C`$（`min_compression`，单位：UTF-8 bytes/token，直接决定同一份语料切出的 token 数量与训练算力开销）。BytePiece 将这两个需求统一写为同一条不等式约束优化问题：

$$\min_V \text{BPB-}n(V)\qquad\text{s.t.}\qquad |V|\leq K,\quad B/\text{tok}(V)\geq C$$

设当前候选词表 $`V_0`$ 切分全语料的总 token 数为 $`T_0`$，待评估的多字节候选词为 $`w_1, \dots, w_M`$。为每个候选词引入 0-1 决策变量 $`x_i \in \{0, 1\}`$（$`x_i = 1`$ 表示删除词 $`w_i`$），记其删词熵损为 $`\Delta_i = \Delta\mathrm{NLL}^{(n)}_{\text{del}}(w_i)`$、单独删除时的 token 增量为 $`\delta_i = (k_i - 1) C_{w_i}`$。对任意待删子集 $`S \subseteq \{1, \dots, M\}`$，记线性目标增量 $`\Delta(S) = \sum_{i \in S} \Delta_i`$ 与一阶 token 增量 $`T(S) = \sum_{i \in S} \delta_i`$。目标转化成：在至少删除 $`D = \max(0,\, |V_0| - K)`$ 个词、且 token 增量不超过预算 $`B_{\text{tok}} = \max(0,\, B / C - T_0)`$（未设 $`C`$ 时 $`B_{\text{tok}} = +\infty`$）的条件下，最小化 $`\Delta(S)`$。

1. **拉格朗日松弛与单调二分求解**：为压缩率约束 $`T(S) \le B_{\text{tok}}`$ 引入非负惩罚系数（拉格朗日乘子）$`\lambda \ge 0`$，转为无预算约束的子问题：

$$S^\ast(\lambda) = \mathop{\arg\min}_{|S| \ge D}\; \Big[\Delta(S) + \lambda\, T(S)\Big] = \mathop{\arg\min}_{|S| \ge D} \sum_{i \in S} (\Delta_i + \lambda\, \delta_i)$$

   其精确最优解一眼可得：对每个词算综合得分 $`s_i(\lambda) = \Delta_i + \lambda \delta_i`$ 并升序排列，**选出所有 $`s_i(\lambda) < 0`$ 的词；若不足 $`D`$ 个，则顺次补齐至前 $`D`$ 个**。

   更妙的是，$`T(S^\ast(\lambda))`$ 关于 $`\lambda \ge 0`$ 必然**单调不增**，用两行初等不等式即可证明：对任意 $`0 \le \lambda_1 < \lambda_2`$，记 $`S_1 = S^\ast(\lambda_1)`$、$`S_2 = S^\ast(\lambda_2)`$，由两者各自的最优性有：

$$\Delta(S_1) + \lambda_1 T(S_1) \le \Delta(S_2) + \lambda_1 T(S_2), \qquad \Delta(S_2) + \lambda_2 T(S_2) \le \Delta(S_1) + \lambda_2 T(S_1)$$

   将两式左右相加，$`\Delta(S_1)`$ 与 $`\Delta(S_2)`$ 恰好抵消，立即得到 $`(\lambda_2 - \lambda_1)\big(T(S_2) - T(S_1)\big) \le 0`$，因此 $`T(S_2) \le T(S_1)`$。

   凭借这一单调性，只需对标量 $`\lambda \ge 0`$ 做一次一维二分，就能全阶（$`1 \le n \le \infty`$）无分支统一处理全部三种约束组合：
   - **仅设词表上限 $`K`$**：Grow 至 $`\lceil 1.5 K \rceil`$ 后剪枝，$`B_{\text{tok}} = +\infty \Rightarrow \lambda^\ast = 0`$，移除全部有害词并补齐至至少 $`D`$ 项；
   - **仅设最小压缩率 $`C`$（不设 $`K`$ 上限）**：Grow 阶段在跨过 $`B/\text{tok}(V) \geq C`$ 后逐轮监测当前词表的文档级留一目标 $`\mathrm{NLL}_{n,\text{LOO}}`$，待首次出现恶化拐点后再多生长 2 轮（相对最优点共 $`1.5^3`$ 候选池余量），随后以 $`D = 0`$ 调大 $`\lambda`$ 直至所删有害词恰好满足压缩率约束（若删光全部有害词后压缩率仍高于 $`C`$，则直接停在 $`\lambda^\ast = 0`$ 的全局内点极小词表 $`V^\ast`$）；
   - **双约束（同时设 $`K`$ 与 $`C`$）**：在满足 $`|V| \le K`$ 的前提下寻找最优折中；若两约束物理冲突（即便保留压缩率最高的 $`K`$ 个词也达不到 $`C`$），$`\lambda^\ast \to +\infty`$ 自动在 $`|V| \le K`$ 内最大化压缩率。

2. **嵌套裂变保守上界与 2 轮等分闭环**：简单的一阶累加 $`\sum_{w \in S} (k_w - 1) C_w`$ 假设各词互不影响，但在批量删词时会低估“级联裂变”——例如删除 `机器学习` 原计划拆成 `机器 + 学习`（增量 $`2 - 1 = 1`$），若 `机器` 恰好也在同一批被删除，它还会进一步裂成 `机 + 器 + 学习`（真实增量为 $`3 - 1 = 2`$）。

   为了不引入任何人工经验校准系数，剪枝器在二分检验候选删除集 $`S`$ 时，直接临时屏蔽词表中的 $`S`$，仅对 $`S`$ 中的这几万个被删词串本身并行跑一次微型 Viterbi 切分（耗时约 2 毫秒，无需重扫全语料），得到每个被删词 $`w \in S`$ 在剩余词表 $`V \setminus S`$ 下的实际裂变段数 $`k_w(V \setminus S)`$，从而给出真实 token 增量的**嵌套裂变保守上界**：

$$\widehat{\Delta T}_{\text{nested}}(S) = \sum_{w \in S} \big(k_w(V \setminus S) - 1\big)\, C_w$$

   在二分验收中用 $`\widehat{\Delta T}_{\text{nested}}(S^\ast(\lambda)) \le B_r`$ 替代一阶累加，并按剩余轮数 $`m = 2 - r`$ 等分目标 $`(D_r, B_r) = (\lceil D / m \rceil,\, B_{\text{tok}} / m)`$，即可从安全侧将实际训练压缩率精准贴合至目标 $`C`$ 之上（误差通常 $`\lt 0.1\%`$）。

### 3.6 与经典 BPE 的本质差异

表面上看，BytePiece 从 256 单字节逐轮合并相邻对的 Grow 阶段外壳与 BPE 相似，但在底层机制与计算复杂度上有四处本质不同：

1. **全局最优概率切分 vs 贪心规则重放**：BPE 产出有序合并规则表，训练与推理均只能按序贪心重放，无法全局最优切分，也无法做精确后验随机采样；BytePiece 始终维护无序概率词表，训练与推理均执行全局最优 Viterbi，完整保留双数组 Trie 高速解码与完美水塘采样。
2. **批量几何可逆生长 vs 单步串行不可逆合并**：标准 BPE 必须严格一次合并 1 对（50k 词表需约 50,000 步强串行依赖，难以吃满多核），且早期并入的过渡残片与幽灵词无法删除；BytePiece 依赖全局 Viterbi 而无需固定合并顺序，以 $`1.5\times`$ 步长仅需 **12～15 轮满核只读并行扫描**即可越过 $`1.5 K`$，每轮自动清幽灵、末尾经 Prune 阶段彻底清理过渡残片。
3. **无状态顺序流式 vs 全语料链表与倒排索引**：无空白切分时，标准 BPE（如 `SP-BPE-Raw`）必须在内存中维护全语料双向链表与倒排位置索引以支持原地改写，带来数十 GB 内存开销与密集随机内存跳转；BytePiece 全程顺序流式只读扫描，无倒排索引、无原地改写，因此在无预切分字节流上比第三方 BPE 快约一个数量级、峰值内存仅为其十分之一左右。
4. **零人工正则预切分**：经典 BPE 因只按频次 `1` 贪心合并，离了人工正则预切分（如 GPT-2 regex）会严重跨界粘连导致交叉熵崩塌；BytePiece 依靠 $`\Delta\mathrm{NLL}_{\text{merge}} \approx f(\mathrm{PMI} - 1)`$ 的内生互信息门控，零正则即可在压缩率与交叉熵上双双领先。

> [!NOTE]
> **历史演进注记**：早期版本（`0.6.3`～`0.9.3`）曾采用 6-gram 字节级语言模型（BNLM）单遍预切分候选词，并陆续演化出边界校准（`0.9.0`）、统一二分剪枝（`0.9.1`）、自适应平方根截断阈值（`0.9.2`）与双向融合（`0.9.3`）。自 `0.9.4` 起，随着单遍流式 Viterbi 引擎落地，Grow-and-Prune 在全规模上同时反超了历史 BNLM 路线的速度、内存、压缩率与 BPB，正式成为唯一训练引擎。

---

## 4. 随机分词：从 Viterbi Sampling 到完美采样

![确定性整段 Viterbi 解码与线性精确完美采样](assets/viterbi_sampling.svg)

在训练大模型时引入随机切分（Subword Regularization）可以增强模型的鲁棒性。我们希望从所有切分方案中按如下分布采样：

$$P(\boldsymbol{w}) = \frac{\exp(\alpha S(\boldsymbol{w}))}{\sum_{\boldsymbol{w}' \in \Omega(\boldsymbol{c})} \exp(\alpha S(\boldsymbol{w}'))}, \qquad S(\boldsymbol{w}) = \sum_{i} s(w_i)$$

其中 $`\alpha \ge 0`$ 为逆温度超参数（$`\alpha = 0`$ 时为均匀采样，$`\alpha \to \infty`$ 时退化为确定性 Viterbi）。

### 4.1 朴素二选一采样的问题

一种直观的修改是在 Viterbi 更新时，用概率 $`\sigma(\alpha(s_{\text{new}} - s_{\text{old}}))`$ 决定是否接受新方案。但这相当于让先到的候选者反复接受后来者的“二选一挑战”。例如三个得分相同的方案依次到达，前两个先以 $`1/2`$ 概率决胜，胜者再与第三个以 $`1/2`$ 概率决胜，最终三者概率变为 $`1/4, 1/4, 1/2`$——越晚到达（通常越短）的方案越占便宜，破坏了分布。

### 4.2 基于水塘采样的精确递推

定义前缀 $`c_1 \cdots c_e`$ 所有切分方案的配分函数（归一化因子）：

$$Z(e) = \sum_{\boldsymbol{w} \in \Omega(c_1 \cdots c_e)} \exp(\alpha S(\boldsymbol{w})) = \sum_{0 \le s < e} Z(s) \exp\big(\alpha \cdot s(c_{s+1} \cdots c_e)\big)$$

在对数空间下，用 $`\mathrm{logsumexp}`$ 替代 Viterbi 中的 $`\max`$ 即可递推 $`Z^{\log}(e) = \log Z(e)`$：

$$Z^{\log}(e) = \mathop{\mathrm{logsumexp}}_{0 \le s < e} \Big[ Z^{\log}(s) + \alpha \cdot s(c_{s+1} \cdots c_e) \Big]$$

由于到达同一终点 $`e`$ 的候选起点 $`s`$ 是逐个处理的，我们维护当前累积配分 $`Z^{\log}_{\text{acc}}`$。每当一个新候选得分 $`x = Z^{\log}(s) + \alpha \cdot s(c_{s+1}\cdots c_e)`$ 到达时：

1. 更新累积配分：$`Z^{\log}_{\text{new}} = \mathrm{logsumexp}(Z^{\log}_{\text{acc}}, x)`$；
2. 以概率 $`p = \exp(x - Z^{\log}_{\text{new}}) = \dfrac{\exp(x)}{\exp(Z^{\log}_{\text{acc}}) + \exp(x)}`$ 接受新候选作为 $`r(e)`$。

由数学归纳法（水塘采样 / Reservoir Sampling），在处理完所有起点后，$`r(e)`$ 恰好以正比于 $`\exp(Z^{\log}(s) + \alpha \cdot s(c_{s+1}\cdots c_e))`$ 的概率选中起点 $`s`$；而前缀 $`c_1 \cdots c_s`$ 本身也是按相同规则独立采样的。因此从 $`e = l`$ 回溯得到的完整切分方案 $`\boldsymbol{w}`$ 严格服从目标分布 $`P(\boldsymbol{w}) \propto \exp(\alpha S(\boldsymbol{w}))`$。

这就是**完美采样**：它与枚举全部切分再做 Subword Regularization 完全等价，但保持了与 Viterbi Decoding 相同的 $`\mathcal{O}(l \cdot L_{\max})`$ 线性复杂度。其中 $`l`$ 为特殊符号之间的整段纯文本长度，因此在任意常规长度（不超过 1 GB 安全上限）的输入上，采样结果严格等价于对整段文本枚举全部切分再做 Subword Regularization。

---

## 参考文献

1. 苏剑林. [BytePiece：更纯粹、更高压缩率的Tokenizer](https://kexue.fm/archives/9752), 2023.
2. 苏剑林. [最小熵原理（二）：“当机立断”之词库构建](https://kexue.fm/archives/5476), 2018.
3. 苏剑林. [随机分词浅探：从Viterbi Decoding到Viterbi Sampling](https://kexue.fm/archives/9768), 2023.
4. 苏剑林. [随机分词再探：从Viterbi Sampling到完美采样算法](https://kexue.fm/archives/9811), 2023.
5. Kudo, T. [Subword Regularization: Improving Neural Network Translation Models with Multiple Subword Candidates](https://arxiv.org/abs/1804.10959), 2018.
6. 苏剑林. [从子串到词：无监督分词的边界校准](https://kexue.fm/archives/12036), 2026.（历史 BNLM 路线，`0.6.3`～`0.9.3`）
7. 苏剑林. [截断阈值的 Scaling Law（min_count='auto'）](https://kexue.fm/archives/12042), 2026.（历史 BNLM 路线，`0.6.3`～`0.9.3`）
