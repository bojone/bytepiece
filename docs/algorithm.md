[首页](../README.md) · [指南](guide.md) · **原理** · [实现](implementation.md) · [基准](benchmarks.md) · [模型](../models/README.md) · [日志](CHANGELOG.md) · [测试](../tests/README.md) &nbsp;|&nbsp; [English](algorithm_en.md)

# BytePiece 算法数学原理

给定一段文本，哪种切分最好？给定一批文档，哪些词片值得保留？前者是路径选择问题，后者是词表学习问题。随机分词则把“找最优路径”改成“按概率抽取一条路径”。

[字节](#1-字节与预处理) · [分词](#2-viterbi-分词) · [训练](#3-grow-and-prune) · [采样](#4-完美采样) · [参考文献](#参考文献)

## 1. 字节与预处理

### 1.1 为什么选择字节（Byte）

设输入文本的 UTF-8 编码为字节序列 $`\boldsymbol{c} = (c_1, c_2, \dots, c_l)`$，其中 $`c_i \in \{0, 1, \dots, 255\}`$。以字节为基本单元有两个关键优势：

1. **覆盖任意字节**：训练得到的词表保留全部 256 个单字节。即使整词从未见过，也能逐字节表示，无需用一个未知词符号替代原文。
2. **语言无关**：不依赖空格、标点或特定语言的正则规则来定义“词”，完全由语料的统计规律驱动。

### 1.2 归一化与分块策略

`str` 输入先做 **NFC 归一化**，再编码为 UTF-8。比如 `e` 加 `\u0301` 与 `é` 会得到相同的编码。因此，解码还原的是归一化后的文本。直接传入 `bytes` 时则保留原始字节。

**换行符 `\n` 不具有任何特殊边界地位**，与空格、标点一样作为普通字节参与统计与切分，`:\n    `、`\n    ` 等跨行结构可自然合并为单个 token。训练与推理按各自的最优性质处理长文本：

- **推理**：在特殊符号之间对整段文本做动态规划。前向分数只需容纳最长词片覆盖的范围；回溯表按文本与词片长度选用 1 或 4 字节的记录。只有超过 1 GB 的极长单段才退回滑窗。
- **训练：整段精确单遍解码（16 MiB 安全封顶）**：除文档边界与 `isolate_digits` 外不做任何正则或空白预切分。每轮全语料 Viterbi 与推理共享完全一致的整段精确解码器——对一切常规文档（$`\le 16`$ MiB）一次解完、无窗口边界近似；仅对极端超长单段（$`\gt 16`$ MiB）按安全上限回退到距末尾至少 $`L_{\max}`$ 字节处分块并在块边界无缝衔接相邻 token 对，兼顾理论严格性与多核内存安全。

此外有两个可选的训练约束：

- **`ensure_unicode`（默认开启）**：在 Grow 阶段启用 **6 态 UTF-8 合法前缀门控**（见 3.2 节），允许 2～4 字节字符沿合法字节前缀逐轮闭合，同时禁止一切跨字符残字节拼接，并在进入 Prune 阶段前将极少数未闭合过渡前缀的频次守恒回流至单字节，从而保证所有多字节 token 都是合法的独立 Unicode 字符串。
- **`isolate_digits`（默认关闭）**：将所有十进制数字单独作为最小分块单位，使词表中不会出现包含多位数字或数字与文字混合的 token。

## 2. Viterbi 分词

### 2.1 最大似然目标

设词表为 $`V`$，每个 token $`w \in V`$ 具有概率 $`p(w)`$（训练中由归一化频次估计）。对于字节序列 $`\boldsymbol{c} = c_1 c_2 \cdots c_l`$，记其所有可能切分方案的集合为 $`\Omega(\boldsymbol{c})`$。Unigram 分词选择联合概率最大的切分方案 $`\boldsymbol{w} = (w_1, w_2, \dots, w_k)`$：

$$
\boldsymbol{w}^{\ast} = \mathop{\arg\max}_{\boldsymbol{w} \in \Omega(\boldsymbol{c})} P(\boldsymbol{w}) = \mathop{\arg\max}_{(w_1,\dots,w_k)} \prod_{i=1}^{k} p(w_i)
$$

从信息论角度看，$`-\log P(\boldsymbol{w}) = \sum_i [-\log p(w_i)]`$ 正是该切分方案在概率模型下的编码码长（最小描述长度），因此最大化联合概率等价于**最小化交叉熵码长（BPB）**，也与大语言模型的最大似然训练目标一致。

**字节级闭合性**：由于全部 256 个单字节始终在词表内且共同参与归一化（$`\sum_{w \in V} p(w) = 1`$），任意字节串均可被切分，无需 `<unk>`。因此 BytePiece 在整个字节串空间上定义了**严格归一化的完备概率模型**；相比之下，开放字符集的 Unigram 模型需为无穷未知字符集合额外引入 $`P(\langle\text{unk}\rangle) \cdot Q(w \mid \langle\text{unk}\rangle)`$ 近似，若将集合概率直接视为单个未知字的概率，会导致总概率泄漏（$`\gt 1`$）。

### 2.2 动态规划求解

在对数空间下，令 $`s(w) = \log p(w)`$（若 $`w \notin V`$，则 $`s(w) = -\infty`$）。记 $`S^{\ast}(e)`$ 为前缀 $`c_1 c_2 \cdots c_e`$ 的最优切分得分，$`S^{\ast}(0) = 0`$，则有递推式：

$$
S^{\ast}(e) = \max_{0 \le s \lt e} \Big[ S^{\ast}(s) + s(c_{s+1} \cdots c_e) \Big]
$$

同时记录取得最大值的起点 $`r(e) = \arg\max_s [\cdots]`$，从 $`e = l`$ 回溯即可还原最优切分。若词表中最长 token 的字节数为 $`L_{\max}`$，利用 Trie 或双数组 Trie 在每个起点扫描所有在词表中的前缀匹配，总时间复杂度为 $`\mathcal{O}(l \cdot L_{\max})`$，关于文本长度 $`l`$ 是严格线性的。

**平局规则**：当多种切分得分严格相等时，在同一终点 $`e`$ 处优先保留**更长**的 token（对应更小的起点 $`s`$，即使用严格大于 `>` 更新最大值）。

## 3. Grow-and-Prune

**Grow** 先找出值得合并的相邻词片，**Prune** 再判断哪些合并在其他文档中仍然有用。前者沿用[最小熵合并准则](https://kexue.fm/archives/5476)，后者引入文档级留一法（LOO）。`order` 主要改变剪枝的评分方式，不改变最终分词器的结构。

![BytePiece 1.0.0 全阶统一 Grow-and-Prune 训练架构](assets/architecture.svg)

| 记号 | 含义 |
| :--- | :--- |
| $`V`$ | 当前词表 |
| $`C_w`$ · $`C_{d,w}`$ | 词片在全语料、在文档 d 中的出现次数 |
| $`T = \sum_{w\in V} C_w`$ | 分词后的 token 总数 |
| $`B`$ | 原文 UTF-8 总字节数 |
| $`\phi(x) = x \ln x`$ | 约定 $`\phi(0) = 0`$ |

### 3.1 Grow 阶段目标：1 阶合并熵损

用当前第 $`r`$ 轮词表 $`V_r`$（初始 $`V_0 = \{0, 1, \dots, 255\}`$）对全语料做确定性全局 Viterbi 切分后，以频率估计概率 $`p(x) = C_x / T`$，全语料的 1 阶经验负对数似然（NLL，以自然对数计，单位：nat）为：

$$
\mathrm{NLL}_1(V_r) = -\sum_{x \in V_r} C_x \ln \frac{C_x}{T} = T \ln T - \sum_{x \in V_r} C_x \ln C_x = \phi(T) - \sum_{x \in V_r} \phi(C_x)
$$

将上式除以常数 $`B \ln 2`$ 即得每字节交叉熵 $`\text{BPB-1}`$（单位：bit/byte），因此最小化 $`\mathrm{NLL}_1`$ 严格等价于最小化 $`\text{BPB-1}`$。

在当前切分流上，统计所有相邻 token 对 $`(u, v)`$ 的共现次数 $`C_{uv}`$（当 $`u = v`$ 时，对连续相同 token 段采用不重叠配对计数，如 `aaa` 记 1 次、保证 $`2 C_{uu} \le C_u`$）。假设将 $`(u, v)`$ 合并为一个新词 $`w = u \circ v`$，有效合并次数为 $`f = \min(C_{uv}, C_u, C_v)`$（当 $`u = v`$ 时为 $`f = \min(C_{uu}, \lfloor C_u / 2 \rfloor)`$）。合并后：
- 总 token 数由 $`T`$ 减少为 $`T - f`$；
- 新增词 $`w`$ 的频次为 $`f`$；
- 原词频次分别变为 $`C_u - f`$ 与 $`C_v - f`$（当 $`u = v`$ 时，$`C_u`$ 变为 $`C_u - 2f`$）。

其余词频不变。定义**合并熵损**为合并前的 NLL 减去合并后的 NLL，正值表示合并有利。为简化记号，令 $`A(x, f) = \phi(x) - \phi(x-f)`$，则

$$
\Delta\mathrm{NLL}_{\text{merge}}(u,v) = A(T,f) + \phi(f) - \begin{cases}
A(C_u,f) + A(C_v,f), & u \ne v \\
A(C_u,2f), & u = v
\end{cases}
$$

当 $`f \ll C_u, C_v \ll T`$ 时，一阶泰勒展开给出 $`A(x,f) \approx f(\ln x + 1)`$。代入上式：

$$
\begin{aligned}
\Delta\mathrm{NLL}_{\text{merge}}(u,v) &\approx f(\ln T + 1) + f\ln f - f(\ln C_u + 1) - f(\ln C_v + 1) \\
&= f\left(\ln\frac{fT}{C_u C_v} - 1\right) \\
&= f\big(\mathrm{PMI}(u,v) - 1\big)
\end{aligned}
$$

其中 $`\mathrm{PMI}(u, v) = \ln \frac{p(u, v)}{p(u)\, p(v)} = \ln \frac{f \cdot T}{C_u C_v}`$ 是相邻对 $`(u, v)`$ 的**点互信息（Pointwise Mutual Information）**，衡量 $`u`$ 与 $`v`$ 的共现紧密程度远超独立随机组合的倍数。这正是[《最小熵原理（二）：“当机立断”之词库构建》](https://kexue.fm/archives/5476)的核心结论——合并熵损天然自带“频次 $`f`$ 与凝聚度 $`\mathrm{PMI} \gt 1`$”双重门控：词内部强绑定的字节/字对自动获得高正分，跨越词边界的松散共现对（$`\mathrm{PMI} \lt 1`$）自动得到负分被拒之门外，因此无需任何人工正则预切分即可自动发现完整词语与跨行缩进结构。

### 3.2 Grow 阶段流程：几何生长与 6 态 UTF-8 合法前缀门控

设传入的各目标词表尺寸（扣减 `<pad>`、`<bos>`、`<eos>` 及训练期预留特殊符号后）为 $`K_1, K_2, \dots`$，各自的过冲门槛为 $`K_{\text{grow}, i} = \lceil 1.5 K_i \rceil`$（纯单字节档 $`K_i \le 256`$ 直接由第 0 轮单字节频次导出），最大门槛为 $`K_{\text{grow}} = \max_i K_{\text{grow}, i}`$。算法从 $`V_0`$ 出发沿固定 $`1.5\times`$ 几何轨迹迭代生长（不因具体 $`K_i`$ 中途截断步长），直到首次满足 $`|V_r| \ge K_{\text{grow}}`$：

1. **第 0 轮（256 单字节稠密统计）**：不执行 Viterbi，直接单遍扫描原始字节流，用 $`256 \times 256`$ 稠密计数表求得全部 2 字节相邻对的频次与 $`\Delta\mathrm{NLL}_{\text{merge}}`$，选出前 256 个最高收益对加入词表（规模达 512）。
2. **第 $`r`$ 轮（$`|V_r| \lt K_{\text{grow}}`$，批量几何步长 $`g = 1.5`$）**：
   - 用当前词表对全语料执行**单遍全局 Viterbi 解码**，在同一遍扫描中同步累加每个词的频次 $`C_x`$ 与所有相邻对频次 $`C_{uv}`$；
   - 清理本轮 Viterbi 下频次归零的“幽灵”多字节词（即已被更优切分完全遮蔽、一次未被切出的词片），得到存活词表 $`V_r^{\text{alive}}`$（将其记入已尝试集合不再重复添加；因其在任何相邻对中均未出现，直接移除不影响本轮统计）；
   - 将满足 $`\Delta\mathrm{NLL}_{\text{merge}}(u, v) \gt 0`$ 且拼接长度 $`|u| + |v| \le L_{\max}`$ 的候选对按合并熵损、共现频次与字节字典序确定性降序排列，取前 $`\max(1, \lfloor |V_r^{\text{alive}}| / 2 \rfloor)`$ 个尚未尝试过的新词加入词表（不对 $`K_{\text{grow}}`$ 做硬截断）。
3. **6 态 UTF-8 合法前缀门控（`ensure_unicode=True`）**：
   多字节 UTF-8 字符（3 字节汉字、4 字节 Emoji）通过两两合并必然经历 2 字节或 3 字节的过渡前缀（例如汉字“中”的 UTF-8 编码为 `E4 B8 AD`，须经历 `E4` $`\to`$ `E4 B8` $`\to`$ `E4 B8 AD`）。为了既允许合法字符逐轮闭合、又彻底封杀跨字符残字节拼接（如 `续字节 + 合法字` 或 `合法字 + 半截字`），算法为每个词片预计算 6 态标记 $`k(w) \in \{0, 1, 2, 3, 4, 5\}`$：
   - $`k = 0`$（`COMPLETE`）：合法完整 UTF-8 串（含 ASCII 与完整多字节字符/词）；
   - $`k = 1`$（`CONT`）：单个 UTF-8 续字节（`0x80`～`0xBF`）；
   - $`k = 2, 3, 4`$（`NEED1 / NEED2 / NEED3`）：单个合法多字节字符的真前缀，尚缺 $`k - 1`$ 个续字节闭合；
   - $`k = 5`$（`INVALID`）：非法字节或过长/代理区前缀。

   仅当两相邻词片 $`(u, v)`$ 满足如下条件时才允许合并：

$$
(k(u) = 0 \thinspace \wedge\thinspace k(v) = 0) \quad \vee\quad (2 \le k(u) \le 4 \thinspace \wedge\thinspace k(v) = 1)
$$

4. **沿途分叉与末轮同步**：每个目标 $`K_i`$ 在词表规模首次满足 $`|V_r| \ge K_{\text{grow}, i}`$ 的节点处导出——直接复用该节点已算出的全语料 Viterbi 频次（若最高档的最后一轮新词尚未经过重切分同步，则先执行一次不计相邻对的纯 Viterbi 频次同步再导出）。导出前若 `ensure_unicode=True`，剔除极少数仍未闭合的过渡前缀（$`k(w) \neq 0`$ 的多字节项），并将其频次守恒加回对应的单字节词片。

### 3.3 Prune 阶段（1 阶）：文档级留一法与删除熵损

两两自底向上合并在 Grow 阶段不可避免会产生两类多余词片：一是**过渡中间块**（如长词的局部片段，在完整词形成后仅在罕见语境残余几次出现）；二是**单文档过拟合词**（例如某篇日志反复出现 50 次 `实验编号1024`，样本内总频次看似很高，但出了这篇文档就再也不会出现）。

为了同时识别这两类词片，Prune 阶段引入**文档级留一法（Document-level Leave-One-Out, LOO）**：在评估第 $`d`$ 篇文档上词 $`w`$ 的概率时，先从全局计数 $`C_w`$ 中扣除该文档自身的贡献 $`C_{d,w}`$，改用剩余语料的留一计数 $`C_w - C_{d,w} + \varepsilon`$（其中平滑常数 $`\varepsilon = 10^{-4}`$ 防止单文档词出现 $`\ln 0`$ 发散）。直观来看：
- 对广泛出现在大量文档中的通用词，单篇文档占比极小，$`C_w - C_{d,w} \approx C_w`$，几乎不受影响；
- 如果某个长串只在这一篇出现，则 $`C_w - C_{d,w} = 0`$。此时能给它分配的概率主要来自平滑项。

在**首个满足 $`|V_r| \ge K_{\text{grow}, i}`$ 的几何生长节点**进入 Prune 阶段后（多档导出 `[200k, 150k, 100k, 50k]` 只需在主线跨过各 $`K_{\text{grow}, i}`$ 时顺路分叉，零额外语料扫描即可保证每一档与单训 100% 逐位一致），算法交替执行两步：

1. **死词消除（`drop_dead`）**：用当前词表 $`V`$ 构建 Unigram 模型 $`s(w) = \ln(C_w / T)`$，对每个词片自身做 Viterbi 分词；若 $`w`$ 的最优切分不是它本身（即存在子词切分 $`w = u_1 \circ u_2 \circ \cdots`$ 使得 $`\prod_i p(u_i) \gt p(w)`$），说明它在任何文本中都永远不会被切出来，将其移除并将频次按最优切分回流给子词，迭代直至收敛。
2. **删除熵损剪枝（$`|V| \to K`$）**：衡量删除单个多字节词 $`w`$ 会使全局 NLL 上升多少（删除熵损越大说明该词越重要；若为负数则说明删除该词反而降低留一交叉熵）。

下面推导删除词 $`w`$ 的精确 1 阶删除熵损。在禁用整词边的前提下，求 $`w`$ 的最优替代切分 $`\mathrm{alt}(w) = (u_1, \dots, u_k)`$（$`k \ge 2`$，各子词 $`u`$ 出现重数 $`m_u`$，满足 $`\sum_u m_u = k`$）。删除 $`w`$ 后，原来 $`C_w`$ 次出现全部变为替代切分：总词次由 $`T`$ 增至 $`T' = T + (k - 1) C_w`$，每个子词 $`u`$ 的频次由 $`C_u`$ 增至 $`C_u + m_u C_w`$。

先看样本内 MLE 的全局 NLL 增量：

$$
\begin{aligned}
\Delta\mathrm{NLL}_{\text{MLE}}(w) &= \mathrm{NLL}_1(V \setminus \lbrace w \rbrace) - \mathrm{NLL}_1(V) \\
&= \phi(T') - \phi(T) + \phi(C_w) \\
&\quad - \sum_u \big[\phi(C_u + m_u C_w) - \phi(C_u)\big]
\end{aligned}
$$

现在将词 $`w`$ 自身在删词前的样本内贡献 $`\phi(C_w) = C_w \ln C_w`$ 替换为文档级留一贡献：

$$
\begin{aligned}
\Phi_{\text{LOO}}(w) &= \sum_{d:\thinspace C_{d,w} \gt 0} C_{d,w}\thinspace \ln(C_w - C_{d,w} + \varepsilon) \\
\delta\Phi(w) &= \min\big(0,\thinspace \Phi_{\text{LOO}}(w) - C_w \ln C_w\big)
\end{aligned}
$$

其中 $`\delta\Phi(w) \le 0`$ 就是词 $`w`$ 的文档级 LOO 修正量（通过单遍自洽直方图流扫算得，多轮剪枝中沿用初值避免重扫全语料；外部无语料 `Tokenizer(..., drop_dead=True)` 时取 $`\varepsilon = 0,\; \delta\Phi(w) = 0`$ 退化为纯 MLE）。记平滑总词次 $`\tilde{T} = T + \varepsilon |V|`$、平滑子词频次 $`\tilde{C}_u = C_u + \varepsilon`$，将 $`C_w \ln \tilde{T}`$ 与 $`\sum_u m_u C_w \ln \tilde{T} = k C_w \ln \tilde{T}`$ 配对提出以消除大数相减误差，得到 1 阶文档级 LOO 删除熵损的近似（单位：nat）：

$$
\begin{aligned}
\Delta\mathrm{NLL}_{\text{del}}^{(1)}(w) &= C_w \ln\frac{C_w}{\tilde{T}} + \delta\Phi(w) \\
&\quad + \big[T + (k-1) C_w\big]\ln\left(1 + \frac{(k-1) C_w}{\tilde{T}}\right) \\
&\quad - \sum_u \left[\tilde{C}_u \ln\left(1 + \frac{m_u C_w}{\tilde{C}_u}\right) + m_u C_w \ln\frac{\tilde{C}_u + m_u C_w}{\tilde{T}}\right]
\end{aligned}
$$

只指定 `min_compression` 时，Grow 停止探针会在当前分词上重新计算完整的留一目标：$`\sum_d T_d\ln(T-T_d+\varepsilon |V|)-\sum_w \Phi_{\text{LOO}}(w)`$，其中 $`T_d`$ 是第 $`d`$ 篇的 token 数。Prune 的逐词估计只对候选词自身做留一修正，子词与总长度的增量使用汇总计数。

所有 256 个单字节恒取 $`+\infty`$ 保底保留。当 $`|V| \gt K`$ 时，每轮按上式（并结合 3.5 节约束求解器）逐轮减半至 $`\max(K, \lfloor |V| / 2 \rfloor)`$、回流频次并消除死词，到达 $`|V| \le K`$ 后再执行至多 2 轮等分约束清理，清除剩余 $`\Delta\mathrm{NLL}_{\text{del}}^{(1)}(w) \lt 0`$ 的过拟合词。

### 3.4 Prune 阶段（高阶）：$`\text{BPB-}n`$ 与高阶 LOO 删词微扰

#### 为什么需要高阶指标 $`\text{BPB-}n`$ 与 $`\text{BPB-}\infty`$

**分词越短，就越容易预测吗？** B/Tok 只统计每个 token 平均覆盖多少字节，BPB-1 则看不考虑前文时的预测代价。要衡量前文对预测的帮助，需要将两种词表交给同一类条件语言模型来比较。

设分词器 $`\tau`$ 将每篇文档 $`d`$（原始 UTF-8 字节长度为 $`L_d`$）确定性地切分为 token 序列 $`(x_1, x_2, \dots, x_{T_d})`$。先用 $`\tau`$ 对训练集分词，在其 token 序列上拟合一个词级 $`n`$-gram 统计语言模型 $`P^{(n)}`$（BytePiece 采用 [`any-gram`](https://github.com/bojone/any-gram) 的 Shrinkage-MKN 模型——一种能对任意长度低频上下文做自动平滑回退的统计语言模型），再在留出测试集上计算每字节平均条件负对数似然（单位：bit/byte）：

$$
\text{BPB-}n(\tau) = -\frac{1}{\sum_{d} L_d} \sum_{d} \sum_{t=1}^{T_d} \log_2 P^{(n)}\big(x_t \mid x_{\max(1,\thinspace t - n + 1) : t - 1}\big)
$$

这一指标有三条核心性质：
- **跨分词器公平可比**：分母是原始 UTF-8 字节总数 $`\sum_d L_d`$ 而非 token 数，因此不同词表大小、不同算法（Unigram / BPE / 纯字节级）的得分处于同一尺度，越低越好；
- **从 1 阶到无穷阶的统一谱系**：$`n = 1`$ 时退化为忽略上下文的传统 1 阶交叉熵 $`\text{BPB-1}`$；$`n \ge 2`$ 利用最长 $`n - 1`$ 个前文 token 的条件依赖；$`n = \infty`$（$`\text{BPB-}\infty`$）则利用文档内全部可用前文，作为轻量、可复现的下游 LLM 探针；
- **揭示 1 阶与高阶的优化分歧**：1 阶模型为了减少独立预测步数，倾向把较长短语直接粘成一个低频整词；而在有限训练语料下，这些过度粘连的长词会割裂子词间的上下文共享，反而推高留出集的条件交叉熵 $`\text{BPB-}n`$ / $`\text{BPB-}\infty`$。

![900 MB 语料上 BPB-1 和 BPB-∞ 的排名对比](assets/bpb_rank_inversion.svg)

#### 高阶剪枝流程

当用户指定 `order=n`（正整数 $`n \ge 2`$ 或 `'inf'`）时，BytePiece 保持 **1 阶 $`1.5\times`$ Grow 阶段完全不变**，仅在 Prune 阶段将 1 阶文档级 LOO 删词代价自然推广为高阶 $`n`$-gram 文档级 LOO 删词一阶微扰：

1. **全语料编码与后缀自动机建模**：用当前候选词表 $`V`$ 对全语料做确定性全局 Viterbi 编码得到文档级 token 序列，并在其上通过 `any-gram` 构建后缀自动机（SAM，一种在线性时间与线性空间内支持查询任意长度前文频次的数据结构）及全阶平滑折扣参数。
2. **估计删除代价**。禁用整词 $`w`$，找出它的一阶最优替代切分 $`(u_1,\dots,u_k)`$。设 $`h_t`$ 是出现位置 $`t`$ 的前文，$`y_t`$ 是下一个词。记 $`\ell(x \mid h) = -\log_2 P_{\text{LOO}}^{(n)}(x \mid h)`$。删除代价包含两部分：替代词片自身的代价变化 $`L_t`$，以及后继词看到不同前文时的代价变化 $`R_t`$。只写出第一个后继词，得到

$$
\begin{aligned}
L_t &= \sum_{j=1}^k \ell(u_j \mid h_t, u_{\lt j}) - \ell(w \mid h_t) \\
R_t &= \ell(y_t \mid h_t, u_1,\dots,u_k) - \ell(y_t \mid h_t, w) \\
\Delta\mathrm{NLL}^{(n)}_{\text{del}}(w) &\approx \sum_{t:\thinspace x_t = w} (L_t + R_t)
\end{aligned}
$$

其中 $`u_{\lt j}`$ 是已经预测的替代词片。文档末尾没有后继词，$`R_t = 0`$。实际实现最多考虑 $`\min(8,n-1)`$ 个后继词。原切分与替代切分使用相同的留一扣减，详见 [any-gram 的删词微扰推导](https://github.com/bojone/any-gram/blob/main/docs/algorithm.md)第 6 节。

3. **分两轮剪枝**。若 $`\Delta\mathrm{NLL}^{(n)}_{\text{del}}(w) \lt 0`$，拆开这个词预计有助于降低交叉熵。每轮根据剩余预算选择待删词，再重新分词、更新计数。最后保留全部单字节并迭代去除死词。输出仍是标准 Unigram 词表。

### 3.5 统一约束优化：词表上限与最小压缩率

词表大小影响嵌入层的参数量，序列长度则影响下游训练的计算量。用 $`K`$ 表示词表上限、$`C`$ 表示训练集压缩率下限，可将训练目标写成：

$$
\min_V \text{BPB-}n(V)\qquad\text{s.t.}\qquad |V|\leq K,\quad B/\text{tok}(V)\geq C
$$

设当前候选词表 $`V_0`$ 切分全语料的总 token 数为 $`T_0`$，待评估的多字节候选词为 $`w_1, \dots, w_M`$。为每个候选词引入 0-1 决策变量 $`x_i \in \{0, 1\}`$（$`x_i = 1`$ 表示删除词 $`w_i`$），记其删词熵损为 $`\Delta_i = \Delta\mathrm{NLL}^{(n)}_{\text{del}}(w_i)`$、单独删除时的 token 增量为 $`\delta_i = (k_i - 1) C_{w_i}`$。对任意待删子集 $`S \subseteq \{1, \dots, M\}`$，记线性目标增量 $`\Delta(S) = \sum_{i \in S} \Delta_i`$ 与一阶 token 增量 $`T(S) = \sum_{i \in S} \delta_i`$。目标转化成：在至少删除 $`D = \max(0,\, |V_0| - K)`$ 个词、且 token 增量不超过预算 $`B_{\text{tok}} = \max(0,\, B / C - T_0)`$（未设 $`C`$ 时 $`B_{\text{tok}} = +\infty`$）的条件下，最小化 $`\Delta(S)`$。

1. **拉格朗日松弛与单调二分求解**：为压缩率约束 $`T(S) \le B_{\text{tok}}`$ 引入非负惩罚系数（拉格朗日乘子）$`\lambda \ge 0`$，转为无预算约束的子问题：

$$
S^\ast(\lambda) = \mathop{\arg\min}_{|S| \ge D}\thinspace \Big[\Delta(S) + \lambda\thinspace T(S)\Big] = \mathop{\arg\min}_{|S| \ge D} \sum_{i \in S} (\Delta_i + \lambda\thinspace \delta_i)
$$

   其精确最优解一眼可得：对每个词算综合得分 $`s_i(\lambda) = \Delta_i + \lambda \delta_i`$ 并升序排列，**选出所有 $`s_i(\lambda) \lt 0`$ 的词；若不足 $`D`$ 个，则顺次补齐至前 $`D`$ 个**。

   更妙的是，$`T(S^\ast(\lambda))`$ 关于 $`\lambda \ge 0`$ 必然**单调不增**，用两行初等不等式即可证明：对任意 $`0 \le \lambda_1 \lt \lambda_2`$，记 $`S_1 = S^\ast(\lambda_1)`$、$`S_2 = S^\ast(\lambda_2)`$，由两者各自的最优性有：

$$
\begin{aligned}
\Delta(S_1) + \lambda_1 T(S_1) &\le \Delta(S_2) + \lambda_1 T(S_2) \\
\Delta(S_2) + \lambda_2 T(S_2) &\le \Delta(S_1) + \lambda_2 T(S_1)
\end{aligned}
$$

   将两式左右相加，$`\Delta(S_1)`$ 与 $`\Delta(S_2)`$ 恰好抵消，立即得到 $`(\lambda_2 - \lambda_1)\big(T(S_2) - T(S_1)\big) \le 0`$，因此 $`T(S_2) \le T(S_1)`$。

因此可以对乘子做一维二分。下表区分三种情况：

| 设置 | 何时发起剪枝 | 如何取舍 |
| :--- | :--- | :--- |
| 仅 K | 首次达到或越过生长门槛。 | 不限制 token 增量，取 $`\lambda=0`$。 |
| 仅 C | 达到 C 后逐轮比较留一目标，首次恶化后再生长两轮。 | 只删除有利且不超预算的词；若预算有余，不强求等于 C。 |
| K 和 C | 按 K 的生长门槛。 | 优先满足词表上限，再尽量满足压缩率下限。 |

2. **嵌套裂变保守上界与 2 轮等分闭环**：简单的一阶累加 $`\sum_{w \in S} (k_w - 1) C_w`$ 假设各词互不影响，但在批量删词时会低估“级联裂变”——例如删除 `机器学习` 原计划拆成 `机器 + 学习`（增量 $`2 - 1 = 1`$），若 `机器` 恰好也在同一批被删除，它还会进一步裂成 `机 + 器 + 学习`（真实增量为 $`3 - 1 = 2`$）。

   为了不引入任何人工经验校准系数，剪枝器在二分检验候选删除集 $`S`$ 时，直接临时屏蔽词表中的 $`S`$，仅对 $`S`$ 中的这几万个被删词串本身并行跑一次微型 Viterbi 切分（耗时约 2 毫秒，无需重扫全语料），得到每个被删词 $`w \in S`$ 在剩余词表 $`V \setminus S`$ 下的实际裂变段数 $`k_w(V \setminus S)`$，从而给出真实 token 增量的**嵌套裂变保守上界**：

$$
\widehat{\Delta T}_{\text{nested}}(S) = \sum_{w \in S} \big(k_w(V \setminus S) - 1\big)\thinspace C_w
$$

设第 $`r`$ 轮开始时还剩 $`m=2-r`$ 轮，按 $`(D_r,B_r)=(\lceil D/m\rceil,B_{\text{tok}}/m)`$ 分配本轮目标。验收时检查 $`\widehat{\Delta T}_{\text{nested}}(S^\ast(\lambda)) \le B_r`$。

> 单调性证明针对固定候选代价的线性子问题。整套算法还会重新分词并更新词频，因此不保证在所有可能词表中找到全局最优解。

### 3.6 与经典 BPE 的本质差异

表面上看，BytePiece 从 256 单字节逐轮合并相邻对的 Grow 阶段外壳与 BPE 相似，但在底层机制与计算复杂度上有四处本质不同：

1. **全局最优概率切分 vs 贪心规则重放**：BPE 产出有序合并规则表，训练与推理均只能按序贪心重放，无法全局最优切分，也无法做精确后验随机采样；BytePiece 始终维护无序概率词表，训练与推理均执行全局最优 Viterbi，完整保留双数组 Trie 高速解码与完美水塘采样。
2. **批量几何可逆生长 vs 单步串行不可逆合并**：标准 BPE 必须严格一次合并 1 对（50k 词表需约 50,000 步强串行依赖，难以吃满多核），且早期并入的过渡残片与幽灵词无法删除；BytePiece 依赖全局 Viterbi 而无需固定合并顺序，以 $`1.5\times`$ 步长仅需 **12～15 轮满核只读并行扫描**即可越过 $`1.5 K`$，每轮自动清幽灵、末尾经 Prune 阶段彻底清理过渡残片。
3. **无状态顺序流式 vs 全语料链表与倒排索引**：无空白切分时，标准 BPE（如 `SP-BPE-Raw`）必须在内存中维护全语料双向链表与倒排位置索引以支持原地改写，带来数十 GB 内存开销与密集随机内存跳转；BytePiece 全程顺序流式只读扫描，无倒排索引、无原地改写，因此在无预切分字节流上比第三方 BPE 快约一个数量级、峰值内存仅为其十分之一左右。
4. **零人工正则预切分**：经典 BPE 因只按频次 `1` 贪心合并，离了人工正则预切分（如 GPT-2 regex）会严重跨界粘连导致交叉熵崩塌；BytePiece 依靠 $`\Delta\mathrm{NLL}_{\text{merge}} \approx f(\mathrm{PMI} - 1)`$ 的内生互信息门控，零正则即可在压缩率与交叉熵上双双领先。

> [!NOTE]
> **历史演进注记**：早期版本（`0.6.3`～`0.9.3`）曾采用 6-gram 字节级语言模型（BNLM）单遍预切分候选词，并陆续演化出边界校准（`0.9.0`）、统一二分剪枝（`0.9.1`）、自适应平方根截断阈值（`0.9.2`）与双向融合（`0.9.3`）。自 `0.9.4` 起，随着单遍流式 Viterbi 引擎落地，Grow-and-Prune 在全规模上同时反超了历史 BNLM 路线的速度、内存、压缩率与 BPB，正式成为唯一训练引擎。

## 4. 完美采样

![确定性整段 Viterbi 解码与线性精确完美采样](assets/viterbi_sampling.svg)

在训练大模型时引入随机切分（Subword Regularization）可以增强模型的鲁棒性。我们希望从所有切分方案中按如下分布采样：

$$
P(\boldsymbol{w}) = \frac{\exp(\alpha S(\boldsymbol{w}))}{\sum_{\boldsymbol{w}' \in \Omega(\boldsymbol{c})} \exp(\alpha S(\boldsymbol{w}'))}, \qquad S(\boldsymbol{w}) = \sum_{i} s(w_i)
$$

这里 $`\alpha`$ 是逆温度。取 0 时在所有合法切分间均匀采样；趋于无穷时，概率集中在得分最高的切分上。接口中负数另有含义：直接执行确定性 Viterbi。

### 4.1 朴素二选一采样的问题

一种直观的修改是在 Viterbi 更新时，用概率 $`\sigma(\alpha(s_{\text{new}} - s_{\text{old}}))`$ 决定是否接受新方案。但这相当于让先到的候选者反复接受后来者的“二选一挑战”。例如三个得分相同的方案依次到达，前两个先以 $`1/2`$ 概率决胜，胜者再与第三个以 $`1/2`$ 概率决胜，最终三者概率变为 $`1/4, 1/4, 1/2`$——越晚到达（通常越短）的方案越占便宜，破坏了分布。

### 4.2 基于水塘采样的精确递推

定义前缀 $`c_1 \cdots c_e`$ 所有切分方案的配分函数（归一化因子）：

$$
Z(e) = \sum_{\boldsymbol{w} \in \Omega(c_1 \cdots c_e)} \exp(\alpha S(\boldsymbol{w})) = \sum_{0 \le s \lt e} Z(s) \exp\big(\alpha \cdot s(c_{s+1} \cdots c_e)\big)
$$

在对数空间下，用 $`\mathrm{logsumexp}`$ 替代 Viterbi 中的 $`\max`$ 即可递推 $`Z^{\log}(e) = \log Z(e)`$：

$$
Z^{\log}(e) = \mathop{\mathrm{logsumexp}}_{0 \le s \lt e} \Big[ Z^{\log}(s) + \alpha \cdot s(c_{s+1} \cdots c_e) \Big]
$$

由于到达同一终点 $`e`$ 的候选起点 $`s`$ 是逐个处理的，我们维护当前累积配分 $`Z^{\log}_{\text{acc}}`$。每当一个新候选得分 $`x = Z^{\log}(s) + \alpha \cdot s(c_{s+1}\cdots c_e)`$ 到达时：

1. 更新累积配分：$`Z^{\log}_{\text{new}} = \mathrm{logsumexp}(Z^{\log}_{\text{acc}}, x)`$；
2. 以概率 $`p = \exp(x-Z^{\log}_{\text{new}})`$ 将 $`r(e)`$ 替换为新候选。

由数学归纳法（水塘采样 / Reservoir Sampling），在处理完所有起点后，$`r(e)`$ 恰好以正比于 $`\exp(Z^{\log}(s) + \alpha \cdot s(c_{s+1}\cdots c_e))`$ 的概率选中起点 $`s`$；而前缀 $`c_1 \cdots c_s`$ 本身也是按相同规则独立采样的。因此从 $`e = l`$ 回溯得到的完整切分方案 $`\boldsymbol{w}`$ 严格服从目标分布 $`P(\boldsymbol{w}) \propto \exp(\alpha S(\boldsymbol{w}))`$。

这就是**完美采样**：它与枚举全部切分再做 Subword Regularization 完全等价，但保持了与 Viterbi Decoding 相同的 $`\mathcal{O}(l \cdot L_{\max})`$ 线性复杂度。其中 $`l`$ 为特殊符号之间的整段纯文本长度，因此在任意常规长度（不超过 1 GB 安全上限）的输入上，采样结果严格等价于对整段文本枚举全部切分再做 Subword Regularization。

## 参考文献

1. 苏剑林. [BytePiece：更纯粹、更高压缩率的Tokenizer](https://kexue.fm/archives/9752), 2023.
2. 苏剑林. [最小熵原理（二）：“当机立断”之词库构建](https://kexue.fm/archives/5476), 2018.
3. 苏剑林. [随机分词浅探：从Viterbi Decoding到Viterbi Sampling](https://kexue.fm/archives/9768), 2023.
4. 苏剑林. [随机分词再探：从Viterbi Sampling到完美采样算法](https://kexue.fm/archives/9811), 2023.
5. Kudo, T. [Subword Regularization: Improving Neural Network Translation Models with Multiple Subword Candidates](https://arxiv.org/abs/1804.10959), 2018.
6. 苏剑林. [从子串到词：无监督分词的边界校准](https://kexue.fm/archives/12036), 2026.（历史 BNLM 路线，`0.6.3`～`0.9.3`）
7. 苏剑林. [截断阈值的 Scaling Law（min_count='auto'）](https://kexue.fm/archives/12042), 2026.（历史 BNLM 路线，`0.6.3`～`0.9.3`）
