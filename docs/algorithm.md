[中文|[English](algorithm_en.md)]

# BytePiece 算法数学原理

BytePiece 是一个基于字节（Byte-based）的一元文法（Unigram）分词器。它的核心设计包含三部分：**以 UTF-8 字节为基本单元**、**以最大概率路径（Viterbi）进行分词**、**以确定性自底向上最小熵合并 + Grow-and-Prune 精剪进行无监督训练**。此外，它还提供了一种与 Subword Regularization 等价的线性复杂度随机分词算法（完美采样）。

本文档系统介绍这些组件的数学推导与性质。对应的代码实现解析见 [implementation.md](implementation.md)。

---

## 1. 基本单元与预处理

### 1.1 为什么选择字节（Byte）

设输入文本的 UTF-8 编码为字节序列 $`\boldsymbol{c} = (c_1, c_2, \dots, c_l)`$，其中 $`c_i \in \{0, 1, \dots, 255\}`$。以字节为基本单元有两个关键优势：

1. **无 OOV 与无损重构**：词表中固定包含全部 256 个单字节 token，任何输入都能被切分并逐字节无损还原；不同字节的信息熵相对均匀，避免了字符级（Char-based）建模中“一个汉字与一个英文字母表面长度相同、信息量却相差 2～3 倍”的偏置。
2. **语言无关**：不依赖空格、标点或特定语言的正则规则来定义“词”，完全由语料的统计规律驱动。

### 1.2 归一化与分块策略

在训练和分词前，文本统一先做 **NFC 归一化**（$`x \mapsto \mathrm{NFC}(x)`$），保证组合字符（如 `e` + `\u0301` 与 `é`）有一致的编码。

自 **v0.8.2** 起，**换行符 `\n` 不再具有任何特殊边界地位**，与空格、标点一样作为普通字节参与统计与切分，`:\n    `、`\n    ` 等跨行结构可自然合并为单个 token（v0.8.1 及更早版本按行强制切分，跨行合并被禁止）。训练与推理按各自的最优性质处理长文本：

- **推理：整段精确解码**：确定性与随机分词均直接对特殊符号之间的整段纯文本做无界 DP（仅对超过 1 GB 的极端单段退回 1 GB 回溯滑窗，防止 `int32_t` 索引溢出并封顶回溯内存）。由于每个起点只向其后 $`M`$ 字节（最长 token 长度）松弛，前向分数只需 $`\mathcal{O}(M)`$ 的环形缓冲，回溯表仅占 1 字节/字节；因此常规长度文本的确定性切分严格等于全局最优 Viterbi，随机切分严格等于全长玻尔兹曼采样，不存在窗口边界近似。
- **训练：整段精确单遍解码（16 MiB 安全封顶）**：除文档边界与 `isolate_digits` 外不做任何正则或空白预切分。每轮全语料 Viterbi 与推理共享完全一致的整段精确解码器——对一切常规文档（$`\le 16`$ MiB）一次解完、无窗口边界近似；仅对极端超长单段（$`> 16`$ MiB）按安全上限回退到距末尾至少 $`M`$ 字节处分块并通过 `prev_tail` 无缝拼接相邻对，兼顾理论严格性与多核内存安全。

此外有两个可选的训练约束：

- **`ensure_unicode`（默认开启）**：在自底向上合并阶段启用 **6 态 UTF-8 合法前缀门控**（见 3.2 节），允许 2～4 字节字符沿合法字节前缀逐轮闭合，同时禁止一切跨字符残字节拼接，并在最终剪枝前将极少数未闭合过渡前缀的频次守恒回流至单字节，从而保证所有多字节 token 都是合法的独立 Unicode 字符串。
- **`isolate_digits`（默认关闭）**：将所有十进制数字单独作为最小分块单位，使词表中不会出现包含多位数字或数字与文字混合的 token。

---

## 2. 分词算法：Unigram 模型与 Viterbi Decoding

### 2.1 最大似然目标

设词表为 $`\mathcal{V}`$，每个 token $`w \in \mathcal{V}`$ 具有概率 $`p(w)`$（训练中由归一化频次估计）。对于字节序列 $`\boldsymbol{c} = c_1 c_2 \cdots c_l`$，记其所有可能切分方案的集合为 $`\Omega(\boldsymbol{c})`$。Unigram 分词选择联合概率最大的切分方案 $`\boldsymbol{w} = (w_1, w_2, \dots, w_k)`$：

$$\boldsymbol{w}^{\ast} = \mathop{\arg\max}_{\boldsymbol{w} \in \Omega(\boldsymbol{c})} P(\boldsymbol{w}) = \mathop{\arg\max}_{(w_1,\dots,w_k)} \prod_{i=1}^{k} p(w_i)$$

从信息论角度看，$`-\log P(\boldsymbol{w}) = \sum_i [-\log p(w_i)]`$ 正是该切分方案在概率模型下的编码码长（最小描述长度），因此最大化联合概率等价于**最小化交叉熵码长（BPB）**，也与大语言模型的最大似然训练目标一致。

**字节级闭合性**：由于全部 256 个单字节始终在词表内且共同参与归一化（$`\sum_{w \in \mathcal{V}} p(w) = 1`$），任意字节串均可被切分，无需 `<unk>`。因此 BytePiece 在整个字节串空间上定义了**严格归一化的完备概率模型**；相比之下，开放字符集的 Unigram 模型需为无穷未知字符集合额外引入 $`P(\text{<unk>}) \cdot Q(w \mid \text{<unk>})`$ 近似，若将集合概率直接视为单个未知字的概率，会导致总概率泄漏（$`>1`$）。

### 2.2 动态规划求解

在对数空间下，令 $`s(w) = \log p(w)`$（若 $`w \notin \mathcal{V}`$，则 $`s(w) = -\infty`$）。记 $`S^{\ast}(e)`$ 为前缀 $`c_1 c_2 \cdots c_e`$ 的最优切分得分，$`S^{\ast}(0) = 0`$，则有递推式：

$$S^{\ast}(e) = \max_{0 \le s < e} \Big[ S^{\ast}(s) + s(c_{s+1} \cdots c_e) \Big]$$

同时记录取得最大值的起点 $`r(e) = \arg\max_s [\cdots]`$，从 $`e = l`$ 回溯即可还原最优切分。若词表中最长 token 的字节数为 $`L_{\max}`$，利用 Trie 或双数组 Trie 在每个起点扫描所有在词表中的前缀匹配，总时间复杂度为 $`\mathcal{O}(l \cdot L_{\max})`$，关于文本长度 $`l`$ 是严格线性的。

**平局规则**：当多种切分得分严格相等时，在同一终点 $`e`$ 处优先保留**更长**的 token（对应更小的起点 $`s`$，即使用严格大于 `>` 更新最大值）。

---

## 3. 训练算法：确定性自底向上最小熵合并（v0.9.4 起）

自 **v0.9.4** 起，BytePiece 正式移除了历史上的 BNLM（Byte-based N-gram Language Model）预切分管线，回归并彻底工程化了[《最小熵原理（二）：“当机立断”之词库构建》](https://kexue.fm/archives/5476)中的局部最小熵合并准则：**从 256 个单字节起步，沿无截断的 $`1.5\times`$ 几何步长经多轮全语料确定性 Viterbi 切分与精确一元合并熵减批量生长，在首个满足 $`|V| \ge 1.5 K`$ 的生长节点处通过精确删除熵损剪回目标词表 $`K`$（Grow-and-Prune）**。整个流程完全对称、无方向偏好、无人工预切分正则、无频次截断超参，且多档导出与单档独立训练严格逐位一致。

### 3.1 最小熵合并目标：精确一元负对数似然下降量

设第 $`r`$ 轮的当前词表为 $`V_r`$（起点 $`V_0 = \{0, 1, \dots, 255\}`$），用当前词表对全语料做确定性全局 Viterbi 编码后，总词次为 $`T = \sum_{x \in V_r} C_x`$，全语料的经验负对数似然（NLL，单位：nat）为：

$$\mathrm{NLL}_1(V_r) = -\sum_{x \in V_r} C_x \ln \frac{C_x}{T} = T \ln T - \sum_{x \in V_r} C_x \ln C_x$$

在当前切分流上，统计所有相邻 token 对 $`(u, v)`$ 的共现次数 $`C_{uv}`$（当 $`u = v`$ 时，对连续相同 token 段采用不重叠配对计数，保证 $`2 C_{uu} \le C_u`$）。若将 $`(u, v)`$ 合并为一个新词 $`w = u \circ v`$，有效合并次数为 $`f = \min(C_{uv}, C_u, C_v)`$（当 $`u = v`$ 时为 $`f = \min(C_{uu}, \lfloor C_u / 2 \rfloor)`$），合并后总词次降为 $`T - f`$。记 $`\phi(x) = x \ln x`$（$`\phi(0) = 0`$），则精确的一元 NLL 下降量（合并收益）为：

$$
\Delta\mathrm{NLL}_{\text{merge}}(u, v) = \phi(T) - \phi(T - f) + \phi(f) - \begin{cases}
\phi(C_u) - \phi(C_u - f) + \phi(C_v) - \phi(C_v - f), & u \neq v \\
\phi(C_u) - \phi(C_u - 2 f), & u = v
\end{cases}
$$

由于语料总字节数 $`N_0`$ 恒定，最大化 $`\Delta\mathrm{NLL}_{\text{merge}}(u, v)`$ 直接等价于最小化每字节交叉熵（BPB）。在 $`f \ll C_u, C_v \ll T`$ 下取一阶泰勒展开，即得[《最小熵原理（二）：“当机立断”之词库构建》](https://kexue.fm/archives/5476)中的经典近似：

$$\Delta\mathrm{NLL}_{\text{merge}}(u, v) \approx f \left(\ln \frac{f \cdot T}{C_u C_v} - 1\right) = f\big(\mathrm{PMI}(u, v) - 1\big)$$

这天然蕴含了“共现频次与点互信息 $`\mathrm{PMI} > 1`$”双重门控：词内部强绑定的字节/字对自动获得高正分，而跨越词边界的低互信息对（$`\mathrm{PMI} < 1`$）自动得到负分被拒之门外——无需任何人工正则预切分或 BNLM 即可自动发现完整词语与跨行结构。

### 3.2 多轮几何生长与 6 态 UTF-8 合法前缀门控

设传入的各目标词表尺寸（扣减 `<pad>`、`<bos>`、`<eos>` 及训练期预留特殊符号后）为 $`K_1, K_2, \dots`$，各自的过冲门槛为 $`K_{\text{grow}, i} = \lceil 1.5 K_i \rceil`$（纯单字节档 $`K_i \le 256`$ 直接由第 0 轮精确单字节频次导出），最大门槛为 $`K_{\text{grow}} = \max_i K_{\text{grow}, i}`$。算法从 $`V_0`$ 出发沿固定 $`1.5\times`$ 几何轨迹迭代生长（不因具体 $`K_i`$ 中途截断步长），直到首次满足 $`|V_t| \ge K_{\text{grow}}`$：

1. **第 0 轮（256 单字节稠密统计）**：不执行 Viterbi，直接单遍扫描原始字节流，用 $`256 \times 256`$ 稠密计数表求得全部 2 字节相邻对的精确频次与 $`\Delta\mathrm{NLL}_{\text{merge}}`$，选出前 256 个最高收益对加入词表（规模达 512）。
2. **第 $`r`$ 轮（$`|V_r| < K_{\text{grow}}`$，批量几何步长 $`g = 1.5`$）**：
   - 用当前词表构建 Double-Array Trie 并对全语料执行**单遍全局 Viterbi 解码**，在同一遍扫描中同步累加每个词的精确频次 $`C_x`$ 与所有相邻对频次 $`C_{uv}`$；
   - 将满足 $`\Delta\mathrm{NLL}_{\text{merge}}(u, v) > 0`$ 且拼接长度 $`|u| + |v| \le L_{\max}`$ 的候选对按 $`(-\Delta\mathrm{NLL}_{\text{merge}}, -C_{uv}, u, v)`$ 确定性排序，取前 $`\max(|V_{\text{alive}}| + 1, \lfloor 1.5 |V_{\text{alive}}| \rfloor) - |V_{\text{alive}}|`$ 个尚未尝试过的新词加入词表（仅受 $`2^{20}`$ 实现打包上限封顶，不对 $`K_{\text{grow}}`$ 做硬截断）；
   - 同步清理本轮 Viterbi 下频次归零的幽灵多字节词（将其记入已尝试集合不再重复添加；因其在任何相邻对中均未出现，直接移除不影响本轮统计精确性）。
3. **6 态 UTF-8 合法前缀门控（`ensure_unicode=True`）**：
   多字节 UTF-8 字符（3 字节汉字、4 字节 Emoji）通过两两合并必然经历 2 字节或 3 字节的过渡前缀（例如 `E4` $`\to`$ `E4 B8` $`\to`$ `E4 B8 AD`）。为了既允许合法字符逐轮闭合、又彻底封杀跨字符残字节拼接（如 `续字节 + 合法字` 或 `合法字 + 半截字`），算法为每个词片预计算 1 字节状态 $`k(w) \in \{0, 1, 2, 3, 4, 5\}`$：
   - $`k = 0`$（`COMPLETE`）：合法完整 UTF-8 串（含 ASCII 与完整多字节字符/词）；
   - $`k = 1`$（`CONT`）：单个 UTF-8 续字节（$`0\text{x}80 \sim 0\text{xBF}`$）；
   - $`k = 2, 3, 4`$（`NEED1 / NEED2 / NEED3`）：单个合法多字节字符的真前缀，尚缺 $`k - 1`$ 个续字节闭合；
   - $`k = 5`$（`INVALID`）：非法字节或过长/代理区前缀。

   仅当两相邻词片满足如下条件时才允许合并：

$$(k(u) = 0 \;\wedge\; k(v) = 0) \;\;\vee\;\; (2 \le k(u) \le 4 \;\wedge\; k(v) = 1)$$

4. **沿途分叉与末轮同步**：每个目标 $`K_i`$ 在词表规模首次满足 $`|V_r| \ge K_{\text{grow}, i}`$ 的节点处导出——直接复用该节点已算出的精确全语料 Viterbi 频次（若最高档的最后一轮新词尚未经过重切分同步，则先执行一次不计相邻对的纯 Viterbi 频次同步 `Final Sync` 再导出）。导出前若 `ensure_unicode=True`，剔除极少数仍未闭合的过渡前缀（$`k(w) \neq 0`$ 的多字节项），并将其频次守恒加回对应的单字节词片。

### 3.3 Grow-and-Prune 精剪枝（精确删除熵损与多档导出）

两两自底向上合并在生长过程中不可避免会产生少量过渡中间块（如 3 字节汉字的前 2 字节或长词中间片段），即便完整长词已生成，只要罕见语境中尚余几次出现，它们仍会占用词表名额。通过在**首个满足 $`|V_t| \ge \lceil 1.5 K_i \rceil`$ 的几何生长节点**拿到该词表的精确全语料 Viterbi 频次，再运行**精确删除熵损精剪枝（Grow-and-Prune）**，即可彻底清除过渡残片并导出目标词表 $`K_i`$（同时该引擎的 `drop_dead` 路径也用于 `Tokenizer(pieces, drop_dead=True)` 的外部词频表去死词）。由于主线生长轨迹与具体目标尺寸解耦，多档训练 `[200k, 150k, 100k, 50k]` 只需在主线每轮跨过 $`1.5 K_i`$ 时顺路复用本轮已算出的精确频次分叉精剪，**零额外语料扫描即可保证每一档与各自独立单训 100% 逐位一致**：

1. **冗余消除（Wasted Pieces）**：用当前词表构建 Unigram 模型 $`s(w) = \ln C_w - \ln \sum_{w'} C_{w'}`$，对每个词片自身做 Viterbi 分词；若 $`w`$ 的最优切分不是它本身（即存在 $`w = u_1 \circ u_2 \circ \cdots`$ 使得 $`\prod_i p(u_i) > p(w)`$），说明它永远不会被切出来，将其移除并回流频次，迭代直至收敛。
2. **熵损二分精选（$`n \to K`$）**：当词表数 $`n > K`$ 时，每轮按**删除该词导致的精确全局 NLL 增量 $`\Delta\mathrm{NLL}_{\text{del}}(w)`$** 降序保留前 $`\max(K, \lfloor n / 2 \rfloor)`$ 个，回流被删词频次并执行冗余消除，直至 $`n = K`$。

设当前总词次为 $`N = \sum_{w'} C_{w'}`$、$`p_w = C_w / N`$；对每个多字节词 $`w`$，在禁用整词边的约束下求最优替代切分 $`\mathrm{alt}(w) = (u_1, \dots, u_k)`$（子词 $`u`$ 重数 $`m_u`$，$`\sum_u m_u = k`$）。删除 $`w`$ 后总词次增至 $`N + (k - 1) C_w`$，精确总 NLL 增量为：

$$\Delta\mathrm{NLL}_{\text{del}}(w) = C_w \ln p_w + \big[N + (k - 1) C_w\big]\ln\Big(1 + (k - 1) p_w\Big) - \sum_{u} \Big[(C_u + m_u C_w)\ln(p_u + m_u p_w) - C_u \ln p_u\Big]$$

单字节恒取 $`+\infty`$ 优先保底，同分按 `(-count, -len, w)` 确定性决胜。

### 3.4 高阶语言模型剪枝（`order >= 2` / `'inf'`）

#### 什么是 $`\text{BPB-}n`$ 与 $`\text{BPB-}\infty`$

传统分词器通常以等权压缩率（`B/Tok`）或一元交叉熵（$`\text{BPB-1}`$）衡量词表好坏，但下游自回归大语言模型优化的是**给定前文上下文的下一个 token 条件概率**。为了在不训练完整神经网络的前提下衡量词表与下游 LLM 目标的契合度，我们引入高阶条件交叉熵指标 $`\text{BPB-}n`$（Bits Per Byte at order $`n`$）：

设分词器 $`\tau`$ 将每篇文档 $`d`$（原始 UTF-8 字节长度为 $`L_d`$）确定性地切分为 token 序列 $`(x_1, x_2, \dots, x_{T_d})`$。先用 $`\tau`$ 对训练集分词，在其 token 序列上拟合一个词级 $`n`$-gram 统计语言模型 $`P^{(n)}`$（BytePiece 采用 [`any-gram`](https://github.com/bojone/any-gram) 的 Shrinkage-MKN 模型，支持任意有限阶 $`n \ge 1`$ 与无穷阶 $`n = \infty`$），再在留出测试集上计算每字节平均条件负对数似然（单位：bit/byte）：

$$\text{BPB-}n(\tau) = -\frac{1}{\sum_{d} L_d} \sum_{d} \sum_{t=1}^{T_d} \log_2 P^{(n)}\!\big(x_t \mid x_{\max(1,\, t - n + 1) : t - 1}\big)$$

这一指标有三条核心性质：
- **跨分词器公平可比**：分母是原始 UTF-8 字节总数 $`\sum_d L_d`$ 而非 token 数，因此不同词表大小、不同切分算法（Unigram / BPE / 字节级）的得分处于同一尺度，越低越好；
- **从一元到无穷阶的统一谱系**：$`n = 1`$ 时退化为忽略上下文的传统一元交叉熵 $`\text{BPB-1}`$；$`n \ge 2`$ 引入最长 $`n - 1`$ 个前文 token 的条件依赖；$`n = \infty`$（$`\text{BPB-}\infty`$）则利用文档内全部可用前文，作为轻量、可复现的下游 LLM 探针；
- **揭示 1 阶与高阶的优化分歧**：最小化 $`\text{BPB-1}`$ 假设相邻 token 相互独立，偏好将高频共现片段直接粘合为长词以减少独立预测步数；而在有限训练语料下，过度粘连的低频长词会割裂子词间的上下文共享，反而推高留出集的条件交叉熵 $`\text{BPB-}n`$ / $`\text{BPB-}\infty`$。

#### 高阶 Grow-and-Prune 剪枝流程

当用户指定 `order=n`（正整数 $`n \ge 2`$ 或 `'inf'`）时，BytePiece 保持 **1 阶自底向上 $`1.5\times`$ 最小熵生长阶段完全不变**，仅在跨过 $`|V_t| \ge \lceil 1.5 K_i \rceil`$ 的剪枝节点处，将剪枝准则从 1 阶删除熵损自然替换为基于 [`any-gram`](https://github.com/bojone/any-gram) 任意阶统计语言模型（sMKN）的**文档级留一法（LOO）删词一阶微扰**（`anygram_prune`）：

1. **全语料精确编码与任意阶建模**：用当前候选词表 $`V`$ 对全语料执行确定性全局 Viterbi 编码得到文档级 token 序列，并在其上无损构建 `any-gram` 的后缀自动机（SAM）与全阶 sMKN 折扣参数。
2. **文档级 LOO 删词一阶微扰**：对每个已出现的多字节词 $`w \in V`$，在禁用整词边的前提下求 1 阶 Viterbi 最优替代切分 $`\mathrm{alt}(w) = (u_1, \dots, u_k)`$（$`k \ge 2`$）。在语料中 $`w`$ 的每一处出现 $`(\dots, h_t, w, y_t, \dots)`$ 上，将 $`w`$ 替换为 $`(u_1, \dots, u_k)`$ 对文档级 LOO $`n`$-gram 负对数似然（单位：bit）的一阶微扰增量为：

$$\Delta\mathrm{NLL}^{(n)}_{\text{del}}(w) = -\sum_{t:\, x_t = w} \Big(\underbrace{\log_2 P^{(n)}_{\text{LOO}}(w \mid h_t) - \sum_{j=1}^{k} \log_2 P^{(n)}_{\text{LOO}}(u_j \mid h_t, u_{< j})}_{\text{左侧项：自身替换}} + \underbrace{\log_2 P^{(n)}_{\text{LOO}}(y_t \mid h_t, w) - \log_2 P^{(n)}_{\text{LOO}}(y_t \mid h_t, u_1, \dots, u_k)}_{\text{右侧项：后继上下文刷新}}\Big)$$

   其中 $`y_t`$ 为 $`w`$ 紧邻的后继 token（文档末尾时右侧项为 0）。左侧项衡量“把词 $`w`$ 拆开成 $`k`$ 个子词的直接条件代价变化”，右侧项衡量“把后续预测上下文从 $`w`$ 换为 $`(u_1, \dots, u_k)`$ 带来的泛化收益”；基准与微扰查询严格共用同一文档级 LOO 扣减（`loo=1.0`），彻底消除同文档记忆偏差（详细推导与共享节点扣减见 `any-gram` 的 `docs/algorithm.md` 第 6 节）。
3. **单轮精选与 `drop_dead` 收尾**：与 1 阶恒为正的 $`\Delta\mathrm{NLL}_{\text{del}}(w)`$ 不同，高阶微扰允许 $`\Delta\mathrm{NLL}^{(n)}_{\text{del}}(w) < 0`$（删除冗余粘连词反而直接降低高阶交叉熵）。按 $`\Delta\mathrm{NLL}^{(n)}_{\text{del}}(w)`$ 升序移除最弱的 $`|V| - K`$ 个多字节词（全部 256 个单字节保底保留，同分在 $`10^{-6}`$ bit 量化后按词长与字典序确定性决胜），最后执行 `drop_dead` 迭代消除自重分词死词并更新精确词频。产出仍是标准 BytePiece Unigram 词表，推理速度、模型格式与完美采样与 1 阶完全一致。

### 3.5 与经典 BPE 及历史 BNLM 的本质差异

表面上看，BytePiece（自 `0.9.4` 起）从 256 单字节逐轮合并相邻对的生长外壳与 BPE 相似，但在底层机制与计算复杂度上有四处本质不同：

1. **全局最优概率切分 vs 贪心规则重放**：BPE 产出有序合并规则表，训练与推理均只能按序贪心重放，无法全局最优切分，也无法做精确后验随机采样；BytePiece 始终维护无序概率词表，训练与推理均执行全局最优 Viterbi，完整保留双数组 Trie 高速解码与完美水库采样。
2. **批量几何可逆生长 vs 单步串行不可逆合并**：标准 BPE 必须严格一次合并 1 对（50k 词表需 ~50,000 步强串行依赖，难以吃满多核），且早期并入的过渡残片与幽灵词无法删除；BytePiece 依赖全局 Viterbi 而无需固定合并顺序，以 $`1.5\times`$ 步长仅需 **12～15 轮满核只读并行扫描**即可越过 $`1.5 K`$，每轮自动清幽灵、末尾 Grow-and-Prune 彻底清理过渡残片。
3. **无状态顺序流式 vs 全语料链表与倒排索引**：无空白切分时，标准 BPE（如 `SP-BPE-Raw`）必须在内存中维护全语料双向链表与倒排位置索引以支持原地改写，带来数十 GB 内存开销与密集随机内存跳转；BytePiece 全程只读顺序扫描（整段精确单遍解码 + 8 字节紧凑哈希 + 超限 `pread`），无倒排索引、无原地改写，因此在无预切分字节流上比第三方 BPE 快约一个数量级、峰值内存仅为其十分之一左右。
4. **零人工正则预切分**：经典 BPE 因只按频次 `1` 贪心合并，离了人工正则预切分（如 GPT-2 regex）会严重跨界粘连导致交叉熵崩塌；BytePiece 依靠 $`\Delta\mathrm{NLL}_{\text{merge}} \approx f(\mathrm{PMI} - 1)`$ 的内生互信息门控，零正则即可在压缩率与交叉熵上双双领先。

> **历史演进注记（`0.6.3`～`0.9.3` 的 BNLM 路线）**：早期版本为规避当年纯 Python 迭代合并的耗时，采用 6-gram 字节级语言模型（BNLM）单遍预切分候选词，并陆续演化出显式 BOW/EOW 边界校准（`0.9.0`）、统一二分剪枝（`0.9.1`）、自适应平方根截断阈值（`0.9.2`）与双向融合（`0.9.3`）。随着 C++17 单遍流式 Viterbi 吞吐突破 1 GB/s 与紧凑 8 字节分片计数落地，自底向上最小熵合并在 96 MB～10 GB 全规模上同时反超 `0.9.3` 的速度、内存、压缩率与 BPB，且彻底移除了 `order / min_count / direction / boundary_calibration` 全部超参，遂于 `0.9.4` 正式取代 BNLM 成为唯一训练引擎。

## 4. 随机分词：从 Viterbi Sampling 到完美采样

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

由于到达同一终点 $`e`$ 的候选起点 $`s`$ 是逐个处理的，我们维护当前累积配分 $`Z^{\log}_{\text{acc}}`$。每当一个新候选得分 $`x = Z^{\log}(s) + \alpha s(c_{s+1}\cdots c_e)`$ 到达时：

1. 更新累积配分：$`Z^{\log}_{\text{new}} = \mathrm{logsumexp}(Z^{\log}_{\text{acc}}, x)`$；
2. 以概率 $`p = \exp(x - Z^{\log}_{\text{new}}) = \dfrac{\exp(x)}{\exp(Z^{\log}_{\text{acc}}) + \exp(x)}`$ 接受新候选作为 $`r(e)`$。

由数学归纳法（水塘采样 / Reservoir Sampling），在处理完所有起点后，$`r(e)`$ 恰好以正比于 $`\exp(Z^{\log}(s) + \alpha s(c_{s+1}\cdots c_e))`$ 的概率选中起点 $`s`$；而前缀 $`c_1 \cdots c_s`$ 本身也是按相同规则独立采样的。因此从 $`e = l`$ 回溯得到的完整切分方案 $`\boldsymbol{w}`$ 严格服从目标分布 $`P(\boldsymbol{w}) \propto \exp(\alpha S(\boldsymbol{w}))`$。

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
