[中文|[English](algorithm_en.md)]

# BytePiece 算法数学原理

BytePiece 是一个基于字节（Byte-based）的一元文法（Unigram）分词器。它的核心设计包含三部分：**以 UTF-8 字节为基本单元**、**以最大概率路径（Viterbi）进行分词**、**以字节级 N-gram 语言模型（BNLM）进行无监督训练**。此外，它还提供了一种与 Subword Regularization 等价的线性复杂度随机分词算法（完美采样）。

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

- **推理：整段精确解码**：确定性与随机分词均直接对特殊符号之间的整段纯文本做无界 DP（仅对超过 1 GB 的极端单段退回 1 GB 回溯滑窗，防止 `int32_t` 索引溢出并封顶回溯内存）。由于每个起点只向其后 $`M`$ 字节（最长 token 长度）松弛，前向分数只需 $`\mathcal{O}(M)`$ 的环形缓冲，回溯表仅占 1 字节/字节；因此常规长度文本的确定性切分严格等于全局最优 Viterbi，随机切分严格等于全长玻尔兹曼采样，不存在窗口边界近似。对于不含跨行词片的旧版词表，编码结果与 `0.6.3` 一致（仅个别等概率路径在 1 ULP 浮点平局下顺序可能互换，总概率不变）。
- **训练：8 KB 状态汇聚滑窗**：N-gram 统计与候选词剪枝均不使用滑窗；除文档边界与 `isolate_digits` 外不做预切分，仅 BNLM 预分词用内部 8 KB 窗口限制回溯表内存。非末窗将 $`n`$ 个状态的最优路径同步回推，直至汇聚到同一历史节点并退回词首（状态 $`0`$）后提交前缀；若整个窗口尚未汇聚（如落在超长词内部），则将窗口翻倍重算。由马尔可夫无后效性，同一位置同一状态的未来演化完全一致，因此**全状态汇聚后提交的前缀严格等于整段无窗 BNLM**（除浮点平局舍入外，不存在视野截断近似）。

此外有三个可选的训练约束：

- **`ensure_unicode`（默认开启）**：禁止在 UTF-8 后续字节（即 $`128 \le c_i < 192`$，二进制形如 `10xxxxxx`）处开始一个新 token，从而保证多字节 token 都是合法的 Unicode 字符串。
- **`isolate_digits`（默认关闭）**：将所有十进制数字单独作为最小分块单位，使词表中不会出现包含多位数字或数字与文字混合的 token。
- **`boundary_calibration`（自 v0.9.0 起默认开启）**：在初版 BNLM 预分词与剪枝后，用校准词表估计字节级的**词首（BOW）与词结束（EOW）概率**，修正发射项 $`E(i,0)`$ 与转移矩阵 $`T_{u,v}`$ 后重切分一次语料（详见 3.4 节）；设为 `False` 时退化为经典两遍 BNLM。

---

## 2. 分词算法：Unigram 模型与 Viterbi Decoding

### 2.1 最大似然目标

设词表为 $`\mathcal{V}`$，每个 token $`w \in \mathcal{V}`$ 具有概率 $`p(w)`$（训练中由归一化频次估计）。对于字节序列 $`\boldsymbol{c} = c_1 c_2 \cdots c_l`$，记其所有可能切分方案的集合为 $`\Omega(\boldsymbol{c})`$。Unigram 分词选择联合概率最大的切分方案 $`\boldsymbol{w} = (w_1, w_2, \dots, w_k)`$：

$$\boldsymbol{w}^{\ast} = \mathop{\arg\max}_{\boldsymbol{w} \in \Omega(\boldsymbol{c})} P(\boldsymbol{w}) = \mathop{\arg\max}_{(w_1,\dots,w_k)} \prod_{i=1}^{k} p(w_i)$$

从信息论角度看，$`-\log P(\boldsymbol{w}) = \sum_i [-\log p(w_i)]`$ 正是该切分方案的最短编码长度（最小描述长度），因此最大化概率等价于**最大化压缩率**，也与大语言模型的最大似然训练目标一致。

**字节级闭合性**：由于全部 256 个单字节始终在词表内且共同参与归一化（$`\sum_{w \in \mathcal{V}} p(w) = 1`$），任意字节串均可被切分，无需 `<unk>`。因此 BytePiece 在整个字节串空间上定义了**严格归一化的完备概率模型**；相比之下，开放字符集的 Unigram 模型需为无穷未知字符集合额外引入 $`P(\text{<unk>}) \cdot Q(w \mid \text{<unk>})`$ 近似，若将集合概率直接视为单个未知字的概率，会导致总概率泄漏（$`>1`$）。

### 2.2 动态规划求解

在对数空间下，令 $`s(w) = \log p(w)`$（若 $`w \notin \mathcal{V}`$，则 $`s(w) = -\infty`$）。记 $`S^{\ast}(e)`$ 为前缀 $`c_1 c_2 \cdots c_e`$ 的最优切分得分，$`S^{\ast}(0) = 0`$，则有递推式：

$$S^{\ast}(e) = \max_{0 \le s < e} \Big[ S^{\ast}(s) + s(c_{s+1} \cdots c_e) \Big]$$

同时记录取得最大值的起点 $`r(e) = \arg\max_s [\cdots]`$，从 $`e = l`$ 回溯即可还原最优切分。若词表中最长 token 的字节数为 $`m`$，利用 Trie 或双数组 Trie 在每个起点扫描所有在词表中的前缀匹配，总时间复杂度为 $`\mathcal{O}(l \cdot m)`$，关于文本长度 $`l`$ 是严格线性的。

**平局规则**：当多种切分得分严格相等时，在同一终点 $`e`$ 处优先保留**更长**的 token（对应更小的起点 $`s`$，即使用严格大于 `>` 更新最大值）。

---

## 3. 训练算法：Byte-based N-gram Language Model（BNLM）

传统的 Unigram 训练（如 SentencePiece）需要先枚举大量种子子串，再运行多轮 EM 迭代与剪枝。BytePiece 提出了一种无需 EM 的无监督新词发现方案，最早源于[《基于语言模型的无监督分词》](https://kexue.fm/archives/3956)。

### 3.1 从 Unigram 到 N-gram 字标注

假设一个词 $`w = c_1 c_2 \cdots c_k`$，经典 BNLM 用子串概率近似其成词概率，按条件概率链式法则展开（边界事件的显式修正见 3.4 节）：

$$p(w) \approx P(c_1, \dots, c_k) = p(c_1) \, p(c_2 \mid c_1) \, p(c_3 \mid c_1 c_2) \cdots p(c_k \mid c_1 \cdots c_{k-1})$$

对于任意切分方案 $`\boldsymbol{w} = (w_1, \dots, w_m)`$，其总概率为：

$$\prod_{i=1}^{m} p(w_i) = \prod_{i=1}^{m} \prod_{j \in w_i} p(c_j \mid c_{\text{同词内前缀}})$$

也就是说，**任意一种切分都对应着 $`l`$ 个字节条件概率的一种组合方式**：
- 若字节 $`c_j`$ 是一个新词的首字节，贡献因子 $`p(c_j)`$；
- 若字节 $`c_j`$ 是当前词的第 $`t`$ 个字节（$`t \ge 2`$），贡献因子 $`p(c_j \mid c_{j-t+1} \cdots c_{j-1})`$。

当词很长时，高阶条件概率难以估计，因此引入 $`n`$ 阶 Markov 近似（默认 $`n = 6`$）：当词内位置 $`t > n`$ 时，统一用 $`n-1`$ 阶上下文近似：

$$p(c_j \mid c_{j-t+1} \cdots c_{j-1}) \approx p(c_j \mid c_{j-n+1} \cdots c_{j-1}), \quad t > n$$

**注意**：$`n=6`$ 仅限制条件概率的视野，并不限制生成的 token 长度——只要路径持续选择“延续当前词”的状态，就能生成任意长度的 token。

### 3.2 Viterbi 状态与转移矩阵

将上述过程建模为 $`n`$ 状态的序列标注问题。在位置 $`i`$（对应字节 $`c_i`$），状态 $`j \in \{0, 1, \dots, n-1\}`$ 表示“$`c_i`$ 是当前 token 的第 $`j+1`$ 个字节（或上下文截断状态 $`n-1`$）”。发射得分（取对数）为：

$$E(i, j) = \begin{cases}
\log p(c_i), & j = 0 \\
\log p(c_i \mid c_{i-j} \cdots c_{i-1}), & 1 \le j \le \min(i-1, n-1) \\
-\infty, & \text{otherwise}
\end{cases}$$

合法的转移只有两类：
1. **结束上一个词，开始新词**：从任意状态 $`j_{\text{prev}}`$ 转移到状态 $`0`$；
2. **延续当前词**：从状态 $`j_{\text{prev}}`$ 转移到 $`\min(j_{\text{prev}} + 1, n - 1)`$。

因此转移得分矩阵 $`T \in \mathbb{R}^{n \times n}`$ 为：

$$T_{u, v} = \begin{cases}
0, & v = 0 \text{ 或 } v = \min(u + 1, n - 1) \\
-\infty, & \text{其他}
\end{cases}$$

递推公式为 $`H(i, v) = E(i, v) + \max_u [H(i-1, u) + T_{u, v}]`$。若开启 `ensure_unicode`，则当 $`128 \le c_i < 192`$ 时强制 $`E(i, 0) = -\infty`$。

### 3.3 N-gram 统计与剪枝

训练的第一遍扫描语料，统计所有 $`1 \sim n`$ 阶字节的频次 $`N(\cdot)`$：
- 总字节数记为 $`N_0`$（缺失的单字节补频次 $`1`$ 并计入 $`N_0`$）。
- 对阶数 $`\ge 2`$ 的 N-gram，剔除频次小于 `min_count` 的项（由于前缀频次不小于扩展频次，保留项的前缀必然存在）。
- 按从 $`n`$ 到 $`1`$ 的降序计算条件对数概率：

$$\log p(c_i \mid c_{i-k+1} \cdots c_{i-1}) = \log N(c_{i-k+1} \cdots c_i) - \log N(c_{i-k+1} \cdots c_{i-1})$$

$$\log p(c_i) = \log N(c_i) - \log N_0$$

**生僻字回退行为（v0.8.1 修正）**：在 v0.8.0 及更早版本中，若某个多字节字符的内部 N-gram 因低于 `min_count` 被剪掉，而 `ensure_unicode=True` 又禁止在其后续字节开新词，会导致该处所有 DP 状态变为 $`-\infty`$，使整行后续文本全部退化为单字节切分。自 **v0.8.1** 起引入有限惩罚值 $`-1000`$（v0.8.1 用于 `ensure_unicode=True`，v0.8.2 起**统一应用于所有查表缺失的 N-gram**；结构性 $`-\infty`$ 如非法状态跳步、句首无上下文保持不变）。由于跨缺失的代价远大于任何单字节开新词的对数概率，DP 总会在缺失处优先切刀；当 `ensure_unicode=True` 时，字符内部因禁止后续字节开新词，路径必定完整走完整个字符，低频字作为完整单字候选词进入下一阶段并被 `min_count` 自然剪除，不再污染后续文本的统计；当 `ensure_unicode=False` 时，单字节重开始终占优，与 $`-\infty`$ 数学等价。

### 3.4 显式边界校准：BOW 与 EOW 概率建模（v0.9.0 起默认开启）

本节推导对应的博客解读见[《从子串到词：无监督分词的边界校准》](https://kexue.fm/archives/12036)（博客中将最小单元统称为“字”，对应本文的 UTF-8 字节）。

#### 动机：经典 BNLM 把“子串概率”当成了“成词概率”

经典 BNLM（3.1～3.2 节）直接将子串条件概率链 $`P(c_1,\dots,c_k) = p(c_1)\prod_{j=2}^k p(c_j \mid c_1\cdots c_{j-1})`$ 作为词 $`w`$ 的概率，并将合法转移恒置为 $`T_{u,v}=0`$。这带来了两处系统性偏差：
1. **子串概率不等于成词概率**：Unigram 的 $`p_w := P(w \mid \text{词})`$ 是 $`w`$ **作为独立词**出现的频率，而 $`P(c_1,\dots,c_k)`$ 是子串出现的频率（不论它是独立词还是其他词的内部片段）。例如“北京”独立成词的频次不包含“北京大学”的出现次数，但子串 $`P(\text{北},\text{京})`$ 会把两者叠加。成词还要求 $`c_1`$ 左侧切开（$`\mathrm{BOW}`$，Begin Of Word，即 $`d_0=1`$）、内部不结束、$`c_k`$ 右侧结束（$`\mathrm{EOW}`$，End Of Word，即 $`d_k=1`$）。缺少这些约束时，由于相邻字节几乎总是正相关（$`p(c_i \mid h) > p(c_i)`$），只要 N-gram 未跌破 `min_count` 触发 $`-1000`$，模型就倾向于一直延续，将跨词搭配粘连成大碎片（Goldwater et al., 2006 指出这正是无上下文 Unigram 模型系统性欠切分的根源）。
2. **词首分布与全局字节分布存在结构性错配**：首字节因子使用的是无条件字节频率 $`p(c_1)`$，而非词首条件分布 $`p_{\text{bow}}(c_1) := P(c_1 \mid \mathrm{BOW})`$。即使只有 256 个字节，两者也相差甚远（96M 混合语料实测 KL 散度约 $`0.67`$ bits）：UTF-8 延续字节（`0x80~0xBF`）占全局字节约 $`20\%`$，却几乎不能作为词首（$`\approx 0.3\%`$），导致汉字首字节与常见标点符号的词首概率在全局分布下被低估 $`2.6\sim3.9`$ 倍；反之英文高频字母 `'e'`、`'t'` 的词首频率仅为全局频率的 $`0.31`$、$`0.40`$ 倍。这种偏差在切刀决策中引入约 $`\pm 1`$ nat 的系统性尺度失真，加剧词边界粘连或词内误切。

#### 空位标注分解与生成式修正

为建模“子串恰好成词”的条件概率，在子串 $`c_1,\dots,c_k`$ 的 $`k+1`$ 个空位（含左右两侧）引入二元标注 $`d_0,d_1,\dots,d_k \in \{0,1\}`$（$`1`$ 表示切开，$`0`$ 表示不切），则独立成词严格等价于标注序列 $`(d_0,d_1,\dots,d_k) = (1, 0,\dots,0, 1)`$。记 $`P(\text{词}) = P(\mathrm{BOW}) = q_0 = N_{\text{tokens}}/N_{\text{bytes}}`$ 为随机字节位置作为词首的先验概率，由贝叶斯公式有严格恒等式：

$$p_w = P(w \mid \text{词}) = \frac{P(c_1,\dots,c_k) \, P(d_0=1, d_1=0,\dots, d_{k-1}=0, d_k=1 \mid c_1,\dots,c_k)}{P(\text{词})}$$

将相邻空位配成 $`k`$ 对标签 $`(d_0,d_1),(d_1,d_2),\dots,(d_{k-1},d_k)`$，即与经典的 **BMES 字标注体系**一一对应：$`B=(1,0)`$、$`M=(0,0)`$、$`E=(0,1)`$、$`S=(1,1)`$，在当前左到右分解下二者数学等价。

对标注序列采用左到右的条件分解 $`P(d_0=1\mid c_1,\dots,c_k)\prod_{j=1}^{k-1}P(d_j=0\mid c_1,\dots,c_j)\cdot P(d_k=1\mid c_1,\dots,c_k)`$，当 $`j > n`$ 时取最近 $`n`$ 字节窗口 $`h_j = c_{\max(1,j-n+1)}\cdots c_j`$ 近似。记 $`q(c_1\cdots c_j) := P(\mathrm{EOW} \mid c_1,\cdots,c_j) \approx P(d_j=1 \mid h_j) \in (0,1)`$ 为显式词结束概率（Goldwater et al., 2006 式 (4) 中常数停止率 $`p_\#`$ 的上下文相关推广），延续概率为 $`1-q`$。对首字节应用贝叶斯公式 $`P(c_1)P(\mathrm{BOW}\mid c_1) = P(\mathrm{BOW})\,p_{\text{bow}}(c_1)`$，其中 $`P(\mathrm{BOW}) = P(\text{词}) = q_0`$ 与上式分母**精确抵消**；再对词内字节采用无条件 N-gram 近似 $`P(c_j \mid \mathrm{BOW}, c_1,\dots,c_{j-1}) \approx p(c_j \mid c_1\cdots c_{j-1})`$（$`j \ge 2`$），即得到校准后的成词概率公式 $`p_w \approx P_{\text{gen}}(w)`$：

$$P_{\text{gen}}(w) = p_{\text{bow}}(c_1) \prod_{j=2}^{k} p(c_j \mid c_1 \cdots c_{j-1}) \times \left[\prod_{j=1}^{k-1} \big(1 - q(c_1 \cdots c_j)\big)\right] \times q(c_1 \cdots c_k)$$

> **为什么采用“1 阶 BOW + 1～6 阶 EOW + 全语料 N-gram 发射”的不对称校准？**
> 全语料 N-gram 是对**真实原始字节流**的最大似然统计，在留出集上具有最强的无偏泛化能力；而初版剪枝词表 $`V_0`$（见下文）是经 Unigram 剪枝与 Viterbi 重构后的“模型词流”，天然带有偏向高频短词、压缩长尾的归纳偏置。因此，我们只从 $`V_0`$ 引入原始字节 N-gram 中**不存在的正交结构信息**——1 阶词首分布 $`p_{\text{bow}}(c_1)`$ 与各阶停止率 $`q(h)`$；至于 2～6 阶的内部字节转移，原始 N-gram 已有更充分的无偏估计，且能保留发现 $`V_0`$ 之外新词的泛化能力。实验表明，若将 2～5 阶发射也改写为 $`V_0`$ 上的词首条件分布 $`P(c_j \mid \mathrm{BOW}, h_{j-1})`$（即使做归一化插值平滑），虽在混合/代码语料上有微弱收益，却会在单域自然语言上因过拟合已知高频词首而单调损失 BPB。

#### 代入 Viterbi 递推

保持 $`n`$ 个状态与递推公式 $`H(i, v) = E(i, v) + \max_u [H(i-1, u) + T_{u, v}]`$ 完全不变，仅修正两处打分：词首发射分改为 $`E(i, 0) = \log p_{\text{bow}}(c_i)`$；转移矩阵改为下式（记 $`h_u = c_{i-u-1}\cdots c_{i-1}`$，$`u = n-1`$ 时为最近 $`n`$ 字节）：

$$T_{u, v} = \begin{cases}
\log q(h_u), & v = 0 \quad (\text{结束上一个词}) \\
\log\big(1 - q(h_u)\big), & v = \min(u+1, n-1) \quad (\text{延续当前词}) \\
-\infty, & \text{其他}
\end{cases}$$

此时“从状态 $`u`$ 切刀”相对“延续”的得分差为 $`\log\frac{p_{\text{bow}}(c_i)}{p(c_i \mid h_u)} + \log\frac{q(h_u)}{1-q(h_u)}`$，切刀与延续在统一的概率天平上竞争。

**为什么不需要扩展为 $`2n`$ 状态？** 引入“是否 $`\mathrm{EOW}`$”看似要把 $`n`$ 个词内位置标签扩充为 $`2n`$ 个组合标签，但若采用从 $`1`$ 开始的状态编号 $`1,2,\dots,n`$（对应本文的 $`0,1,\dots,n-1`$），原 $`n\times n`$ 硬约束转移矩阵（合法处为 $`1`$、非法处为 $`0`$，取对数即 $`0/-\infty`$）恰好只有 $`2n`$ 个合法位置：延续当前词的 $`(1,2),(2,3),\dots,(n-1,n),(n,n)`$ 共 $`n`$ 个，以及结束当前词并开新词的 $`(1,1),(2,1),\dots,(n,1)`$ 共 $`n`$ 个。它们与 $`2n`$ 个“位置 $`\times`$ 是否结束”组合标签**一一对应**——延续边天然携带“不结束”概率 $`1-q`$，切刀边天然携带“结束”概率 $`q`$。因此只需将静态 $`0/1`$ 矩阵替换为上下文相关的动态概率转移矩阵，即可在完全不改动 $`n`$ 状态 Viterbi 框架的前提下完成校准。

> **发射项与转移项的关系**：任何不依赖前驱状态 $`u`$ 的发射分都可等价地并入位置相关的转移得分 $`T'_{u,v}(i) = T_{u,v} + E(i,v)`$，写成纯转移递推 $`H(i,v) = \max_u [H(i-1,u) + T'_{u,v}(i)]`$。这里将 $`\log p_{\text{bow}}(c_i)`$ 保留在 $`E(i,0)`$ 中，只是因为它与 $`u`$ 无关、可从 $`\max_u`$ 中提出以省去重复计算；若进一步将词首分布建模为依赖上一词结尾的 $`P(c_i \mid h_u, \mathrm{EOW})`$，则它无法提出 $`\max_u`$，必须并入 $`T_{u,0}(i)`$。

#### 校准估计与三遍训练流程

无监督训练初期没有任何现成边界标注，而直接用首轮未剪枝的 BNLM 碎片估计 $`q(h)`$ 又会把粘连偏差自我强化（正反馈陷阱）。为此 BytePiece 采用**“先粗后精”的两阶段迭代（跨模型校准）**：
1. **第 1 遍**：统计 $`1\sim n`$ 阶字节 N-gram（同 3.3 节）；
2. **第 2 遍**：运行经典 BNLM（$`T=0`$）预分词，并按 3.5 节剪枝至最大目标尺寸 $`K_0 = \max(\text{max\_vocab\_size})`$，得到去除低价值长短语后的核心 Unigram 词表 $`V_0`$ 及真实使用频次 $`N(w)`$；
3. **边界参数估计**（仅在 $`V_0`$ 上解析统计，无需额外扫描语料）：
   - **BOW**：$`p_{\text{bow}}(b) = \dfrac{N_{\mathrm{pre}}(b) + 256\,p(b)}{\sum_{w \in V_0} N(w) + 256}`$，其中 $`N_{\mathrm{pre}}(b)`$ 为 $`V_0`$ 中首字节为 $`b`$ 的词的频次和（即下文 1 阶窗口 $`(b)`$ 的经过频次），以原始单字节分布 $`p(b)`$ 作 Dirichlet 先验；
   - **EOW（层级后缀回退平滑）**：对 $`V_0`$ 中每个词 $`w = c_1\cdots c_k`$ 的每个字节位置 $`j`$，定义其**状态上下文** $`h_j = c_{\max(1, j-n+1)}\cdots c_j`$（长度 $`\min(j, n)`$，与 DP 状态 $`\min(j-1, n-1)`$ 的上下文键严格同构：$`|h| < n`$ 时为词首前缀，$`|h| = n`$ 时为词内滚动 $`n`$ 字节窗口）。令 $`N_{\mathrm{pre}}(h) = \sum_{w,\, j:\, h_j = h} N(w)`$ 为词内连续经过窗口 $`h`$ 的总频次，$`N_{\mathrm{eow}}(h) = \sum_{w:\, h_k = h} N(w)`$ 为恰好在窗口 $`h`$ 末尾结束成词的频次（恒有 $`0 \le N_{\mathrm{eow}}(h) \le N_{\mathrm{pre}}(h)`$；当 $`|h| < n`$ 时，$`N_{\mathrm{eow}}(h) = 0`$ 仅表示 $`h \notin V_0`$）。按阶数从 $`1`$ 到 $`n`$ 递推：

     $$q(h) = \frac{N_{\mathrm{eow}}(h) + \tilde{q}(h[1:])}{N_{\mathrm{pre}}(h) + 1}, \qquad q_0 = \frac{\sum_{w \in V_0} N(w)}{\sum_{w \in V_0} |w|\,N(w)}$$

     其中 $`q_0`$ 即前述的全局平均词终止率 $`P(\mathrm{BOW})`$。上式可改写为自适应插值 $`q(h) = \frac{N_{\mathrm{pre}}(h)}{N_{\mathrm{pre}}(h)+1}\frac{N_{\mathrm{eow}}(h)}{N_{\mathrm{pre}}(h)} + \frac{1}{N_{\mathrm{pre}}(h)+1}\tilde{q}(h[1:])`$：建表时即完成“观测越多越信自身经验频率、观测越少越信短后缀”的平滑；查询期未命中时则沿**完全相同的后缀回退链** $`h \to h[1:] \to h[2:] \to \dots \to q_0`$ **直接取最长可用后缀的值，不再打额外折扣**（因为 $`q`$ 与 $`1-q`$ 构成二元伯努利分布，天然满足归一化，无需 Katz 式回退权重）。注意当 $`N_{\mathrm{eow}}(h) = 0`$ 时（实际占 60%～87% 的窗口），$`\log q(h) = \log \tilde{q}(h[1:]) - \log(N_{\mathrm{pre}}(h)+1)`$ 给出的是与发射分（平均每字节约 $`-1.94`$ nats）同量级的软惩罚，而非 $`-1000`$ 式的硬禁止——因为第 3 遍预分词是**开放词表生成**，必须保留在 $`V_0`$ 之外切出新词的通路，否则会退化为封闭词表匹配并引发严重粘连；
4. **第 3 遍**：用校准后的 $`E(i,0)`$ 与 $`T_{u,v}`$ 对语料重新执行 BNLM Viterbi，获得高质量候选池，再按 3.5 节导出最终词表。

这里的 BOW/EOW 是**任意 token 的词首/词尾边界**，与推理时可选添加的句子级 `<bos>`/`<eos>` 控制符无关。边界校准仅作用于**训练期候选生成**；最终模型仍是标准 Unigram 词表，**分词推理速度、模型格式与随机采样均不受影响**。设置 `boundary_calibration=False` 可恢复经典两遍流程。

### 3.5 候选词统计与统一二分渐进剪枝

在第二遍（或开启边界校准时的第三遍）扫描中，BNLM Viterbi 将语料预切分为数百万量级的候选碎片。剪枝的目标是从中选出至多 $`K = \max(256, \text{max\_vocab\_size} - 3 - |\text{special}|)`$ 个词片（预留 `<pad>`、`<bos>`、`<eos>` 及训练期特殊符号，并保底 256 个单字节闭合字母表），使全局负对数似然（NLL / BPB）最小。

这里有两个核心困难：其一，首轮预切分常把真实高频词切碎，若一开始就用固定阈值 $`c_{\min}`$ 硬切，这些好词会因单次碎片频次不足而被永久误杀；其二，词片之间存在频次转移与全局重归一化耦合，一次性按静态得分裁到 $`K`$ 容易产生连带误伤与零频空槽。为此，BytePiece（自 v0.9.1 起）将传统的“频次预筛”与“熵损截断”融合为**唯一的一条候选词数逐轮减半的收缩轨迹**，每轮删除后都用当前保留词表对被删词做 Viterbi 重分词，将其频次**回流**给切分出的幸存子词：

1. **起步回流**：补齐全部 256 个单字节兜底，滤除超长词（$`|w| > L_{\max}`$）与仅出现 1 次的碎片，并回流被滤除词的频次。
2. **频次粗筛（$`n > S`$，其中 $`S = \max(256, 4K_{\max})`$，$`K_{\max}`$ 为最大目标词数）**：每轮按当前频次保留前 $`\max(S, \lfloor n/2 \rfloor)`$ 个（单字节恒保留，同分按长词优先、字典序决胜），回流被删词频次。此阶段频次分位阈值随语料规模与词表预算自适应上升，无需写死频次档位；由于冗余项在 Viterbi 中本就吸不到频次，中间轮无需全量去冗。
3. **底线过滤与冗余消除（首次进入 $`n \le S`$）**：应用用户设定的 $`c_{\min}`$（`min_count`）底线过滤并回流，随后执行**冗余词（Wasted Pieces）消除**——用保留词表构建 Unigram 模型 $`s(w) = \ln c_w - \ln \sum_{w'} c_{w'}`$，对每个词片自身做 Viterbi 分词；若 $`w`$ 的最优切分不是它本身（即存在 $`w = u_1 \circ u_2 \circ \cdots`$ 使得 $`\prod_i p(u_i) > p(w)`$），说明它在任何情况下都不会被切出来，将其移除并回流频次，迭代直到词表大小不再变化。
4. **熵损精选（$`n \to K`$）**：对每个目标尺寸 $`K`$（传入多个尺寸时从大到小依次执行，一次训练导出多档词表），当 $`n > K`$ 时，按**删除该词导致的精确全局 NLL 增量 $`\Delta\mathrm{NLL}(w)`$** 降序保留前 $`\max(K, \lfloor n/2 \rfloor)`$ 个，回流被删词频次并执行第 3 步的冗余消除后重算得分，直至 $`n = K`$。

设当前总词次为 $`N = \sum_{w'} c_{w'}`$、$`p_w = c_w / N`$；对每个多字节词 $`w`$，在禁用整词一条边的约束下求其最优替代切分 $`\mathrm{alt}(w) = (u_1, \dots, u_k)`$（同一子词 $`u`$ 出现 $`m_u`$ 次，$`\sum_u m_u = k`$）。删除 $`w`$ 后，这 $`c_w`$ 次出现改由子词拼出，总词次增至 $`N + (k-1)c_w`$，所有幸存 token 概率同步重归一化，精确总 NLL 增量为：

$$\Delta\mathrm{NLL}(w) = c_w \ln p_w + \big[N + (k-1)c_w\big]\ln\Big(1 + (k-1)p_w\Big) - \sum_{u} \Big[(c_u + m_u c_w)\ln(p_u + m_u p_w) - c_u \ln p_u\Big]$$

由于总字节数不变，最小化 $`\Delta\mathrm{NLL}(w)`$ 即直接最小化交叉熵码长 BPB 的上升；其一阶展开恰为 $`c_w(\mathrm{PMI}(w) - 1)`$，其中 $`\mathrm{PMI}(w) = \ln\frac{p_w}{\prod_u p_u^{m_u}}`$（单字节恒取 $`+\infty`$ 优先保留，同分按 `(-count, -len, w)` 决胜）。在 $`n \gg K`$ 的海量候选期，尾部碎片替代切分噪声大，按频次二分回流能以极低代价让好词吸满计数；进入 $`4K_{\max}`$ 以内后，候选频次已充分收敛，切换到 $`\Delta\mathrm{NLL}`$ 逐轮减半精修，兼顾训练效率与 BPB 最优性。开启边界校准时，该统一剪枝同时作用于初版校准词表 $`V_0`$ 与最终候选池。

---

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

这就是**完美采样**：它与枚举全部切分再做 Subword Regularization 完全等价，但保持了与 Viterbi Decoding 相同的 $`\mathcal{O}(l \cdot m)`$ 线性复杂度。其中 $`l`$ 为特殊符号之间的整段纯文本长度，因此在任意常规长度（不超过 1 GB 安全上限）的输入上，采样结果严格等价于对整段文本枚举全部切分再做 Subword Regularization。

---

## 参考文献

1. 苏剑林. [BytePiece：更纯粹、更高压缩率的Tokenizer](https://kexue.fm/archives/9752), 2023.
2. 苏剑林. [随机分词浅探：从Viterbi Decoding到Viterbi Sampling](https://kexue.fm/archives/9768), 2023.
3. 苏剑林. [随机分词再探：从Viterbi Sampling到完美采样算法](https://kexue.fm/archives/9811), 2023.
4. 苏剑林. [【中文分词系列】5. 基于语言模型的无监督分词](https://kexue.fm/archives/3956), 2016.
5. Kudo, T. [Subword Regularization: Improving Neural Network Translation Models with Multiple Subword Candidates](https://arxiv.org/abs/1804.10959), 2018.
6. Goldwater, S., Griffiths, T. L., & Johnson, M. [Contextual Dependencies in Unsupervised Word Segmentation](https://aclanthology.org/P06-1085/), COLING-ACL 2006.
7. 苏剑林. [从子串到词：无监督分词的边界校准](https://kexue.fm/archives/12036), 2026.
