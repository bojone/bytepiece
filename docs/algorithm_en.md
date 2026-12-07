[[中文](algorithm.md)|English]

# BytePiece: Algorithm & Mathematical Principles

BytePiece is a byte-based Unigram tokenizer built around three core ideas: **UTF-8 bytes as the atomic alphabet**, **maximum-probability path decoding (Viterbi)**, and **unsupervised training with a Byte-based N-gram Language Model (BNLM)**. It also provides a linear-time stochastic tokenization algorithm (perfect sampling) that is mathematically equivalent to Subword Regularization.

This document presents the mathematical derivations and properties of these components. For the corresponding source-code walkthrough, see [implementation_en.md](implementation_en.md).

---

## 1. Atomic Alphabet & Preprocessing

### 1.1 Why Bytes?

Let the UTF-8 encoding of an input text be a byte sequence $`\boldsymbol{c} = (c_1, c_2, \dots, c_l)`$, where $`c_i \in \{0, 1, \dots, 255\}`$. Operating on bytes offers two key advantages:

1. **No OOV & lossless reconstruction**: The vocabulary always includes all 256 single-byte tokens, so any input can be segmented and reconstructed byte-for-byte. Information entropy is also distributed much more evenly across bytes, avoiding the character-level bias where one Chinese character and one ASCII letter count as the same unit length despite carrying 2–3× different amounts of information.
2. **Language independence**: No whitespace, punctuation, or language-specific regex rules are needed to define a "word"; segmentation is driven purely by corpus statistics.

### 1.2 Normalization & Chunking Strategy

Before training and tokenization, text is **NFC-normalized** ($`x \mapsto \mathrm{NFC}(x)`$), ensuring canonically equivalent strings (e.g., `e` + `\u0301` vs. `é`) share an identical encoding.

Since **v0.8.2**, **newlines (`\n`) carry no special boundary status**: they participate in counting and decoding just like spaces or punctuation, so cross-line structures such as `:\n    ` and `\n    ` can merge into single tokens (v0.8.1 and earlier forced line-level splits). Training and inference handle long inputs according to their own optimal properties:

- **Inference: full-segment exact decoding**: Both deterministic and randomized tokenization run unbounded DP over the entire plain-text segment between special tokens (falling back to 1 GB backtracking windows only for extreme segments over 1 GB, preventing `int32_t` overflow and capping backpointer memory). Because each start only relaxes endpoints within $`M`$ bytes (max token length), forward scores fit in an $`\mathcal{O}(M)`$ ring buffer while backpointers take just 1 byte per byte. Deterministic output is thus strictly equal to global Viterbi and randomized output strictly follows full-length Boltzmann sampling, with no window-boundary approximation. For legacy vocabularies without cross-line pieces, encodings match `0.6.3` (up to rare 1-ULP floating-point ties between equiprobable segmentations, leaving total probability unchanged).
- **Training: 8 KB survivor-coalescing windows**: N-gram counting and candidate pruning use no windows at all, and no pre-chunking is applied beyond document boundaries and `isolate_digits`; only BNLM pre-tokenization uses internal 8 KB windows to bound backpointer memory. For non-final windows, all $`n`$ states are traced back until they coalesce at a single historical node and reach a token start (state $`0`$); if they do not coalesce (e.g., inside an ultra-long token), the window doubles and recomputes. By Markov memorylessness, identical states at the same position evolve identically into the future, so **prefixes committed after full-state coalescence are mathematically identical to unwindowed BNLM** (up to float-tie rounding, with no finite-horizon approximation).

Three optional training constraints are also available:

- **`ensure_unicode` (default `True`)**: Forbids starting a new token at a UTF-8 continuation byte ($`128 \le c_i < 192`$, binary `10xxxxxx`), guaranteeing that every multi-byte token is a valid standalone Unicode string.
- **`isolate_digits` (default `False`)**: Treats every decimal digit as its own minimal chunk, preventing tokens that mix multiple digits or digits with letters.
- **`boundary_calibration` (default `True` since v0.9.0)**: After the initial BNLM pass and pruning, estimates byte-level **beginning-of-word (BOW)** and **end-of-word (EOW)** probabilities from the intermediate Unigram vocabulary, refines $`E(i,0)`$ and $`T_{u,v}`$, and re-segments the corpus once more (see Section 3.4). Setting it to `False` restores the classic two-pass BNLM.
- **`direction` (since v0.9.3, default `'l2r'`)**: BNLM pre-segmentation and fusion mode—`'l2r'` (L2R, left-to-right), `'r2l'` (R2L, mirrored right-to-left), `'bi-am'` (BI-AM, bidirectional arithmetic fusion), or `'bi-gm'` (BI-GM, bidirectional smoothed-geometric fusion); see Section 3.6.

---

## 2. Tokenization: Unigram Model & Viterbi Decoding

### 2.1 Maximum-Likelihood Objective

Given a vocabulary $`\mathcal{V}`$ where each token $`w \in \mathcal{V}`$ has probability $`p(w)`$ (estimated from normalized counts during training), let $`\Omega(\boldsymbol{c})`$ be the set of all valid segmentations of $`\boldsymbol{c} = c_1 c_2 \cdots c_l`$. Unigram tokenization selects the segmentation $`\boldsymbol{w} = (w_1, w_2, \dots, w_k)`$ with the highest joint probability:

$$\boldsymbol{w}^{\ast} = \mathop{\arg\max}_{\boldsymbol{w} \in \Omega(\boldsymbol{c})} P(\boldsymbol{w}) = \mathop{\arg\max}_{(w_1,\dots,w_k)} \prod_{i=1}^{k} p(w_i)$$

From an information-theoretic perspective, $`-\log P(\boldsymbol{w}) = \sum_i [-\log p(w_i)]`$ is the minimum description length of the sequence under this segmentation. Maximizing probability is therefore equivalent to **maximizing compression**, aligning naturally with the maximum-likelihood objective of large language models.

**Closed byte alphabet**: Because all 256 single bytes always remain in $`\mathcal{V}`$ and share the same normalization ($`\sum_{w \in \mathcal{V}} p(w) = 1`$), every byte string is segmentable without `<unk>`. BytePiece thus defines a **strictly normalized, complete probability model** over all byte strings. By contrast, open-character-set Unigram models must approximate unseen characters via $`P(\text{<unk>}) \cdot Q(w \mid \text{<unk>})`$; treating the aggregate `<unk>` event probability as the probability of each individual unseen character would leak total probability mass ($`>1`$).

### 2.2 Dynamic Programming

In log space, let $`s(w) = \log p(w)`$ (with $`s(w) = -\infty`$ for $`w \notin \mathcal{V}`$). Let $`S^{\ast}(e)`$ denote the optimal segmentation score of the prefix $`c_1 c_2 \cdots c_e`$, with $`S^{\ast}(0) = 0`$. The Bellman recurrence is:

$$S^{\ast}(e) = \max_{0 \le s < e} \Big[ S^{\ast}(s) + s(c_{s+1} \cdots c_e) \Big]$$

Recording the maximizing start position $`r(e) = \arg\max_s [\cdots]`$ allows backtracking from $`e = l`$ to recover the optimal segmentation. If the longest token in the vocabulary has $`L_{\max}`$ bytes, enumerating all vocabulary prefix matches at each start position via a Trie or Double-Array Trie yields a total time complexity of $`\mathcal{O}(l \cdot L_{\max})`$, which is strictly linear in the text length $`l`$.

**Tie-breaking rule**: When two segmentations have exactly equal scores, the **longer** token ending at $`e`$ (i.e., the smaller start index $`s`$) is preferred, implemented by updating the maximum only on strict inequality (`>`).

---

## 3. Training: Byte-based N-gram Language Model (BNLM)

Traditional Unigram trainers (such as SentencePiece) enumerate a large pool of seed substrings and then run multiple rounds of EM iterations and pruning. BytePiece replaces EM with an unsupervised word-discovery algorithm based on an N-gram language model, originally introduced in [*Unsupervised Word Segmentation Based on Language Models*](https://kexue.fm/archives/3956).

### 3.1 From Unigram to N-gram Sequence Labeling

For any token $`w = c_1 c_2 \cdots c_k`$, classic BNLM approximates its word probability by the substring probability via the chain rule (see Section 3.4 for explicit boundary refinement):

$$p(w) \approx P(c_1, \dots, c_k) = p(c_1) \, p(c_2 \mid c_1) \, p(c_3 \mid c_1 c_2) \cdots p(c_k \mid c_1 \cdots c_{k-1})$$

For a full segmentation $`\boldsymbol{w} = (w_1, \dots, w_k)`$, the joint probability factors as:

$$\prod_{i=1}^{k} p(w_i) = \prod_{i=1}^{k} \prod_{j \in w_i} p(c_j \mid c_{\text{intra-token prefix}})$$

In other words, **every possible segmentation corresponds to one way of combining $`l`$ byte-level conditional probabilities**:
- If byte $`c_j`$ starts a new token, it contributes $`p(c_j)`$;
- If byte $`c_j`$ is the $`t`$-th byte ($`t \ge 2`$) of the current token, it contributes $`p(c_j \mid c_{j-t+1} \cdots c_{j-1})`$.

Because high-order conditional probabilities become sparse for long tokens, we apply an $`n`$-th order Markov approximation (default $`n = 6`$): whenever the intra-token position $`t > n`$, the context is truncated to the most recent $`n-1`$ bytes:

$$p(c_j \mid c_{j-t+1} \cdots c_{j-1}) \approx p(c_j \mid c_{j-n+1} \cdots c_{j-1}), \quad t > n$$

**Note**: $`n=6`$ limits only the context window of the conditional probability, **not** the length of generated tokens—as long as the path keeps choosing the "continue current token" state, arbitrarily long tokens can be formed.

### 3.2 Viterbi States & Transition Matrix

We formulate this as an $`n`$-state sequence labeling problem. At position $`i`$ (byte $`c_i`$), state $`j \in \{0, 1, \dots, n-1\}`$ means "$`c_i`$ is the $`(j+1)`$-th byte of the current token (or in the truncated-context state $`n-1`$)". The log-emission scores are:

$$E(i, j) = \begin{cases}
\log p(c_i), & j = 0 \\
\log p(c_i \mid c_{i-j} \cdots c_{i-1}), & 1 \le j \le \min(i-1, n-1) \\
-\infty, & \text{otherwise}
\end{cases}$$

Only two types of transitions are valid:
1. **End the previous token and start a new one**: from any state $`j_{\text{prev}}`$ to state $`0`$;
2. **Continue the current token**: from state $`j_{\text{prev}}`$ to $`\min(j_{\text{prev}} + 1, n - 1)`$.

The transition score matrix $`T \in \mathbb{R}^{n \times n}`$ is therefore:

$$T_{u, v} = \begin{cases}
0, & v = 0 \text{ or } v = \min(u + 1, n - 1) \\
-\infty, & \text{otherwise}
\end{cases}$$

The forward recurrence is $`H(i, v) = E(i, v) + \max_u [H(i-1, u) + T_{u, v}]`$. When `ensure_unicode` is enabled, $`E(i, 0) = -\infty`$ is enforced whenever $`128 \le c_i < 192`$.

### 3.3 N-gram Counting & Pruning

The first pass over the corpus counts all byte N-grams of orders $`1 \sim n`$, denoted $`N(\cdot)`$:
- Let $`N_0`$ be the total byte count (missing single bytes are assigned a count of $`1`$, which is also added to $`N_0`$).
- For orders $`\ge 2`$, entries with count below `min_count` are discarded (since a prefix's count is always at least that of its extensions, all prefixes of retained entries are guaranteed to exist).
- Conditional log-probabilities are computed in descending order from $`n`$ down to $`1`$:

$$\log p(c_i \mid c_{i-k+1} \cdots c_{i-1}) = \log N(c_{i-k+1} \cdots c_i) - \log N(c_{i-k+1} \cdots c_{i-1})$$

$$\log p(c_i) = \log N(c_i) - \log N_0$$

**Rare-character fallback (fixed in v0.8.1)**: In v0.8.0 and earlier, when a multi-byte character's internal N-grams were pruned below `min_count` while `ensure_unicode=True` forbade starting a token at its continuation bytes, all DP states at that position became $`-\infty`$, causing the rest of the line to degrade into single-byte fallback. Starting in **v0.8.1**, missing N-grams receive a finite penalty of $`-1000`$ (applied when `ensure_unicode=True` in v0.8.1, and **unified across all missing N-gram lookups in v0.8.2**; structural $`-\infty`$—illegal state jumps and out-of-context states at chunk starts—remains unchanged). Because crossing a missing N-gram costs far more than any single-byte token start, the DP always prefers cutting at character boundaries; with `ensure_unicode=True`, the continuation-byte ban forces the path to traverse each character intact, so rare characters are emitted as whole-character candidates and eliminated naturally by downstream pruning without corrupting the rest of the line. With `ensure_unicode=False`, starting a single-byte token always dominates crossing a missing N-gram, making the result mathematically equivalent to $`-\infty`$.

#### Adaptive Count Threshold (`min_count='auto'`)

For a blog walkthrough of this derivation, see [*A Scaling Law for the Count Threshold*](https://kexue.fm/archives/12042) (in Chinese; the blog denotes total bytes by $`N`$, written as $`N_0`$ here to avoid clashing with the count notation $`N(\cdot)`$).

`min_count` applies exclusively to the BNLM N-gram statistics in this section (candidate pruning never applies a hard count cutoff). Too high a threshold severs the internal paths of low-frequency candidate words; too low a threshold retains accidental cross-word co-occurrences, gluing fragments into oversized chunks. Let $`N_0`$ be the total corpus bytes and $`K`$ the largest target vocabulary size (minus reserved tokens). We derive the Scaling Law of `min_count` from two power-law assumptions:

**1. Effective corpus: N-gram survival law**

The most direct effect of threshold $`m`$ is reducing the number of surviving N-grams $`D`$; at the same threshold, a larger $`N_0`$ leaves more N-grams. Assume a power law:

$$D \propto N_0^a m^{-b}$$

Here $`b`$ is empirically stable (~`0.94` on 6-gram histograms) and follows from N-grams obeying a Zipf distribution with exponent $`s=1`$, so we set $`b = 1`$. The exponent $`a`$ varies more across $`m, n`$ and is mostly larger than $`1/2`$ (~`0.6–0.8` for orders 2–6 combined over the practical range); however, since our final target is the optimal threshold $`m^\ast`$, whose sweet basin is wide, we take the simple value $`a = 1/2`$. In fact, this equation is only an intermediate step—we may also set aside its literal physical meaning and simply treat $`D`$ as an **effective corpus scale** after truncation.

**2. Effective vocabulary: Heaps-type combinatorial expansion**

Following Heaps' law, assume the effective vocabulary size also obeys a power law $`K \propto D^c \propto N_0^{ac} m^{-bc}`$. Given $`N_0, K`$, inversion yields:

$$K \propto D^c \propto N_0^{ac} m^{-bc} \quad\Longrightarrow\quad m \propto N_0^{a/b}\, K^{-1/bc}$$

Experiments show that $`\sqrt{N_0/K}`$ is a robust empirical threshold (heldout BPB fits place the two exponents around `0.49–0.51` and `0.44–0.65`), which corresponds to setting $`c = 2`$ on top of $`a = 1/2, b = 1`$:

$$K \propto \left(\frac{N_0^{1/2}}{m}\right)^2 = \frac{N_0}{m^2} \quad\Longrightarrow\quad m \propto \sqrt{\frac{N_0}{K}}$$

Why does $`c = 2 > 1`$ not violate Heaps' law? Here $`D`$ counts distinct surviving N-grams, which are further combined into candidate words of lengths $`n+1, n+2, \dots`$ during pre-segmentation; the combinatorial count grows superlinearly, making superlinear growth of $`K`$ in $`D`$ natural. Meanwhile, the combined law $`K \propto N_0 m^{-2}`$ is at most linear in total bytes $`N_0`$, and accounting for the role of $`m`$ makes the overall growth sublinear, consistent with Heaps' law.

Adding a floor of `2` to reject single-occurrence noise plus rounding gives the parameter-free default:

$$m = \mathrm{round}\Big(\max\big(2,\; \sqrt{N_0 / K}\big)\Big)$$

Intuitively, $`N_0/K`$ is the average corpus-byte budget per target word: larger corpora raise the threshold to suppress noise, while larger vocabularies lower it to protect rare candidates. Across 96 MB–10 GB multi-domain corpora, the sweet basin is wide and flat, with mean regret of only ~`0.04%` against per-task grid optima (see [benchmarks_en.md](benchmarks_en.md) Section 3.4). Computed right after Pass 1 with zero extra scans; an explicit positive integer can still be passed to fix the threshold.

### 3.4 Explicit Boundary Calibration: BOW & EOW Modeling (default on since v0.9.0)

For a blog walkthrough of this derivation, see [*From Substrings to Words: Boundary Calibration for Unsupervised Word Segmentation*](https://kexue.fm/archives/12036) (in Chinese; the blog calls the basic units "characters", corresponding to UTF-8 bytes here).

#### Motivation: classic BNLM treats substring probability as word probability

Classic BNLM (Sections 3.1–3.2) directly uses the substring chain-rule product $`P(c_1,\dots,c_k) = p(c_1)\prod_{j=2}^k p(c_j \mid c_1\cdots c_{j-1})`$ as the probability of word $`w`$, fixing all legal transitions at $`T_{u,v}=0`$. This introduces two systematic biases:
1. **Substring probability is not word probability**: Unigram $`p_w := P(w \mid \text{词})`$ measures occurrences of $`w`$ **as a standalone word**, whereas $`P(c_1,\dots,c_k)`$ counts all substring occurrences (including those inside longer words). For example, occurrences of `"北京大学"` ("Peking University") contribute to the substring probability of `"北京"` ("Beijing") but not to its standalone word count. Forming a word also requires a cut before $`c_1`$ (Begin Of Word, $`\mathrm{BOW}`$, i.e., $`d_0=1`$), no internal cuts, and a cut after $`c_k`$ (End Of Word, $`\mathrm{EOW}`$, i.e., $`d_k=1`$). Without these constraints, since adjacent bytes are almost always positively correlated ($`p(c_i \mid h) > p(c_i)`$), the model keeps continuing whenever N-grams clear `min_count` (avoiding the $`-1000`$ penalty), gluing cross-word collocations into oversized fragments—the classic under-segmentation bias of context-free Unigram models analyzed by Goldwater et al. (2006).
2. **Structural mismatch between token-initial and global byte distributions**: The first-byte factor uses the unconditional byte frequency $`p(c_1)`$ instead of $`p_{\text{bow}}(c_1) := P(c_1 \mid \mathrm{BOW})`$. Even with only 256 byte values, the two distributions differ substantially (KL divergence $`\approx 0.67`$ bits on the 96 MB mix): UTF-8 continuation bytes (`0x80~0xBF`) make up $`\approx 20\%`$ of all bytes but $`\approx 0.3\%`$ of word starts, causing CJK leading bytes and common punctuation to be underestimated by $`2.6\text{–}3.9\times`$ in the global distribution; conversely, frequent English letters like `'e'` and `'t'` appear at word starts only $`0.31\times`$ and $`0.40\times`$ as often as globally. This introduces a systematic $`\approx \pm 1`$ nat distortion into cut-vs-continue decisions.

#### Boundary-slot factorization and generative refinement

To model the probability that a substring forms a standalone word, annotate the $`k+1`$ boundary slots around $`c_1,\dots,c_k`$ with binary variables $`d_0,d_1,\dots,d_k \in \{0,1\}`$ ($`1`$ = cut, $`0`$ = no cut). Forming a word corresponds exactly to $`(d_0,d_1,\dots,d_k) = (1, 0,\dots,0, 1)`$. Let $`P(\text{词}) = P(\mathrm{BOW}) = q_0 = N_{\text{tokens}}/N_{\text{bytes}}`$ denote the prior probability that a random byte position starts a word; Bayes' rule then gives the exact identity:

$$p_w = P(w \mid \text{词}) = \frac{P(c_1,\dots,c_k) \, P(d_0=1, d_1=0,\dots, d_{k-1}=0, d_k=1 \mid c_1,\dots,c_k)}{P(\text{词})}$$

Pairing adjacent slots into $`k`$ tag pairs $`(d_0,d_1),(d_1,d_2),\dots,(d_{k-1},d_k)`$ makes this isomorphic to classic **BMES tagging**: $`B=(1,0)`$, $`M=(0,0)`$, $`E=(0,1)`$, and $`S=(1,1)`$; under a left-to-right factorization the two formulations are mathematically equivalent.

We factorize the boundary sequence left-to-right as $`P(d_0=1\mid c_1,\dots,c_k)\prod_{j=1}^{k-1}P(d_j=0\mid c_1,\dots,c_j)\cdot P(d_k=1\mid c_1,\dots,c_k)`$, truncating to the trailing $`n`$-byte window $`h_j = c_{\max(1,j-n+1)}\cdots c_j`$ when $`j > n`$. Let $`q(c_1\cdots c_j) := P(\mathrm{EOW} \mid c_1,\cdots,c_j) \approx P(d_j=1 \mid h_j) \in (0,1)`$ be the explicit end-of-word probability (a context-dependent generalization of the constant boundary rate $`p_\#`$ in Eq. (4) of Goldwater et al., 2006), so continuation has probability $`1 - q`$. For the first byte, Bayes' rule gives $`P(c_1)P(\mathrm{BOW} \mid c_1) = P(\mathrm{BOW})\,p_{\text{bow}}(c_1)`$, where $`P(\mathrm{BOW}) = P(\text{词}) = q_0`$ **cancels exactly** with the denominator above. Approximating interior transitions by unconditional N-grams $`P(c_j \mid \mathrm{BOW}, c_1,\dots,c_{j-1}) \approx p(c_j \mid c_1\cdots c_{j-1})`$ ($`j \ge 2`$) yields the calibrated word probability $`p_w \approx P_{\text{gen}}(w)`$:

$$P_{\text{gen}}(w) = p_{\text{bow}}(c_1) \prod_{j=2}^{k} p(c_j \mid c_1 \cdots c_{j-1}) \times \left[\prod_{j=1}^{k-1} \big(1 - q(c_1 \cdots c_j)\big)\right] \times q(c_1 \cdots c_k)$$

> **Why the asymmetric design (1st-order BOW + 1st–6th-order EOW + corpus-wide N-gram emissions)?**
> Corpus-wide N-grams are maximum-likelihood statistics over the **raw byte stream**, offering the most unbiased generalization on held-out text. In contrast, the intermediate pruned vocabulary $`V_0`$ (defined below) represents a **model-reconstructed token stream** shaped by Unigram pruning and Viterbi retokenization, which inherently favors frequent short words and compresses the tail. We therefore extract from $`V_0`$ only **orthogonal structural signals absent from raw byte N-grams**—the 1st-order token-initial distribution $`p_{\text{bow}}(c_1)`$ and the termination rates $`q(h)`$. For interior byte transitions (orders 2–6), raw N-grams already provide superior unbiased estimates while preserving the ability to discover novel words outside $`V_0`$. Experiments show that rewriting orders 2–5 as $`V_0`$-conditioned distributions $`P(c_j \mid \mathrm{BOW}, h_{j-1})`$ (even with normalized interpolation smoothing) yields marginal gains on mixed/code corpora but monotonically degrades BPB on single-domain natural language by overfitting known frequent word starts.

#### Substituting into the Viterbi recurrence

Keep all $`n`$ states and the recurrence $`H(i, v) = E(i, v) + \max_u [H(i-1, u) + T_{u, v}]`$ unchanged, modifying only the token-start emission to $`E(i, 0) = \log p_{\text{bow}}(c_i)`$ and the transition matrix to the following (with $`h_u = c_{i-u-1}\cdots c_{i-1}`$, the most recent $`n`$ bytes when $`u = n-1`$):

$$T_{u, v} = \begin{cases}
\log q(h_u), & v = 0 \quad (\text{end previous word}) \\
\log\big(1 - q(h_u)\big), & v = \min(u+1, n-1) \quad (\text{continue current word}) \\
-\infty, & \text{otherwise}
\end{cases}$$

The log-score advantage of cutting from state $`u`$ over continuing is $`\log\frac{p_{\text{bow}}(c_i)}{p(c_i \mid h_u)} + \log\frac{q(h_u)}{1-q(h_u)}`$, placing boundary cuts and continuations on the same probabilistic scale.

**Why is no expansion to $`2n`$ states needed?** Adding an "is-$`\mathrm{EOW}`$" flag appears to require $`2n`$ joint tags, but under 1-based state labels $`1,2,\dots,n`$ (equivalent to $`0,1,\dots,n-1`$ here), the original $`n\times n`$ hard-constraint transition matrix ($`1`$ for legal moves, $`0`$ otherwise, i.e., $`0/-\infty`$ in log space) has exactly $`2n`$ legal entries: $`n`$ word-continuing moves $`(1,2),(2,3),\dots,(n-1,n),(n,n)`$ and $`n`$ word-ending/restarting moves $`(1,1),(2,1),\dots,(n,1)`$. These $`2n`$ legal transitions correspond **one-to-one** with the $`2n`$ joint "position $`\times`$ is-end" tags—continuation edges naturally carry $`1-q`$ and cut edges naturally carry $`q`$. Replacing the static $`0/1`$ matrix with context-dependent dynamic transition probabilities therefore incorporates boundary calibration without altering the $`n`$-state Viterbi framework at all.

> **Emissions vs. transitions**: Any emission independent of the predecessor state $`u`$ can equivalently be folded into position-dependent transitions $`T'_{u,v}(i) = T_{u,v} + E(i,v)`$, giving the pure-transition recurrence $`H(i,v) = \max_u [H(i-1,u) + T'_{u,v}(i)]`$. We keep $`\log p_{\text{bow}}(c_i)`$ in $`E(i,0)`$ only because it does not depend on $`u`$ and thus factors out of $`\max_u`$. If the token-initial distribution is instead conditioned on the previous word's ending as $`P(c_i \mid h_u, \mathrm{EOW})`$, it no longer factors out and must reside inside $`T_{u,0}(i)`$.

#### Calibration & three-pass training

Unsupervised training starts with no boundary annotations, yet estimating $`q(h)`$ directly from raw first-pass BNLM fragments creates a positive-feedback loop that reinforces gluing errors. BytePiece therefore adopts a **coarse-to-fine two-stage iteration (cross-model calibration)**:
1. **Pass 1**: Count $`1\sim n`$ byte N-grams (Section 3.3).
2. **Pass 2**: Run classic BNLM ($`T=0`$) pre-segmentation and prune to the largest target piece count $`K_{\max}`$ via Section 3.5, yielding a clean intermediate Unigram vocabulary $`V_0`$ with Viterbi usage counts $`N(w)`$.
3. **Analytic boundary estimation** (computed purely over $`V_0`$, with no extra corpus scan):
   - **BOW**: $`p_{\text{bow}}(b) = \dfrac{N_{\mathrm{pre}}(b) + 256\,p(b)}{\sum_{w \in V_0} N(w) + 256}`$, where $`N_{\mathrm{pre}}(b)`$ sums counts of words in $`V_0`$ starting with byte $`b`$ (the visit count of the 1-byte window $`(b)`$ below), smoothed with a Dirichlet prior proportional to the raw byte distribution $`p(b)`$;
   - **EOW (hierarchical suffix-backoff smoothing)**: for every byte position $`j`$ of each word $`w = c_1\cdots c_k`$ in $`V_0`$, define its **state context** $`h_j = c_{\max(1, j-n+1)}\cdots c_j`$ of length $`\min(j, n)`$ (isomorphic to the context key of DP state $`\min(j-1, n-1)`$: a word-initial prefix when $`|h| < n`$, and a rolling intra-word $`n`$-byte window when $`|h| = n`$). Let $`N_{\mathrm{pre}}(h) = \sum_{w,\, j:\, h_j = h} N(w)`$ be the total count of contiguous intra-word visits to window $`h`$, and $`N_{\mathrm{eow}}(h) = \sum_{w:\, h_k = h} N(w)`$ the count of words terminating at window $`h`$ (always $`0 \le N_{\mathrm{eow}}(h) \le N_{\mathrm{pre}}(h)`$; for $`|h| < n`$, $`N_{\mathrm{eow}}(h) = 0`$ simply means $`h \notin V_0`$). For lengths $`1`$ through $`n`$:

     $$q(h) = \frac{N_{\mathrm{eow}}(h) + \tilde{q}(h[1:])}{N_{\mathrm{pre}}(h) + 1}, \qquad q_0 = \frac{\sum_{w \in V_0} N(w)}{\sum_{w \in V_0} |w|\,N(w)}$$

     Here $`q_0`$ is the global average termination rate $`P(\mathrm{BOW})`$ above. Rewriting the estimator as $`q(h) = \frac{N_{\mathrm{pre}}(h)}{N_{\mathrm{pre}}(h)+1}\frac{N_{\mathrm{eow}}(h)}{N_{\mathrm{pre}}(h)} + \frac{1}{N_{\mathrm{pre}}(h)+1}\tilde{q}(h[1:])`$ shows that **adaptive interpolation happens once at build time** (trusting the empirical rate in proportion to $`N_{\mathrm{pre}}`$ and the suffix prior with weight 1). At query time, misses follow the **exact same suffix-backoff chain** $`h \to h[1:] \to h[2:] \to \dots \to q_0`$ and **use the longest available suffix directly, with no extra discount**—since $`q`$ and $`1-q`$ form a binary Bernoulli distribution, normalization holds automatically without Katz-style backoff weights. When $`N_{\mathrm{eow}}(h) = 0`$ (which covers 60%–87% of windows in practice), $`\log q(h) = \log \tilde{q}(h[1:]) - \log(N_{\mathrm{pre}}(h)+1)`$ yields a soft penalty on the same scale as byte emissions (averaging $`\approx -1.94`$ nats/byte) rather than a $`-1000`$-style ban: Pass 3 is an **open-vocabulary generator** and must retain an escape hatch to segment novel words outside $`V_0`$; banning unseen endings would collapse it into closed-vocabulary matching and cause severe gluing.
4. **Pass 3**: Re-run BNLM Viterbi over the corpus with the calibrated $`E(i,0)`$ and $`T_{u,v}`$ to generate a cleaner candidate pool, then export the final vocabulary via Section 3.5.

Here BOW/EOW denote **token-level word boundaries**, independent of the optional sequence-level `<bos>`/`<eos>` control tokens at inference. Boundary calibration affects only **training-time candidate generation**; the exported model remains a standard Unigram vocabulary, leaving **inference speed, model format, and randomized sampling completely unchanged**. Pass `boundary_calibration=False` to restore the classic two-pass pipeline.

### 3.5 Candidate Counting & Unified Halving Pruning

During the second pass (or the third pass with boundary calibration), the BNLM Viterbi tagger segments the corpus into millions of candidate fragments. Pruning aims to select at most $`K = \max(256, \text{max\_vocab\_size} - 3 - |\text{special}|)`$ pieces (reserving `<pad>`, `<bos>`, `<eos>`, and training-time special tokens, with a floor of the closed 256-byte alphabet) that minimize the global negative log-likelihood (NLL / BPB).

Two challenges arise. First, initial pre-segmentation often splits genuine frequent words; a hard `min_count` cutoff at the outset permanently kills good words whose individual fragment counts have not yet accumulated. Second, pieces are coupled through count transfer and global renormalization, so truncating to $`K`$ in a single static step causes collateral damage and empty zero-count slots. BytePiece (since v0.9.1) therefore unifies count pre-filtering and deletion-NLL truncation into **a single trajectory that halves the candidate count $`n`$ each round**, redistributing every dropped piece's count to its Viterbi sub-pieces under the current retained vocabulary:

1. **Initial redistribution**: Ensure all 256 single bytes are present, filter out over-length pieces ($`|w| > L_{\max}`$) and hapax fragments (count 1), and redistribute the dropped counts.
2. **Coarse count-halving ($`n > S`$, where $`S = \max(256, 4K_{\max})`$ and $`K_{\max}`$ is the largest target size)**: Each round keeps the top $`\max(S, \lfloor n/2 \rfloor)`$ pieces by current count (single bytes always kept; ties break by longer piece, then lexicographical order) and redistributes dropped counts. The effective count quantile adapts automatically to corpus size and budget with no hardcoded rungs; since wasted pieces absorb no Viterbi mass, intermediate rounds skip full deduplication.
3. **Wasted-piece elimination (upon first reaching $`n \le S`$)**: Without any hard count cutoff, directly eliminate **wasted pieces**: build a Unigram model $`s(w) = \ln c_w - \ln \sum_{w'} c_{w'}`$ over the retained vocabulary and Viterbi-decode each piece $`w`$ itself. If the best segmentation of $`w`$ is not $`w`$ (i.e., $`w = u_1 \circ u_2 \circ \cdots`$ with $`\prod_i p(u_i) > p(w)`$), it can never win any segmentation; remove it, redistribute its count, and repeat until convergence.
4. **Deletion-NLL refinement ($`n \to K`$)**: For each target $`K`$ (processed from largest to smallest when exporting multiple sizes in one run), while $`n > K`$, keep the top $`\max(K, \lfloor n/2 \rfloor)`$ pieces by the **exact global NLL increase $`\Delta\mathrm{NLL}(w)`$ caused by deleting them**, redistribute counts, run Stage 3 deduplication, and recompute scores until $`n = K`$.

Let $`N = \sum_{w'} c_{w'}`$ and $`p_w = c_w / N`$. For each multi-byte piece $`w`$, find its best alternative segmentation $`\mathrm{alt}(w) = (u_1, \dots, u_k)`$ with the whole-piece edge forbidden (subword $`u`$ occurs $`m_u`$ times, $`\sum_u m_u = k`$). Deleting $`w`$ re-segments its $`c_w`$ occurrences into subwords, increasing the total token count to $`N + (k-1)c_w`$ and renormalizing all surviving probabilities. The exact total NLL increase is:

$$\Delta\mathrm{NLL}(w) = c_w \ln p_w + \big[N + (k-1)c_w\big]\ln\Big(1 + (k-1)p_w\Big) - \sum_{u} \Big[(c_u + m_u c_w)\ln(p_u + m_u p_w) - c_u \ln p_u\Big]$$

Since the total byte count is fixed, minimizing $`\Delta\mathrm{NLL}(w)`$ directly minimizes the increase in cross-entropy BPB; its first-order expansion is exactly $`c_w(\mathrm{PMI}(w) - 1)`$, where $`\mathrm{PMI}(w) = \ln\frac{p_w}{\prod_u p_u^{m_u}}`$ (single bytes have $`+\infty`$ cost and are always kept; ties break by `(-count, -len, w)`). When $`n \gg K`$, alternative segmentations of tail fragments are noisy, so halving by count accumulates genuine word frequencies at minimal cost; within $`4K_{\max}`$, counts have converged and halving by $`\Delta\mathrm{NLL}`$ directly optimizes BPB. With boundary calibration, this unified pruning applies to both $`V_0`$ and the final pool.

### 3.6 Bidirectional Pre-Segmentation & Fusion (`direction`, new in v0.9.3)

Unidirectional BNLM inherently carries a **directional bias** in its cut decisions. **The primary purpose of bidirectional pre-segmentation is to eliminate this directional bias as much as possible**: through strictly mirrored L2R/R2L scans and symmetric fusion, left and right boundaries are judged on complementary evidence, preventing the candidate vocabulary from systematically favoring one scan direction's segmentation habits rather than merely chasing a single metric.

#### Directional blind spots of unidirectional scanning (L2R & R2L)

Classic BNLM and the boundary calibration of Section 3.4 both factorize **left-to-right (L2R, `direction='l2r'`)**: when deciding whether to end the current word at position $`j`$, the model only sees the left-anchored prefix $`c_1\cdots c_j`$ read so far. This creates a natural blind spot for suffix-sensitive structures—English derivational suffixes (`-ization`, `-ing`), closing brackets and indentation blocks in code, or Chinese suffixes (`……大学`, `……主义`)—whose right boundary has not yet entered the window mid-word, allowing high-co-occurrence trailing bytes to glue onto the fragment. Conversely, the mirrored **right-to-left (R2L, `direction='r2l'`)** model anchors at the right edge of the word and locks in right boundaries early, at the cost of left-prefix context.

#### Strictly mirrored backward BNLM & a shared substring table

For a word $`w = c_1 c_2 \cdots c_k`$, the backward model factorizes right-to-left and swaps the boundary roles of Section 3.4: the initial factor becomes the last-byte distribution $`p_{\text{eow}}(c_k) := P(c_k \mid \mathrm{EOW})`$, and the explicit boundary becomes the suffix-conditioned word-start probability $`q_R(c_j \cdots c_k) := P(\mathrm{BOW} \mid c_j \cdots c_k)`$:

$$P_{\text{gen}}^{R}(w) = p_{\text{eow}}(c_k) \prod_{j=1}^{k-1} p(c_j \mid c_{j+1} \cdots c_k) \times \left[\prod_{j=2}^{k} \big(1 - q_R(c_j \cdots c_k)\big)\right] \times q_R(c_1 \cdots c_k)$$

Estimating $`q_R`$ simply reads each word of the shared vocabulary $`V_0`$ **from right to left**, reusing the exact hierarchical backoff smoothing of Section 3.4 (with the backoff chain now stepping from longer to shorter suffixes).

**A single shared substring count table**: Reversing the corpus bytes bijects every occurrence of a reversed substring $`s^R`$ to an occurrence of $`s`$ in the original corpus. Pass 1 therefore counts forward N-grams $`N(\cdot)`$ just once and derives emission log-probabilities for both directions ($`|s| \ge 2`$):

$$\log p_L(s) = \log N(s) - \log N(s_{\text{prefix}}), \qquad \log p_R(s) = \log N(s) - \log N(s_{\text{suffix}})$$

Unigram byte probabilities are identical in both directions ($`\log N(c) - \log N_0`$). The adaptive threshold $`m = \mathrm{round}(\max(2, \sqrt{N_0/K}))`$ applies directly to this shared table, introducing no extra hyperparameters.

#### Independent coarse pruning before symmetric fusion (BI-AM & BI-GM)

A self-consistent generative model requires the language model and boundary calibration to share the same scan direction (injecting opposite-direction transition scores into a single Viterbi pass double-counts future bytes). Bidirectional modes therefore adopt **"self-consistent per-direction segmentation, independent coarse deduplication, and converged-count fusion"**:

1. **Pass 1**: Count the shared $`1 \sim n`$ substring table and prune at `min_count`.
2. **Passes 2 & 3 (initial pre-segmentation)**: Run L2R and R2L classic BNLM sequentially; **each direction** independently completes Section 3.5's initial redistribution, coarse count-halving to $`4K_{\max}`$, and `compact` deduplication (releasing its raw candidate pool before the next direction starts) to obtain converged counts $`\tilde{C}_L(w)`$ and $`\tilde{C}_R(w)`$. Fuse them with one of the rules below and run $`\Delta\mathrm{NLL}`$ refinement into a **shared intermediate vocabulary $`V_0`$**.
3. **Bidirectional boundary calibration**: Estimate forward parameters $`(p_{\text{bow}}, q_L)`$ and backward parameters $`(p_{\text{eow}}, q_R)`$ analytically on the same $`V_0`$ (no corpus scan).
4. **Passes 4 & 5 (calibrated pre-segmentation)**: Run L2R and R2L calibrated BNLM sequentially, again independently coarse-pruning each direction to $`4K_{\max}`$, fusing, and refining into the final vocabulary.

With `boundary_calibration=False`, Step 3 is skipped and the whole pipeline takes just **3 passes**.

**Why defer fusion until after independent coarse pruning?** Merging raw noisy pools double-counts short subwords traversed by both directions (crowding out whole words found by only one direction) and keeps the multi-million union pool resident in memory. Letting each direction first complete Viterbi count redistribution and wasted-piece elimination removes inflated counts and over-long glued templates, while pulling bidirectional peak RSS back near unidirectional levels. (Notably, uncalibrated Pass 2 pools overlap by 99.9% between directions; directional divergence emerges mainly in calibrated Pass 3.)

Treating a missing direction's count as $`0`$, BytePiece offers two parameter-free symmetric fusion rules:
- **BI-AM (arithmetic fusion, `direction='bi-am'`)**:

  $$C(w) = \tilde{C}_L(w) + \tilde{C}_R(w)$$

  Pruning ranks are invariant to positive global scaling, so summing is equivalent to the mean $`\frac{\tilde{C}_L+\tilde{C}_R}{2}`$ without integer-division rounding. It preserves full recall of direction-specific long words and achieves the **lowest mixed-corpus BPB**.
- **BI-GM (Laplace-smoothed geometric fusion, `direction='bi-gm'`)**:

  $$C(w) = \left\lfloor \sqrt{\big(\tilde{C}_L(w) + 1\big)\big(\tilde{C}_R(w) + 1\big)} - 1 \right\rfloor$$

  It satisfies **diagonal identity** $`f(C, C) = C`$ (no bonus or penalty under agreement) and **zero origin** $`f(0, 0) = 0`$ (a single-sided count of 1 maps to $`\lfloor\sqrt{2}-1\rfloor = 0`$ and is filtered by the $`\ge 2`$ floor). When only one direction finds a word (e.g., $`\tilde{C}_R = 0`$), its score is compressed to $`\lfloor\sqrt{\tilde{C}_L+1}-1\rfloor \approx \sqrt{\tilde{C}_L}`$—a sublinear discount on single-sided evidence that rewards mutual confirmation. It yields the **best compression and lowest BPB on unspaced Chinese**, and the highest overall `B/Tok` among bidirectional modes.

More generally, $`f_\alpha = \sqrt{(\tilde{C}_L+\alpha)(\tilde{C}_R+\alpha)}-\alpha`$ reduces to the hard intersection $`\sqrt{\tilde{C}_L\tilde{C}_R}`$ as $`\alpha \to 0`$ and Taylor-expands to the arithmetic mean $`\frac{\tilde{C}_L+\tilde{C}_R}{2}`$ as $`\alpha \to \infty`$. Hard intersection (pure geometric mean), whether early or late, vetoes complementary long words and severely degrades EN/Code BPB; $`\alpha = 1`$ (BI-GM) and $`\alpha \to \infty`$ (BI-AM) mark the sweet spots for "strong mutual denoising" and "high complementary recall", respectively. Regardless of mode, the exported model is a standard Unigram tokenizer—**inference speed and model format are completely unchanged**.

---

## 4. Stochastic Tokenization: From Viterbi Sampling to Perfect Sampling

Introducing randomized segmentations (Subword Regularization) during LLM training improves robustness. We wish to sample a segmentation $`\boldsymbol{w}`$ from the Boltzmann distribution over all valid segmentations:

$$P(\boldsymbol{w}) = \frac{\exp(\alpha S(\boldsymbol{w}))}{\sum_{\boldsymbol{w}' \in \Omega(\boldsymbol{c})} \exp(\alpha S(\boldsymbol{w}'))}, \qquad S(\boldsymbol{w}) = \sum_{i} s(w_i)$$

where $`\alpha \ge 0`$ is an inverse-temperature parameter ($`\alpha = 0`$ samples uniformly over segmentations; $`\alpha \to \infty`$ recovers deterministic Viterbi decoding).

### 4.1 The Flaw of Naive Pairwise Sampling

A tempting shortcut is to accept a new candidate during the Viterbi update with probability $`\sigma(\alpha(s_{\text{new}} - s_{\text{old}}))`$. However, this subjects early candidates to a series of unfair pairwise duels. For example, if three equal-score candidates arrive in sequence, the first two compete with probability $`1/2`$, and the winner competes with the third with probability $`1/2`$. The resulting probabilities are $`1/4, 1/4, 1/2`$—systematically favoring later-arriving (typically shorter) candidates and distorting the distribution.

### 4.2 Exact Recurrence via Reservoir Sampling

Define the partition function over all segmentations of the prefix $`c_1 \cdots c_e`$:

$$Z(e) = \sum_{\boldsymbol{w} \in \Omega(c_1 \cdots c_e)} \exp(\alpha S(\boldsymbol{w})) = \sum_{0 \le s < e} Z(s) \exp\big(\alpha \cdot s(c_{s+1} \cdots c_e)\big)$$

In log space, replacing $`\max`$ in Viterbi with $`\mathrm{logsumexp}`$ yields the recurrence for $`Z^{\log}(e) = \log Z(e)`$:

$$Z^{\log}(e) = \mathop{\mathrm{logsumexp}}_{0 \le s < e} \Big[ Z^{\log}(s) + \alpha \cdot s(c_{s+1} \cdots c_e) \Big]$$

Since candidate start positions $`s`$ ending at $`e`$ are processed one by one, we maintain a running log-partition $`Z^{\log}_{\text{acc}}`$. When a new candidate with score $`x = Z^{\log}(s) + \alpha s(c_{s+1}\cdots c_e)`$ arrives:

1. Update the accumulator: $`Z^{\log}_{\text{new}} = \mathrm{logsumexp}(Z^{\log}_{\text{acc}}, x)`$;
2. Replace $`r(e)`$ with the new candidate with probability $`p = \exp(x - Z^{\log}_{\text{new}}) = \dfrac{\exp(x)}{\exp(Z^{\log}_{\text{acc}}) + \exp(x)}`$.

By mathematical induction (reservoir sampling), once all start positions are processed, $`r(e)`$ selects start $`s`$ with probability exactly proportional to $`\exp(Z^{\log}(s) + \alpha s(c_{s+1}\cdots c_e))`$. Because the prefix $`c_1 \cdots c_s`$ was itself sampled independently by the same rule, backtracking from $`e = l`$ produces a full segmentation $`\boldsymbol{w}`$ drawn strictly from $`P(\boldsymbol{w}) \propto \exp(\alpha S(\boldsymbol{w}))`$.

This is **perfect sampling**: it is exactly equivalent to enumerating all segmentations for Subword Regularization, while retaining the same $`\mathcal{O}(l \cdot L_{\max})`$ linear complexity as Viterbi decoding. Here $`l`$ is the full plain-text segment length between special tokens, so for any realistic input (up to the 1 GB safety cap), sampling is strictly equivalent to enumerating all segmentations of the entire segment for Subword Regularization.

---

## References

1. Su, J. [BytePiece: A More Pure and Effective Tokenizer](https://kexue.fm/archives/9752), 2023. (in Chinese)
2. Su, J. [Random Segmentation: From Viterbi Decoding to Viterbi Sampling](https://kexue.fm/archives/9768), 2023. (in Chinese)
3. Su, J. [Random Segmentation Revisited: From Viterbi Sampling to Perfect Sampling](https://kexue.fm/archives/9811), 2023. (in Chinese)
4. Su, J. [Unsupervised Word Segmentation Based on Language Models](https://kexue.fm/archives/3956), 2016. (in Chinese)
5. Kudo, T. [Subword Regularization: Improving Neural Network Translation Models with Multiple Subword Candidates](https://arxiv.org/abs/1804.10959), 2018.
6. Goldwater, S., Griffiths, T. L., & Johnson, M. [Contextual Dependencies in Unsupervised Word Segmentation](https://aclanthology.org/P06-1085/), COLING-ACL 2006.
7. Su, J. [From Substrings to Words: Boundary Calibration for Unsupervised Word Segmentation](https://kexue.fm/archives/12036), 2026. (in Chinese)
8. Su, J. [A Scaling Law for the Count Threshold (`min_count='auto'`)](https://kexue.fm/archives/12042), 2026. (in Chinese)
