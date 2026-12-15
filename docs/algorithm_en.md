[[中文](algorithm.md)|English]

# BytePiece: Algorithm & Mathematical Principles

BytePiece is a byte-based Unigram tokenizer built around three core ideas: **UTF-8 bytes as the atomic alphabet**, **maximum-probability path decoding (Viterbi)**, and **deterministic bottom-up minimum-entropy merging with Grow-and-Prune**. It also provides a linear-time stochastic tokenization algorithm (perfect sampling) that is mathematically equivalent to Subword Regularization.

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

- **Inference: full-segment exact decoding**: Both deterministic and randomized tokenization run unbounded DP over the entire plain-text segment between special tokens (falling back to 1 GB backtracking windows only for extreme segments over 1 GB, preventing `int32_t` overflow and capping backpointer memory). Because each start only relaxes endpoints within $`M`$ bytes (max token length), forward scores fit in an $`\mathcal{O}(M)`$ ring buffer while backpointers take just 1 byte per byte. Deterministic output is thus strictly equal to global Viterbi and randomized output strictly follows full-length Boltzmann sampling, with no window-boundary approximation.
- **Training: full-document exact single-pass decoding (16 MiB safety cap)**: No regex or whitespace pre-tokenization is applied beyond document boundaries and `isolate_digits`. Each training Viterbi pass shares the exact same full-segment decoder as inference—decoding all realistic documents ($`\le 16`$ MiB) in one shot with zero window-boundary approximation, and only falling back to a safe prefix commit at least $`M`$ bytes before the 16 MiB cap (stitched via `prev_tail`) on pathological multi-megabyte single strings.

Two optional training constraints are also available:

- **`ensure_unicode` (default `True`)**: Enables **6-state UTF-8 valid-prefix merge gating** during bottom-up growth (see Section 3.2), allowing 2–4 byte characters to close sequentially along valid byte prefixes while blocking cross-character partial-byte merges; any rare unclosed transitional prefixes remaining before final pruning redistribute their counts conservatively back to single bytes, guaranteeing every multi-byte token decodes as valid standalone Unicode.
- **`isolate_digits` (default `False`)**: Treats every decimal digit as its own minimal chunk, preventing tokens that mix multiple digits or digits with letters.

---

## 2. Tokenization: Unigram Model & Viterbi Decoding

### 2.1 Maximum-Likelihood Objective

Given a vocabulary $`\mathcal{V}`$ where each token $`w \in \mathcal{V}`$ has probability $`p(w)`$ (estimated from normalized counts during training), let $`\Omega(\boldsymbol{c})`$ be the set of all valid segmentations of $`\boldsymbol{c} = c_1 c_2 \cdots c_l`$. Unigram tokenization selects the segmentation $`\boldsymbol{w} = (w_1, w_2, \dots, w_k)`$ with the highest joint probability:

$$\boldsymbol{w}^{\ast} = \mathop{\arg\max}_{\boldsymbol{w} \in \Omega(\boldsymbol{c})} P(\boldsymbol{w}) = \mathop{\arg\max}_{(w_1,\dots,w_k)} \prod_{i=1}^{k} p(w_i)$$

From an information-theoretic perspective, $`-\log P(\boldsymbol{w}) = \sum_i [-\log p(w_i)]`$ is the code length (minimum description length) of the sequence under this segmentation. Maximizing joint probability is therefore equivalent to **minimizing cross-entropy code length (BPB)**, aligning naturally with the maximum-likelihood objective of large language models.

**Closed byte alphabet**: Because all 256 single bytes always remain in $`\mathcal{V}`$ and share the same normalization ($`\sum_{w \in \mathcal{V}} p(w) = 1`$), every byte string is segmentable without `<unk>`. BytePiece thus defines a **strictly normalized, complete probability model** over all byte strings. By contrast, open-character-set Unigram models must approximate unseen characters via $`P(\text{<unk>}) \cdot Q(w \mid \text{<unk>})`$; treating the aggregate `<unk>` event probability as the probability of each individual unseen character would leak total probability mass ($`>1`$).

### 2.2 Dynamic Programming

In log space, let $`s(w) = \log p(w)`$ (with $`s(w) = -\infty`$ for $`w \notin \mathcal{V}`$). Let $`S^{\ast}(e)`$ denote the optimal segmentation score of the prefix $`c_1 c_2 \cdots c_e`$, with $`S^{\ast}(0) = 0`$. The Bellman recurrence is:

$$S^{\ast}(e) = \max_{0 \le s < e} \Big[ S^{\ast}(s) + s(c_{s+1} \cdots c_e) \Big]$$

Recording the maximizing start position $`r(e) = \arg\max_s [\cdots]`$ allows backtracking from $`e = l`$ to recover the optimal segmentation. If the longest token in the vocabulary has $`L_{\max}`$ bytes, enumerating all vocabulary prefix matches at each start position via a Trie or Double-Array Trie yields a total time complexity of $`\mathcal{O}(l \cdot L_{\max})`$, which is strictly linear in the text length $`l`$.

**Tie-breaking rule**: When two segmentations have exactly equal scores, the **longer** token ending at $`e`$ (i.e., the smaller start index $`s`$) is preferred, implemented by updating the maximum only on strict inequality (`>`).

---

## 3. Training: Deterministic Bottom-Up Minimum-Entropy Merging (since v0.9.4)

Starting in **v0.9.4**, BytePiece retires the legacy BNLM (Byte-based N-gram Language Model) pre-segmentation pipeline and returns to a fully engineered realization of the local minimum-entropy merging criterion from [Minimum Entropy Principle (II): Vocabulary Construction](https://kexue.fm/archives/5476): **starting from the 256 single bytes, it grows along a fixed $`1.5\times`$ geometric schedule via multi-round full-corpus deterministic Viterbi decoding and exact 1-gram merge entropy reduction, and trims back to each target size $`K`$ via exact deletion-NLL pruning (Grow-and-Prune) at the first growth milestone with $`|V| \ge 1.5 K`$**. The entire pipeline is inherently symmetric, free of directional bias, free of pre-tokenization regexes, free of frequency-cutoff hyperparameters, and guarantees bit-exact parity between multi-tier export and standalone single-tier training.

### 3.1 Minimum-Entropy Merge Objective: Exact 1-Gram NLL Reduction

Let $`V_r`$ be the vocabulary at round $`r`$ (starting from $`V_0 = \{0, 1, \dots, 255\}`$). After global deterministic Viterbi segmentation of the corpus under $`V_r`$, let $`T = \sum_{x \in V_r} C_x`$ be the total token count. The corpus empirical negative log-likelihood (NLL, in nats) is:

$$\mathrm{NLL}_1(V_r) = -\sum_{x \in V_r} C_x \ln \frac{C_x}{T} = T \ln T - \sum_{x \in V_r} C_x \ln C_x$$

On the segmented stream, we count all adjacent token pairs $`(u, v)`$ with frequency $`C_{uv}`$ (counting non-overlapping pairs across runs of $`u = v`$ so that $`2 C_{uu} \le C_u`$). Merging $`(u, v)`$ into a new piece $`w = u \circ v`$ yields effective merge count $`f = \min(C_{uv}, C_u, C_v)`$ (or $`f = \min(C_{uu}, \lfloor C_u / 2 \rfloor)`$ when $`u = v`$) and lowers the total token count to $`T - f`$. Writing $`\phi(x) = x \ln x`$ ($`\phi(0) = 0`$), the exact 1-gram NLL reduction (merge gain) is:

$$
\Delta\mathrm{NLL}_{\text{merge}}(u, v) = \phi(T) - \phi(T - f) + \phi(f) - \begin{cases}
\phi(C_u) - \phi(C_u - f) + \phi(C_v) - \phi(C_v - f), & u \neq v \\
\phi(C_u) - \phi(C_u - 2 f), & u = v
\end{cases}
$$

Since total corpus bytes $`N_0`$ are fixed, maximizing $`\Delta\mathrm{NLL}_{\text{merge}}(u, v)`$ directly minimizes bits-per-byte (BPB). Expanding to first order for $`f \ll C_u, C_v \ll T`$ recovers the classic approximation from [Minimum Entropy Principle (II): Vocabulary Construction](https://kexue.fm/archives/5476):

$$\Delta\mathrm{NLL}_{\text{merge}}(u, v) \approx f \left(\ln \frac{f \cdot T}{C_u C_v} - 1\right) = f\big(\mathrm{PMI}(u, v) - 1\big)$$

This provides an intrinsic dual gate of co-occurrence frequency and pointwise mutual information ($`\mathrm{PMI} > 1`$): cohesive intra-word byte/character pairs score highly, while low-PMI cross-word boundaries ($`\mathrm{PMI} < 1`$) score negatively and are rejected—discovering words and cross-line structures cleanly without regex pre-tokenization or BNLM.

### 3.2 Geometric Batch Growth & 6-State UTF-8 Valid-Prefix Gating

Let $`K_1, K_2, \dots`$ be the requested piece budgets (after reserving `<pad>`, `<bos>`, `<eos>`, and any training-time special tokens), with per-tier overshoot thresholds $`K_{\text{grow}, i} = \lceil 1.5 K_i \rceil`$ (pure single-byte tiers $`K_i \le 256`$ export directly from exact Round 0 byte counts) and maximum threshold $`K_{\text{grow}} = \max_i K_{\text{grow}, i}`$. Training grows $`V_0`$ along the fixed $`1.5\times`$ geometric trajectory (without clamping step sizes to any intermediate $`K_i`$) until $`|V_t| \ge K_{\text{grow}}`$:

1. **Round 0 (dense 256-byte pass)**: Skips Viterbi completely; a single pass over raw bytes populates a dense $`256 \times 256`$ pair table, scores exact $`\Delta\mathrm{NLL}_{\text{merge}}`$, and adds the top 256 pairs (reaching 512 pieces).
2. **Round $`r`$ ($`|V_r| < K_{\text{grow}}`$, geometric step $`g = 1.5`$):**
   - Builds the Double-Array Trie for $`V_r`$ and runs a **single-pass global Viterbi scan** over the corpus, accumulating exact token counts $`C_x`$ and adjacent pair counts $`C_{uv}`$ simultaneously;
   - Sorts all candidate pairs with $`\Delta\mathrm{NLL}_{\text{merge}}(u, v) > 0`$ and $`|u| + |v| \le L_{\max}`$ deterministically by $`(-\Delta\mathrm{NLL}_{\text{merge}}, -C_{uv}, u, v)`$, adding up to $`\max(|V_{\text{alive}}| + 1, \lfloor 1.5 |V_{\text{alive}}| \rfloor) - |V_{\text{alive}}|`$ previously untried pieces (capped only by the $`2^{20}`$ packed-ID limit, never clamped to $`K_{\text{grow}}`$);
   - Drops multi-byte ghost pieces whose Viterbi count hit zero (recording them as tried so they are never re-added; since zero-count pieces appear in zero pairs, removing them immediately is mathematically exact).
3. **6-state UTF-8 valid-prefix merge gating (`ensure_unicode=True`)**:
   Multi-byte UTF-8 characters (3-byte CJK, 4-byte emoji) must pass through 2- or 3-byte transitional prefixes during pairwise merging (e.g., `E4` $`\to`$ `E4 B8` $`\to`$ `E4 B8 AD`). To allow valid characters to close cleanly while blocking all cross-character partial-byte merges (e.g., `continuation + valid char` or `valid char + half char`), each piece is pre-tagged with a 1-byte state $`k(w) \in \{0, 1, 2, 3, 4, 5\}`$:
   - $`k = 0`$ (`COMPLETE`): valid standalone UTF-8 (ASCII or complete multi-byte characters/words);
   - $`k = 1`$ (`CONT`): single UTF-8 continuation byte ($`0\text{x}80 \sim 0\text{xBF}`$);
   - $`k = 2, 3, 4`$ (`NEED1 / NEED2 / NEED3`): valid proper prefix of a single multi-byte character needing $`k - 1`$ more continuation bytes;
   - $`k = 5`$ (`INVALID`): invalid byte or overlong/surrogate prefix.

   Merging $`(u, v)`$ is permitted if and only if:

$$(k(u) = 0 \;\wedge\; k(v) = 0) \;\;\vee\;\; (2 \le k(u) \le 4 \;\wedge\; k(v) = 1)$$

4. **In-flight branching & final sync**: Each target $`K_i`$ is exported at the first milestone with $`|V_r| \ge K_{\text{grow}, i}`$, reusing the exact full-corpus Viterbi counts already computed for that milestone (if the top tier's final batch has not yet been re-segmented, a count-only `Final Sync` pass refreshes exact frequencies before exporting). Before exporting, when `ensure_unicode=True`, any remaining unclosed transitional prefixes ($`k(w) \neq 0`$ multi-byte pieces) are removed with their counts redistributed to their constituent single bytes.

### 3.3 Grow-and-Prune (Exact Deletion NLL & Multi-Size Export)

Bottom-up pairwise growth inevitably creates a small number of transitional fragments (such as 2-byte prefixes of rare 3-byte characters or intermediate subwords) that survive with small residual counts even after full words emerge. At the **first geometric milestone satisfying $`|V_t| \ge \lceil 1.5 K_i \rceil`$**, applying **exact deletion-NLL pruning (Grow-and-Prune)** on that round's exact full-corpus Viterbi counts eliminates these transitional pieces and exports target size $`K_i`$ (the same engine's `drop_dead` path also powers `Tokenizer(pieces, drop_dead=True)` for external frequency dicts). Because the main growth trajectory never clamps to intermediate targets, multi-tier training (`[200k, 150k, 100k, 50k]`) simply forks a snapshot of the exact counts already computed by the round that first crosses $`1.5 K_i`$, achieving **100% bit-exact parity with standalone single-tier training at zero extra corpus-scan cost**:

1. **Wasted-piece elimination**: Builds the Unigram model $`s(w) = \ln C_w - \ln \sum_{w'} C_{w'}`$ and Viterbi-decodes each piece itself; any $`w`$ whose optimal split is not itself (i.e., $`w = u_1 \circ u_2 \circ \cdots`$ with $`\prod_i p(u_i) > p(w)`$) can never be emitted and is removed with count redistribution until convergence.
2. **Exact deletion-NLL halving ($`n \to K`$)**: While $`n > K`$, each step retains the top $`\max(K, \lfloor n / 2 \rfloor)`$ pieces ranked by **exact global NLL increase upon deletion $`\Delta\mathrm{NLL}_{\text{del}}(w)`$**, redistributes dropped counts, and repeats wasted-piece elimination until $`n = K`$.

Let $`N = \sum_{w'} C_{w'}`$ and $`p_w = C_w / N`$. For each multi-byte piece $`w`$, find its optimal alternative split $`\mathrm{alt}(w) = (u_1, \dots, u_k)`$ forbidding the whole-piece edge (with sub-piece multiplicity $`m_u`$, $`\sum_u m_u = k`$). Deleting $`w`$ raises total token count to $`N + (k - 1) C_w`$, giving exact global NLL increase:

$$\Delta\mathrm{NLL}_{\text{del}}(w) = C_w \ln p_w + \big[N + (k - 1) C_w\big]\ln\Big(1 + (k - 1) p_w\Big) - \sum_{u} \Big[(C_u + m_u C_w)\ln(p_u + m_u p_w) - C_u \ln p_u\Big]$$

Single bytes receive $`+\infty`$ so all 256 fallbacks are guaranteed; ties break deterministically by `(-count, -len, w)`.

### 3.4 High-Order Language-Model Pruning (`order >= 2` / `'inf'`)

#### What Are $`\text{BPB-}n`$ and $`\text{BPB-}\infty`$?

Conventional tokenizers are evaluated by uniform compression (`B/Tok`) or unigram cross-entropy ($`\text{BPB-1}`$), whereas downstream autoregressive LLMs optimize **conditional next-token prediction given preceding context**. To probe how well a vocabulary aligns with downstream LLM modeling without training full neural networks, we evaluate higher-order conditional cross-entropy $`\text{BPB-}n`$ (Bits Per Byte at order $`n`$):

Let tokenizer $`\tau`$ deterministically segment each document $`d`$ (of raw UTF-8 byte length $`L_d`$) into tokens $`(x_1, x_2, \dots, x_{T_d})`$. After tokenizing the training corpus with $`\tau`$ and fitting a token-level $`n`$-gram statistical language model $`P^{(n)}`$ (using [`any-gram`](https://github.com/bojone/any-gram)'s Shrinkage-MKN model, supporting any finite $`n \ge 1`$ as well as $`n = \infty`$), $`\text{BPB-}n`$ measures the average conditional negative log-likelihood per byte on held-out documents (in bits/byte):

$$\text{BPB-}n(\tau) = -\frac{1}{\sum_{d} L_d} \sum_{d} \sum_{t=1}^{T_d} \log_2 P^{(n)}\!\big(x_t \mid x_{\max(1,\, t - n + 1) : t - 1}\big)$$

Three properties make $`\text{BPB-}n`$ a principled probe:
- **Tokenizer-agnostic comparability**: Because the denominator is raw UTF-8 bytes $`\sum_d L_d`$ rather than token count, scores are directly comparable across different vocabulary sizes and algorithms (Unigram, BPE, byte-level); lower is better.
- **Unified spectrum from unigram to infinite order**: $`n = 1`$ recovers standard context-free unigram $`\text{BPB-1}`$; $`n \ge 2`$ conditions on up to $`n - 1`$ preceding tokens; $`n = \infty`$ ($`\text{BPB-}\infty`$) uses all available in-document context as a fast, reproducible proxy for autoregressive LLMs.
- **Exposes the 1st-order vs. high-order trade-off**: Minimizing $`\text{BPB-1}`$ assumes token independence and favors gluing frequent phrases into long pieces to reduce independent prediction steps; on finite corpora, overly specific long pieces fragment subword context sharing and can actually raise held-out conditional $`\text{BPB-}n`$ / $`\text{BPB-}\infty`$.

#### High-Order Grow-and-Prune Pipeline

When `order=n` (an integer $`n \ge 2`$ or `'inf'`) is specified, BytePiece keeps the **exact same fast 1st-order $`1.5\times`$ minimum-entropy growth phase**, and at each milestone with $`|V_t| \ge \lceil 1.5 K_i \rceil`$ swaps only the pruning criterion from 1st-order deletion loss to **first-order perturbation of document-level leave-one-out (LOO) $`n`$-gram NLL** via [`any-gram`](https://github.com/bojone/any-gram)'s Shrinkage-MKN engine (`anygram_prune`):

1. **Full-corpus exact encoding & any-order modeling**: The current candidate vocabulary $`V`$ deterministically Viterbi-encodes the full corpus into document-level token sequences, on which `any-gram` builds a lossless suffix automaton (SAM) and all-order sMKN discount tables.
2. **Document-level LOO deletion perturbation**: For every observed multi-byte piece $`w \in V`$, find its optimal 1st-order Viterbi alternative split $`\mathrm{alt}(w) = (u_1, \dots, u_k)`$ ($`k \ge 2`$) forbidding the whole-piece edge. Across every occurrence $`(\dots, h_t, w, y_t, \dots)`$ of $`w`$, replacing $`w`$ with $`(u_1, \dots, u_k)`$ yields the first-order perturbation to document-level LOO $`n`$-gram NLL (in bits):

$$\Delta\mathrm{NLL}^{(n)}_{\text{del}}(w) = -\sum_{t:\, x_t = w} \Big(\underbrace{\log_2 P^{(n)}_{\text{LOO}}(w \mid h_t) - \sum_{j=1}^{k} \log_2 P^{(n)}_{\text{LOO}}(u_j \mid h_t, u_{< j})}_{\text{left term: self replacement}} + \underbrace{\log_2 P^{(n)}_{\text{LOO}}(y_t \mid h_t, w) - \log_2 P^{(n)}_{\text{LOO}}(y_t \mid h_t, u_1, \dots, u_k)}_{\text{right term: successor context refresh}}\Big)$$

   where $`y_t`$ is the immediate successor token of $`w`$ (the right term is 0 at document end). The left term measures the direct conditional cost change of splitting $`w`$ into $`k`$ sub-pieces, while the right term measures the generalization effect of refreshing the following context from $`w`$ to $`(u_1, \dots, u_k)`$; both baseline and perturbed queries apply synchronized document-level LOO deductions (`loo=1.0`) to eliminate same-document memorization bias (see Section 6 of `any-gram`'s `docs/algorithm_en.md` for full derivations).
3. **Single-pass selection & `drop_dead` cleanup**: Unlike 1st-order deletion loss, high-order perturbation can be negative ($`\Delta\mathrm{NLL}^{(n)}_{\text{del}}(w) < 0`$), meaning deleting an over-glued piece directly lowers higher-order cross-entropy. The weakest $`|V| - K`$ multi-byte pieces are removed in ascending order of $`\Delta\mathrm{NLL}^{(n)}_{\text{del}}(w)`$ (all 256 single bytes are always preserved; ties break deterministically after $`10^{-6}`$-bit quantization by length and lexicographical order), followed by `drop_dead` iterative self-retokenization to remove dead pieces and refresh counts. The output remains a standard BytePiece Unigram vocabulary with identical inference speed, file format, and perfect sampling.

### 3.5 Fundamental Differences from Classic BPE and Legacy BNLM

Although BytePiece (since `0.9.4`) shares BPE's bottom-up pairwise growth shell from the 256 raw bytes, it differs fundamentally in four structural ways:

1. **Global optimal probabilistic decoding vs. greedy merge replay**: BPE produces an ordered merge table and must replay merges greedily during both training and inference (no global optimum, no exact posterior sampling). BytePiece maintains an unordered probabilistic vocabulary and runs global Viterbi at both training and inference time, preserving fast Double-Array Trie decoding and exact reservoir sampling.
2. **Batched geometric reversible growth vs. strictly sequential irreversible steps**: Standard BPE must merge strictly one pair per step (~50,000 sequential dependent steps for a 50k vocab, underutilizing many-core CPUs) and cannot delete transitional or ghost tokens without breaking downstream rules. Because BytePiece re-segments with global Viterbi, it grows geometrically at $`1.5\times`$ in just **12–15 embarrassingly parallel read-only passes**, drops zero-count ghosts every round, and removes transitional fragments via Grow-and-Prune.
3. **Stateless sequential streaming vs. in-memory doubly linked lists and inverted indices**: Without whitespace pre-tokenization, standard BPE (e.g., `SP-BPE-Raw`) must maintain corpus-wide doubly linked lists and inverted position indices for in-place updates, consuming tens of GB of RAM with cache-hostile random jumps. BytePiece performs purely sequential read-only scans (full-document exact single-pass decoding + 8-byte packed sharded maps + anonymous `pread` spill), achieving ~10× higher speed at ~1/10th the memory on un-pretokenized byte streams.
4. **Zero hand-crafted regex pre-tokenization**: Because greedy BPE maximizes raw pair counts (`1` per token), removing hand-crafted regexes causes severe cross-boundary gluing and poor cross-entropy. BytePiece's intrinsic $`\Delta\mathrm{NLL}_{\text{merge}} \approx f(\mathrm{PMI} - 1)`$ gate outperforms BPE on both compression and cross-entropy without any regex.

> **Historical note (legacy BNLM in `0.6.3`–`0.9.3`)**: Earlier versions used a 6-gram Byte-based N-gram Language Model (BNLM) for single-pass candidate pre-segmentation to avoid slow Python iterative merging, progressively adding BOW/EOW boundary calibration (`0.9.0`), unified halving pruning (`0.9.1`), an adaptive square-root count threshold (`0.9.2`), and bidirectional fusion (`0.9.3`). Once C++17 single-pass streaming Viterbi exceeded 1 GB/s with compact 8-byte sharded pair tables, bottom-up minimum-entropy merging outperformed `0.9.3` simultaneously on speed, peak memory, compression, and BPB across 96 MB–10 GB while removing `order / min_count / direction / boundary_calibration`, replacing BNLM as the sole training engine in `0.9.4`.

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
2. Su, J. [Minimum Entropy Principle (II): Vocabulary Construction](https://kexue.fm/archives/5476), 2018. (in Chinese)
3. Su, J. [Random Segmentation: From Viterbi Decoding to Viterbi Sampling](https://kexue.fm/archives/9768), 2023. (in Chinese)
4. Su, J. [Random Segmentation Revisited: From Viterbi Sampling to Perfect Sampling](https://kexue.fm/archives/9811), 2023. (in Chinese)
5. Kudo, T. [Subword Regularization: Improving Neural Network Translation Models with Multiple Subword Candidates](https://arxiv.org/abs/1804.10959), 2018.
6. Su, J. [From Substrings to Words: Boundary Calibration for Unsupervised Word Segmentation](https://kexue.fm/archives/12036), 2026. (in Chinese; legacy BNLM pipeline in `0.6.3`–`0.9.3`)
7. Su, J. [A Scaling Law for the Count Threshold (`min_count='auto'`)](https://kexue.fm/archives/12042), 2026. (in Chinese; legacy BNLM pipeline in `0.6.3`–`0.9.3`)
