[Home](../README_en.md) · [Guide](guide_en.md) · **Algorithm** · [Code](implementation_en.md) · [Benchmarks](benchmarks_en.md) · [Models](../models/README_en.md) · [Changelog](CHANGELOG_en.md) · [Tests](../tests/README_en.md) &nbsp;|&nbsp; [中文](algorithm.md)

# BytePiece: Algorithm & Mathematical Principles

Which segmentation best explains a text? Which pieces are worth keeping across documents? The first question concerns paths; the second concerns vocabulary learning. For stochastic tokenization, we sample a path instead of maximizing its score.

[Bytes](#1-bytes-and-preprocessing) · [Tokenization](#2-viterbi-tokenization) · [Training](#3-grow-and-prune) · [Sampling](#4-perfect-sampling) · [References](#references)

## 1. Bytes and preprocessing

### 1.1 Why Bytes?

Let the UTF-8 encoding of an input text be a byte sequence $`\boldsymbol{c} = (c_1, c_2, \dots, c_l)`$, where $`c_i \in \{0, 1, \dots, 255\}`$. Operating on bytes offers two key advantages:

1. **Byte coverage.** Trained vocabularies retain all 256 individual bytes. Even an unseen word can be represented byte by byte without replacing it with an unknown token.
2. **Language independence**: No whitespace, punctuation, or language-specific regex rules are needed to define a "word"; segmentation is driven purely by corpus statistics.

### 1.2 Normalization & Chunking Strategy

For `str` inputs, **NFC normalization** precedes UTF-8 encoding. For example, `e` followed by `\u0301` and `é` have the same encoding. Decoding therefore recovers the normalized text. Passing `bytes` preserves the original bytes.

**Newlines (`\n`) carry no special boundary status**: they participate in counting and decoding just like spaces or punctuation, so cross-line structures such as `:\n    ` and `\n    ` can merge into single tokens. Training and inference handle long inputs according to their own optimal properties:

- **Inference.** Dynamic programming spans the text between special tokens. Forward scores need only cover the longest piece. Backpointers use one or four bytes depending on text and piece length. Only segments beyond 1 GB fall back to a sliding window.
- **Training: full-document exact single-pass decoding (16 MiB safety cap)**: No regex or whitespace pre-tokenization is applied beyond document boundaries and `isolate_digits`. Each training Viterbi pass shares the exact same full-segment decoder as inference—decoding all realistic documents ($`\le 16`$ MiB) in one shot with zero window-boundary approximation, and only falling back to a safe prefix commit at least $`L_{\max}`$ bytes before the 16 MiB cap (seamlessly stitching adjacent token pairs across chunk boundaries) on pathological multi-megabyte single strings.

Two optional training constraints are also available:

- **`ensure_unicode` (default `True`)**: Enables **6-state UTF-8 valid-prefix merge gating** during the Grow phase (see Section 3.2), allowing 2–4 byte characters to close sequentially along valid byte prefixes while blocking cross-character partial-byte merges; any rare unclosed transitional prefixes remaining before the Prune phase redistribute their counts conservatively back to single bytes, guaranteeing every multi-byte token decodes as valid standalone Unicode.
- **`isolate_digits` (default `0`)**: Takes a non-negative integer or `'inf'`. `0` imposes no constraint; for `k >= 1`, ASCII digits `'0'`–`'9'` and non-digits are chunked separately and never merge, and each digit token contains at most `k` consecutive digits (`k = 1` treats every digit as its own minimal chunk; `'inf'` is bounded only by `max_piece_length`).

## 2. Viterbi tokenization

### 2.1 Maximum-Likelihood Objective

Given a vocabulary $`V`$ where each token $`w \in V`$ has probability $`p(w)`$ (estimated from normalized counts during training), let $`\Omega(\boldsymbol{c})`$ be the set of all valid segmentations of $`\boldsymbol{c} = c_1 c_2 \cdots c_l`$. Unigram tokenization selects the segmentation $`\boldsymbol{w} = (w_1, w_2, \dots, w_k)`$ with the highest joint probability:

$$
\boldsymbol{w}^{\ast} = \mathop{\arg\max}_{\boldsymbol{w} \in \Omega(\boldsymbol{c})} P(\boldsymbol{w}) = \mathop{\arg\max}_{(w_1,\dots,w_k)} \prod_{i=1}^{k} p(w_i)
$$

From an information-theoretic perspective, $`-\log P(\boldsymbol{w}) = \sum_i [-\log p(w_i)]`$ is the code length (minimum description length) of the sequence under this segmentation. Maximizing joint probability is therefore equivalent to **minimizing cross-entropy code length (BPB)**, aligning naturally with the maximum-likelihood objective of large language models.

**Closed byte alphabet**: Because all 256 single bytes always remain in $`V`$ and share the same normalization ($`\sum_{w \in V} p(w) = 1`$), every byte string is segmentable without `<unk>`. BytePiece thus defines a **strictly normalized, complete probability model** over all byte strings. By contrast, open-character-set Unigram models must approximate unseen characters via $`P(\langle\text{unk}\rangle) \cdot Q(w \mid \langle\text{unk}\rangle)`$; treating the aggregate `<unk>` event probability as the probability of each individual unseen character would leak total probability mass ($`\gt 1`$).

### 2.2 Dynamic Programming

In log space, let $`s(w) = \log p(w)`$ (with $`s(w) = -\infty`$ for $`w \notin V`$). Let $`S^{\ast}(e)`$ denote the optimal segmentation score of the prefix $`c_1 c_2 \cdots c_e`$, with $`S^{\ast}(0) = 0`$. The Bellman recurrence is:

$$
S^{\ast}(e) = \max_{0 \le s \lt e} \Big[ S^{\ast}(s) + s(c_{s+1} \cdots c_e) \Big]
$$

Recording the maximizing start position $`r(e) = \arg\max_s [\cdots]`$ allows backtracking from $`e = l`$ to recover the optimal segmentation. If the longest token in the vocabulary has $`L_{\max}`$ bytes, enumerating all vocabulary prefix matches at each start position via a Trie or Double-Array Trie yields a total time complexity of $`\mathcal{O}(l \cdot L_{\max})`$, which is strictly linear in the text length $`l`$.

**Tie-breaking rule**: When two segmentations have exactly equal scores, the **longer** token ending at $`e`$ (i.e., the smaller start index $`s`$) is preferred, implemented by updating the maximum only on strict inequality (`>`).

## 3. Grow-and-Prune

**Grow** identifies adjacent pieces worth merging. **Prune** asks which merges remain useful in other documents. The first step uses the [minimum-entropy merge criterion](https://kexue.fm/archives/5476); the second uses document-level leave-one-out (LOO) scoring. `order` changes how pruning is scored, not the structure of the resulting tokenizer.

![BytePiece 1.0.0 Unified Any-Order Grow-and-Prune Architecture](assets/architecture_en.svg)

| Symbol | Meaning |
| :--- | :--- |
| $`V`$ | Current vocabulary |
| $`C_w`$ · $`C_{d,w}`$ | Count of a piece in the corpus and in document d, respectively |
| $`T = \sum_{w\in V} C_w`$ | Total number of tokens |
| $`B`$ | Total UTF-8 bytes in the source text |
| $`\phi(x) = x \ln x`$ | Set $`\phi(0) = 0`$ |

### 3.1 Grow Phase Objective: 1st-Order Merge Loss

Under the round-$`r`$ vocabulary $`V_r`$ (starting at $`V_0 = \{0, 1, \dots, 255\}`$), deterministic global Viterbi segmentation gives empirical probabilities $`p(x) = C_x / T`$ and corpus-wide 1st-order negative log-likelihood (NLL, in natural-log nats):

$$
\mathrm{NLL}_1(V_r) = -\sum_{x \in V_r} C_x \ln \frac{C_x}{T} = T \ln T - \sum_{x \in V_r} C_x \ln C_x = \phi(T) - \sum_{x \in V_r} \phi(C_x)
$$

Dividing by the constant $`B \ln 2`$ yields 1st-order bits per byte ($`\text{BPB-1}`$), so minimizing $`\mathrm{NLL}_1`$ is strictly equivalent to minimizing $`\text{BPB-1}`$.

On the current segmented stream, count every adjacent token pair $`(u, v)`$ as $`C_{uv}`$ (for $`u = v`$, count non-overlapping pairs in runs—e.g. `aaa` counts once—so $`2 C_{uu} \le C_u`$). Merging $`(u, v)`$ into a new piece $`w = u \circ v`$ applies effectively $`f = \min(C_{uv}, C_u, C_v)`$ times (or $`f = \min(C_{uu}, \lfloor C_u / 2 \rfloor)`$ if $`u = v`$). After merging:
- Total tokens drop from $`T`$ to $`T - f`$;
- The new piece $`w`$ gets count $`f`$;
- Component counts drop to $`C_u - f`$ and $`C_v - f`$ (or $`C_u - 2f`$ when $`u = v`$).

All other counts stay fixed. Define the **merge gain** as NLL before the merge minus NLL after it. A positive value favors merging. Writing $`A(x, f) = \phi(x) - \phi(x-f)`$, we obtain

$$
\Delta\mathrm{NLL}_{\text{merge}}(u,v) = A(T,f) + \phi(f) - \begin{cases}
A(C_u,f) + A(C_v,f), & u \ne v \\
A(C_u,2f), & u = v
\end{cases}
$$

When $`f \ll C_u, C_v \ll T`$, a first-order Taylor expansion gives $`A(x,f) \approx f(\ln x + 1)`$. Substitution yields:

$$
\begin{aligned}
\Delta\mathrm{NLL}_{\text{merge}}(u,v) &\approx f(\ln T + 1) + f\ln f - f(\ln C_u + 1) - f(\ln C_v + 1) \\
&= f\left(\ln\frac{fT}{C_u C_v} - 1\right) \\
&= f\big(\mathrm{PMI}(u,v) - 1\big)
\end{aligned}
$$

where $`\mathrm{PMI}(u, v) = \ln \frac{p(u, v)}{p(u)\, p(v)} = \ln \frac{f \cdot T}{C_u C_v}`$ is the **Pointwise Mutual Information** of $`(u, v)`$, measuring how much more often $`u`$ and $`v`$ co-occur than expected under independence. This is the core result of [Minimum Entropy Principle (II): Vocabulary Construction](https://kexue.fm/archives/5476): merge loss naturally enforces a dual gate of frequency $`f`$ and cohesion $`\mathrm{PMI} \gt 1`$, scoring cohesive subwords strongly positive while rejecting loose cross-boundary pairs ($`\mathrm{PMI} \lt 1`$) with negative scores—discovering complete words and cross-line indentation without any hand-crafted regex.

### 3.2 Grow Phase Procedure: Geometric Batch Growth & 6-State UTF-8 Valid-Prefix Gating

Let $`K_1, K_2, \dots`$ be the requested piece budgets (after reserving `<pad>`, `<bos>`, `<eos>`, and any training-time special tokens), with per-tier overshoot thresholds $`K_{\text{grow}, i} = \lceil 1.5 K_i \rceil`$ (pure single-byte tiers $`K_i \le 256`$ export directly from Round 0 single-byte counts) and maximum threshold $`K_{\text{grow}} = \max_i K_{\text{grow}, i}`$. Training grows $`V_0`$ along the fixed $`1.5\times`$ geometric trajectory (without clamping step sizes to any intermediate $`K_i`$) until $`|V_r| \ge K_{\text{grow}}`$:

1. **Round 0 (byte pairs)**: Each byte is one piece. A single pass over the corpus populates a dense $`256 \times 256`$ table of adjacent byte counts. Rank eligible pairs with positive $`\Delta\mathrm{NLL}_{\text{merge}}`$ by decreasing gain and add up to 256 of them, for at most 512 pieces.
2. **Round $`r`$ ($`|V_r| \lt K_{\text{grow}}`$, geometric step $`g = 1.5`$):**
   - Runs a **single-pass global Viterbi scan** over the corpus under $`V_r`$, accumulating token counts $`C_x`$ and adjacent pair counts $`C_{uv}`$ simultaneously;
   - Drops multi-byte "ghost" pieces whose Viterbi count hit zero (completely shadowed by better segmentations) to obtain the surviving set $`V_r^{\text{alive}}`$ (recording them as tried so they are never re-added; since zero-count pieces appear in zero pairs, removing them immediately does not affect pair counts);
   - Sorts all candidate pairs with $`\Delta\mathrm{NLL}_{\text{merge}}(u, v) \gt 0`$ and $`|u| + |v| \le L_{\max}`$ deterministically in descending order of merge loss, pair count, and lexicographical byte order, adding up to $`\max(1, \lfloor |V_r^{\text{alive}}| / 2 \rfloor)`$ previously untried pieces (never clamped to $`K_{\text{grow}}`$).
3. **6-state UTF-8 valid-prefix merge gating (`ensure_unicode=True`)**:
   Multi-byte UTF-8 characters (3-byte CJK, 4-byte emoji) must pass through 2- or 3-byte transitional prefixes during pairwise merging (for example, `中` is `E4 B8 AD`, progressing `E4` $`\to`$ `E4 B8` $`\to`$ `E4 B8 AD`). To allow valid characters to close cleanly while blocking all cross-character partial-byte merges (e.g., `continuation + valid char` or `valid char + half char`), each piece is pre-tagged with a 6-state label $`k(w) \in \{0, 1, 2, 3, 4, 5\}`$:
   - $`k = 0`$ (`COMPLETE`): valid standalone UTF-8 (ASCII or complete multi-byte characters/words);
   - $`k = 1`$ (`CONT`): single UTF-8 continuation byte (`0x80`–`0xBF`);
   - $`k = 2, 3, 4`$ (`NEED1 / NEED2 / NEED3`): valid proper prefix of a single multi-byte character needing $`k - 1`$ more continuation bytes;
   - $`k = 5`$ (`INVALID`): invalid byte or overlong/surrogate prefix.

   Merging $`(u, v)`$ is permitted if and only if:

$$
(k(u) = 0 \thinspace \wedge\thinspace k(v) = 0) \quad \vee\quad (2 \le k(u) \le 4 \thinspace \wedge\thinspace k(v) = 1)
$$

4. **In-flight branching & final sync**: Each target $`K_i`$ is exported at the first milestone with $`|V_r| \ge K_{\text{grow}, i}`$, reusing the full-corpus Viterbi counts already computed for that milestone (if the top tier's final batch has not yet been re-segmented, a count-only Viterbi pass refreshes frequencies before exporting). Before exporting, when `ensure_unicode=True`, any remaining unclosed transitional prefixes ($`k(w) \neq 0`$ multi-byte pieces) are removed with their counts redistributed to their constituent single bytes.

### 3.3 Prune Phase (1st-Order): Document-Level LOO & Deletion Loss

Bottom-up pairwise merging inevitably leaves two kinds of undesirable pieces: **transitional fragments** (partial subwords that survive with tiny residual counts after full words emerge) and **single-document overfit pieces** (for example, a log file repeating `exp_id_1024` 50 times looks frequent in aggregate counts yet never generalizes outside that document).

To catch both cleanly, the Prune phase uses **document-level leave-one-out (LOO)**: when evaluating the probability of piece $`w`$ inside document $`d`$, subtract document $`d`$'s own contribution $`C_{d,w}`$ from the global count $`C_w`$, using the leave-one-out count $`C_w - C_{d,w} + \varepsilon`$ (where tiny smoothing $`\varepsilon = 10^{-4}`$ prevents $`\ln 0`$ divergence). Intuitively:
- For common words spread across many documents, $`C_w - C_{d,w} \approx C_w`$ and scores barely change;
- If a string occurs only in this document, $`C_w - C_{d,w} = 0`$. Its probability then comes from smoothing.

At the **first geometric milestone satisfying $`|V_r| \ge K_{\text{grow}, i}`$** (multi-tier training `[200k, 150k, 100k, 50k]` simply forks on the fly at each crossed milestone, guaranteeing 100% bit-exact parity with standalone training at zero extra scan cost), pruning alternates two steps:

1. **Dead-piece elimination (`drop_dead`)**: Build the Unigram model $`s(w) = \ln(C_w / T)`$ over $`V`$ and Viterbi-decode each piece itself; any $`w`$ whose optimal split is not itself (i.e., $`w = u_1 \circ u_2 \circ \cdots`$ with $`\prod_i p(u_i) \gt p(w)`$) can never be emitted in any text, so it is removed with its count redistributed along its optimal split until convergence.
2. **Deletion-loss pruning ($`|V| \to K`$)**: Measure how much global NLL increases when deleting a multi-byte piece $`w`$ (higher loss means a more valuable piece; negative loss means deleting $`w`$ directly lowers LOO cross-entropy).

To derive the exact 1st-order deletion loss of $`w`$, find its optimal alternative split $`\mathrm{alt}(w) = (u_1, \dots, u_k)`$ ($`k \ge 2`$, sub-piece multiplicity $`m_u`$ with $`\sum_u m_u = k`$) forbidding the whole-piece edge. Deleting $`w`$ redirects all $`C_w`$ occurrences to $`\mathrm{alt}(w)`$: total tokens rise from $`T`$ to $`T' = T + (k - 1) C_w`$, and each sub-piece count rises from $`C_u`$ to $`C_u + m_u C_w`$.

Under in-sample MLE, the global NLL increase is:

$$
\begin{aligned}
\Delta\mathrm{NLL}_{\text{MLE}}(w) &= \mathrm{NLL}_1(V \setminus \lbrace w \rbrace) - \mathrm{NLL}_1(V) \\
&= \phi(T') - \phi(T) + \phi(C_w) \\
&\quad - \sum_u \big[\phi(C_u + m_u C_w) - \phi(C_u)\big]
\end{aligned}
$$

Replacing $`w`$'s in-sample self-term $`\phi(C_w) = C_w \ln C_w`$ with its document-level LOO counterpart gives:

$$
\begin{aligned}
\Phi_{\text{LOO}}(w) &= \sum_{d:\thinspace C_{d,w} \gt 0} C_{d,w}\thinspace \ln(C_w - C_{d,w} + \varepsilon) \\
\delta\Phi(w) &= \min\big(0,\thinspace \Phi_{\text{LOO}}(w) - C_w \ln C_w\big)
\end{aligned}
$$

Here $`\delta\Phi(w) \le 0`$ is $`w`$'s document-level LOO correction (computed in one lightweight self-consistent histogram pass and reused across halving steps to avoid corpus rescans; external corpus-free `Tokenizer(..., drop_dead=True)` uses $`\varepsilon = 0,\; \delta\Phi(w) = 0`$, recovering pure MLE). Setting smoothed totals $`\tilde{T} = T + \varepsilon |V|`$ and $`\tilde{C}_u = C_u + \varepsilon`$, and grouping $`C_w \ln \tilde{T}`$ with $`\sum_u m_u C_w \ln \tilde{T} = k C_w \ln \tilde{T}`$ to prevent catastrophic cancellation yields a numerically stable approximation to the 1st-order document-level LOO deletion loss (in nats):

$$
\begin{aligned}
\Delta\mathrm{NLL}_{\text{del}}^{(1)}(w) &= C_w \ln\frac{C_w}{\tilde{T}} + \delta\Phi(w) \\
&\quad + \big[T + (k-1) C_w\big]\ln\left(1 + \frac{(k-1) C_w}{\tilde{T}}\right) \\
&\quad - \sum_u \left[\tilde{C}_u \ln\left(1 + \frac{m_u C_w}{\tilde{C}_u}\right) + m_u C_w \ln\frac{\tilde{C}_u + m_u C_w}{\tilde{T}}\right]
\end{aligned}
$$

With only `min_compression` set, the Grow stopping probe recomputes the full leave-one-out objective on the current segmentation: $`\sum_d T_d\ln(T-T_d+\varepsilon |V|)-\sum_w \Phi_{\text{LOO}}(w)`$, where $`T_d`$ is the token count of document $`d`$. Prune applies the leave-one-out correction to the candidate itself and estimates the subpiece and length changes from pooled counts.

All 256 single bytes receive $`+\infty`$ so fallbacks are always preserved. While $`|V| \gt K`$, pruning halves down to $`\max(K, \lfloor |V| / 2 \rfloor)`$ per step (via the Section 3.5 solver), redistributing counts and removing dead pieces; once $`|V| \le K`$, it runs up to 2 equally split constrained cleanup rounds to clear any remaining overfit pieces with $`\Delta\mathrm{NLL}_{\text{del}}^{(1)}(w) \lt 0`$.

### 3.4 Prune Phase (High-Order): $`\text{BPB-}n`$ & High-Order LOO Perturbation

#### Why Higher-Order $`\text{BPB-}n`$ and $`\text{BPB-}\infty`$ Matter

**Are shorter sequences easier to predict?** B/Tok measures how many bytes a token covers. BPB-1 measures prediction cost without context. To see how context affects prediction, compare the vocabularies using the same family of conditional language models.

Let tokenizer $`\tau`$ deterministically segment each document $`d`$ (of raw UTF-8 byte length $`L_d`$) into tokens $`(x_1, x_2, \dots, x_{T_d})`$. After tokenizing the training corpus with $`\tau`$ and fitting a token-level $`n`$-gram statistical language model $`P^{(n)}`$ via [`any-gram`](https://github.com/bojone/any-gram)'s Shrinkage-MKN model (a statistical language model that smoothly backs off across arbitrary-length low-frequency contexts), $`\text{BPB-}n`$ measures average held-out conditional negative log-likelihood per byte (in bits/byte):

$$
\text{BPB-}n(\tau) = -\frac{1}{\sum_{d} L_d} \sum_{d} \sum_{t=1}^{T_d} \log_2 P^{(n)}\big(x_t \mid x_{\max(1,\thinspace t - n + 1) : t - 1}\big)
$$

Three properties make $`\text{BPB-}n`$ a principled probe:
- **Tokenizer-agnostic comparability**: Because the denominator is raw UTF-8 bytes $`\sum_d L_d`$ rather than token count, scores are directly comparable across vocabulary sizes and algorithms (Unigram, BPE, byte-level); lower is better.
- **Unified spectrum from 1st to infinite order**: $`n = 1`$ recovers context-free $`\text{BPB-1}`$; $`n \ge 2`$ conditions on up to $`n - 1`$ preceding tokens; $`n = \infty`$ ($`\text{BPB-}\infty`$) uses all in-document context as a fast, reproducible proxy for autoregressive LLMs.
- **Exposes the 1st-order vs. high-order trade-off**: A 1st-order model favors gluing phrases into long rare pieces to reduce independent steps; on finite corpora, such overly specific pieces fragment shared subword context and actually worsen held-out conditional $`\text{BPB-}n`$ / $`\text{BPB-}\infty`$.

![BPB-1 and BPB-∞ rankings on 900 MB](assets/bpb_rank_inversion.svg)

#### High-Order Pruning Procedure

When `order=n` (an integer $`n \ge 2`$ or `'inf'`) is specified, BytePiece keeps the **exact same fast 1st-order $`1.5\times`$ Grow phase**, and naturally generalizes the 1st-order document-level LOO deletion loss to first-order perturbation of document-level LOO $`n`$-gram NLL:

1. **Full-corpus encoding & suffix automaton modeling**: The current candidate vocabulary $`V`$ deterministically Viterbi-encodes the full corpus into document-level token sequences, on which `any-gram` builds a lossless suffix automaton (SAM—a linear-time, linear-space data structure supporting exact frequency queries for any context length) and all-order smoothing discounts.
2. **Estimate deletion cost.** Disable piece $`w`$ and find its best Unigram replacement $`(u_1,\dots,u_k)`$. At each occurrence $`t`$, let $`h_t`$ be the prefix and $`y_t`$ the next token. Write $`\ell(x \mid h) = -\log_2 P_{\text{LOO}}^{(n)}(x \mid h)`$. Splitting changes both the cost of the replacement itself ($`L_t`$) and the prediction cost of the following tokens ($`R_t`$). Showing only the first follower gives

$$
\begin{aligned}
L_t &= \sum_{j=1}^k \ell(u_j \mid h_t, u_{\lt j}) - \ell(w \mid h_t) \\
R_t &= \ell(y_t \mid h_t, u_1,\dots,u_k) - \ell(y_t \mid h_t, w) \\
\Delta\mathrm{NLL}^{(n)}_{\text{del}}(w) &\approx \sum_{t:\thinspace x_t = w} (L_t + R_t)
\end{aligned}
$$

Here $`u_{\lt j}`$ denotes the preceding replacement pieces. At the document end, $`R_t = 0`$. The implementation considers up to $`\min(8,n-1)`$ followers. Both segmentations use the same leave-one-out deduction. See [any-gram](https://github.com/bojone/any-gram/blob/main/docs/algorithm_en.md), Section 6.

3. **Prune in two rounds.** A negative $`\Delta\mathrm{NLL}^{(n)}_{\text{del}}(w)`$ suggests that splitting a piece will reduce cross-entropy. Each round selects deletions under the remaining budget, re-tokenizes, and refreshes counts. Finally remove dead pieces iteratively while retaining every single byte. The result is a standard Unigram vocabulary.

### 3.5 Unified Constrained Optimization: Vocabulary Cap & Minimum Compression

Vocabulary size affects embedding parameters; sequence length affects training cost. Let $`K`$ cap the vocabulary and $`C`$ set the training compression floor. The objective is:

$$
\min_V \text{BPB-}n(V)\qquad\text{s.t.}\qquad |V|\leq K,\quad B/\text{tok}(V)\geq C
$$

Let $`T_0`$ be the total corpus token count under candidate vocabulary $`V_0`$, and let $`w_1, \dots, w_M`$ be the multi-byte candidate pieces. Introduce binary variables $`x_i \in \{0, 1\}`$ ($`x_i = 1`$ deletes $`w_i`$), deletion losses $`\Delta_i = \Delta\mathrm{NLL}^{(n)}_{\text{del}}(w_i)`$, and 1st-order token increases $`\delta_i = (k_i - 1) C_{w_i}`$. For any deletion subset $`S \subseteq \{1, \dots, M\}`$, define $`\Delta(S) = \sum_{i \in S} \Delta_i`$ and $`T(S) = \sum_{i \in S} \delta_i`$. The task is to minimize $`\Delta(S)`$ while deleting at least $`D = \max(0,\, |V_0| - K)`$ pieces and keeping token growth within the budget $`B_{\text{tok}} = \max(0,\, B / C - T_0)`$ ($`+\infty`$ when $`C`$ is unset).

1. **Fix the price of one extra token.** Attach a non-negative penalty (Lagrange multiplier) $`\lambda \ge 0`$ to the compression constraint $`T(S) \le B_{\text{tok}}`$, keeping the minimum deletion count as a constraint:

$$
S^\ast(\lambda) = \mathop{\arg\min}_{|S| \ge D}\thinspace \Big[\Delta(S) + \lambda\thinspace T(S)\Big] = \mathop{\arg\min}_{|S| \ge D} \sum_{i \in S} (\Delta_i + \lambda\thinspace \delta_i)
$$

   Its exact solution is immediate: compute the penalized score $`s_i(\lambda) = \Delta_i + \lambda \delta_i`$ for each piece, sort ascending, and **select every piece with $`s_i(\lambda) \lt 0`$, padding to the first $`D`$ pieces if fewer than $`D`$ are negative**.

   Crucially, $`T(S^\ast(\lambda))`$ is guaranteed to be **monotonically non-increasing** in $`\lambda \ge 0`$, with a two-line elementary proof: for any $`0 \le \lambda_1 \lt \lambda_2`$, let $`S_1 = S^\ast(\lambda_1)`$ and $`S_2 = S^\ast(\lambda_2)`$. By optimality of each set:

$$
\begin{aligned}
\Delta(S_1) + \lambda_1 T(S_1) &\le \Delta(S_2) + \lambda_1 T(S_2) \\
\Delta(S_2) + \lambda_2 T(S_2) &\le \Delta(S_1) + \lambda_2 T(S_1)
\end{aligned}
$$

   Adding both inequalities cancels $`\Delta(S_1)`$ and $`\Delta(S_2)`$ immediately, leaving $`(\lambda_2 - \lambda_1)\big(T(S_2) - T(S_1)\big) \le 0`$, so $`T(S_2) \le T(S_1)`$.

This monotonicity allows a one-dimensional binary search. The three budgets differ as follows:

| Budget | When to prune | Deletion rule |
| :--- | :--- | :--- |
| K only | First round at or above the growth threshold. | No token budget; use $`\lambda=0`$. |
| C only | After reaching C, monitor LOO loss. Grow two more rounds after the first increase. | Select beneficial deletions within budget. Compression may remain above C. |
| K and C | Use the growth threshold for K. | Prioritize the vocabulary cap, then the compression floor. |

2. **Check the entire set against the budget.** Removing `abc` alone might yield `ab + c`, adding one token per occurrence. If the same batch removes `ab`, the best remaining split may be `a + b + c`, adding two tokens instead.

   `eval_nested_inc` temporarily masks all members of $`S`$ and runs Viterbi on each deleted piece using the surviving vocabulary $`V \setminus S`$. Let $`k_w(V \setminus S)`$ denote the resulting number of pieces. With original boundaries and counts held fixed, the token increase for the set is:

$$
\widehat{\Delta T}_{\text{nested}}(S) = \sum_{w \in S} \big(k_w(V \setminus S) - 1\big)\thinspace C_w
$$

Higher-order pruning takes two rounds. With $`m=2-r`$ rounds left at the start of round $`r`$, allocate $`(D_r,B_r)=(\lceil D/m\rceil,B_{\text{tok}}/m)`$. The acceptance check is $`\widehat{\Delta T}_{\text{nested}}(S^\ast(\lambda)) \le B_r`$.

> The monotonicity proof applies to the unrounded linear subproblem. The implementation rounds costs to the nearest millionth and checks the budget using the nested-split estimate. Piece boundaries can move during full-document decoding, so the actual token increase is measured by re-tokenizing the corpus.

### 3.6 Fundamental Differences from Classic BPE

Although BytePiece shares BPE's bottom-up pairwise Grow-phase shell from the 256 raw bytes, it differs fundamentally in four structural ways:

1. **Global optimal probabilistic decoding vs. greedy merge replay**: BPE produces an ordered merge table and must replay merges greedily during both training and inference (no global optimum, no exact posterior sampling). BytePiece maintains an unordered probabilistic vocabulary and runs global Viterbi at both training and inference time, preserving fast Double-Array Trie decoding and exact reservoir sampling.
2. **Batched geometric reversible growth vs. strictly sequential irreversible steps**: Standard BPE must merge strictly one pair per step (~50,000 sequential dependent steps for a 50k vocab, underutilizing many-core CPUs) and cannot delete transitional or ghost tokens without breaking downstream rules. Because BytePiece re-segments with global Viterbi, it grows geometrically at $`1.5\times`$ in just **12–15 embarrassingly parallel read-only passes**, drops zero-count ghosts every round, and removes transitional fragments in the Prune phase.
3. **Stateless sequential streaming vs. in-memory doubly linked lists and inverted indices**: Without whitespace pre-tokenization, standard BPE (e.g., `SP-BPE-Raw`) must maintain corpus-wide doubly linked lists and inverted position indices for in-place updates, consuming tens of GB of RAM with cache-hostile random jumps. BytePiece performs purely sequential read-only scans without any inverted index or in-place rewriting, achieving ~10× higher speed at ~1/10th the memory on un-pretokenized byte streams.
4. **Zero hand-crafted regex pre-tokenization**: Because greedy BPE maximizes raw pair counts (`1` per token), removing hand-crafted regexes causes severe cross-boundary gluing and poor cross-entropy. BytePiece's intrinsic $`\Delta\mathrm{NLL}_{\text{merge}} \approx f(\mathrm{PMI} - 1)`$ gate outperforms BPE on both compression and cross-entropy without any regex.

> [!NOTE]
> **Historical note**: Earlier versions (`0.6.3`–`0.9.3`) used a 6-gram Byte-based N-gram Language Model (BNLM) for single-pass candidate pre-segmentation, progressively adding boundary calibration (`0.9.0`), unified halving pruning (`0.9.1`), an adaptive square-root count threshold (`0.9.2`), and bidirectional fusion (`0.9.3`). Starting in `0.9.4`, with a high-throughput single-pass streaming Viterbi engine in place, Grow-and-Prune outperformed the legacy BNLM pipeline simultaneously on speed, memory, compression, and BPB across all scales and became the sole training engine.

## 4. Perfect sampling

![Full-Segment Deterministic Viterbi and Linear-Time Perfect Sampling](assets/viterbi_sampling_en.svg)

Introducing randomized segmentations (Subword Regularization) during LLM training improves robustness. We wish to sample a segmentation $`\boldsymbol{w}`$ from the Boltzmann distribution over all valid segmentations:

$$
P(\boldsymbol{w}) = \frac{\exp(\alpha S(\boldsymbol{w}))}{\sum_{\boldsymbol{w}' \in \Omega(\boldsymbol{c})} \exp(\alpha S(\boldsymbol{w}'))}, \qquad S(\boldsymbol{w}) = \sum_{i} s(w_i)
$$

Here $`\alpha`$ is inverse temperature. Zero gives uniform sampling over valid paths. As it tends to infinity, probability concentrates on the highest-scoring paths. Negative values in the API select deterministic Viterbi instead.

### 4.1 The Flaw of Naive Pairwise Sampling

A tempting shortcut is to accept a new candidate during the Viterbi update with probability $`\sigma(\alpha(s_{\text{new}} - s_{\text{old}}))`$. However, this subjects early candidates to a series of unfair pairwise duels. For example, if three equal-score candidates arrive in sequence, the first two compete with probability $`1/2`$, and the winner competes with the third with probability $`1/2`$. The resulting probabilities are $`1/4, 1/4, 1/2`$—systematically favoring later-arriving (typically shorter) candidates and distorting the distribution.

### 4.2 Exact Recurrence via Reservoir Sampling

Define the partition function over all segmentations of the prefix $`c_1 \cdots c_e`$:

$$
Z(e) = \sum_{\boldsymbol{w} \in \Omega(c_1 \cdots c_e)} \exp(\alpha S(\boldsymbol{w})) = \sum_{0 \le s \lt e} Z(s) \exp\big(\alpha \cdot s(c_{s+1} \cdots c_e)\big)
$$

In log space, replacing $`\max`$ in Viterbi with $`\mathrm{logsumexp}`$ yields the recurrence for $`Z^{\log}(e) = \log Z(e)`$:

$$
Z^{\log}(e) = \mathop{\mathrm{logsumexp}}_{0 \le s \lt e} \Big[ Z^{\log}(s) + \alpha \cdot s(c_{s+1} \cdots c_e) \Big]
$$

Since candidate start positions $`s`$ ending at $`e`$ are processed one by one, we maintain a running log-partition $`Z^{\log}_{\text{acc}}`$. When a new candidate with score $`x = Z^{\log}(s) + \alpha \cdot s(c_{s+1}\cdots c_e)`$ arrives:

1. Update the accumulator: $`Z^{\log}_{\text{new}} = \mathrm{logsumexp}(Z^{\log}_{\text{acc}}, x)`$;
2. Replace $`r(e)`$ with the new candidate with probability $`p = \exp(x-Z^{\log}_{\text{new}})`$.

By mathematical induction (reservoir sampling), once all start positions are processed, $`r(e)`$ selects start $`s`$ with probability exactly proportional to $`\exp(Z^{\log}(s) + \alpha \cdot s(c_{s+1}\cdots c_e))`$. Because the prefix $`c_1 \cdots c_s`$ was itself sampled independently by the same rule, backtracking from $`e = l`$ produces a full segmentation $`\boldsymbol{w}`$ drawn strictly from $`P(\boldsymbol{w}) \propto \exp(\alpha S(\boldsymbol{w}))`$.

This is **perfect sampling**: it is exactly equivalent to enumerating all segmentations for Subword Regularization, while retaining the same $`\mathcal{O}(l \cdot L_{\max})`$ linear complexity as Viterbi decoding. Here $`l`$ is the full plain-text segment length between special tokens, so for any realistic input (up to the 1 GB safety cap), sampling is strictly equivalent to enumerating all segmentations of the entire segment for Subword Regularization.

## References

1. Su, J. [BytePiece: A More Pure and Effective Tokenizer](https://kexue.fm/archives/9752), 2023. (in Chinese)
2. Su, J. [Minimum Entropy Principle (II): Vocabulary Construction](https://kexue.fm/archives/5476), 2018. (in Chinese)
3. Su, J. [Random Segmentation: From Viterbi Decoding to Viterbi Sampling](https://kexue.fm/archives/9768), 2023. (in Chinese)
4. Su, J. [Random Segmentation Revisited: From Viterbi Sampling to Perfect Sampling](https://kexue.fm/archives/9811), 2023. (in Chinese)
5. Kudo, T. [Subword Regularization: Improving Neural Network Translation Models with Multiple Subword Candidates](https://arxiv.org/abs/1804.10959), 2018.
6. Su, J. [From Substrings to Words: Boundary Calibration for Unsupervised Word Segmentation](https://kexue.fm/archives/12036), 2026. (in Chinese; legacy BNLM pipeline in `0.6.3`–`0.9.3`)
7. Su, J. [A Scaling Law for the Count Threshold (`min_count='auto'`)](https://kexue.fm/archives/12042), 2026. (in Chinese; legacy BNLM pipeline in `0.6.3`–`0.9.3`)
