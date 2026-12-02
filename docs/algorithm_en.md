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

Recording the maximizing start position $`r(e) = \arg\max_s [\cdots]`$ allows backtracking from $`e = l`$ to recover the optimal segmentation. If the longest token in the vocabulary has $`m`$ bytes, enumerating all vocabulary prefix matches at each start position via a Trie or Double-Array Trie yields a total time complexity of $`\mathcal{O}(l \cdot m)`$, which is strictly linear in the text length $`l`$.

**Tie-breaking rule**: When two segmentations have exactly equal scores, the **longer** token ending at $`e`$ (i.e., the smaller start index $`s`$) is preferred, implemented by updating the maximum only on strict inequality (`>`).

---

## 3. Training: Byte-based N-gram Language Model (BNLM)

Traditional Unigram trainers (such as SentencePiece) enumerate a large pool of seed substrings and then run multiple rounds of EM iterations and pruning. BytePiece replaces EM with an unsupervised word-discovery algorithm based on an N-gram language model, originally introduced in [*Unsupervised Word Segmentation Based on Language Models*](https://kexue.fm/archives/3956).

### 3.1 From Unigram to N-gram Sequence Labeling

For any token $`w = c_1 c_2 \cdots c_k`$, classic BNLM approximates its word probability by the substring probability via the chain rule (see Section 3.4 for explicit boundary refinement):

$$p(w) \approx P(c_1, \dots, c_k) = p(c_1) \, p(c_2 \mid c_1) \, p(c_3 \mid c_1 c_2) \cdots p(c_k \mid c_1 \cdots c_{k-1})$$

For a full segmentation $`\boldsymbol{w} = (w_1, \dots, w_m)`$, the joint probability factors as:

$$\prod_{i=1}^{m} p(w_i) = \prod_{i=1}^{m} \prod_{j \in w_i} p(c_j \mid c_{\text{intra-token prefix}})$$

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

**Rare-character fallback (fixed in v0.8.1)**: In v0.8.0 and earlier, when a multi-byte character's internal N-grams were pruned below `min_count` while `ensure_unicode=True` forbade starting a token at its continuation bytes, all DP states at that position became $`-\infty`$, causing the rest of the line to degrade into single-byte fallback. Starting in **v0.8.1**, missing N-grams receive a finite penalty of $`-1000`$ (applied when `ensure_unicode=True` in v0.8.1, and **unified across all missing N-gram lookups in v0.8.2**; structural $`-\infty`$—illegal state jumps and out-of-context states at chunk starts—remains unchanged). Because crossing a missing N-gram costs far more than any single-byte token start, the DP always prefers cutting at character boundaries; with `ensure_unicode=True`, the continuation-byte ban forces the path to traverse each character intact, so rare characters are emitted as whole-character candidates and pruned naturally by `min_count` in the next stage without corrupting the rest of the line. With `ensure_unicode=False`, starting a single-byte token always dominates crossing a missing N-gram, making the result mathematically equivalent to $`-\infty`$.

### 3.4 Explicit Boundary Calibration: BOW & EOW Modeling (default on since v0.9.0)

#### Motivation: classic BNLM treats substring probability as word probability

Classic BNLM (Sections 3.1–3.2) directly uses the substring chain-rule product $`P(c_1,\dots,c_k) = p(c_1)\prod_{j=2}^k p(c_j \mid c_1\cdots c_{j-1})`$ as the probability of word $`w`$, fixing all legal transitions at $`T_{u,v}=0`$. This introduces two systematic biases:
1. **Missing boundary-event constraints**: A substring occurring is not the same event as occurring **as a complete word**—the latter also requires a beginning-of-word ($\mathrm{BOW}$) at $`c_1`$, no end-of-word ($\mathrm{EOW}$) at $`c_1,\dots,c_{k-1}`$, and an $\mathrm{EOW}$ at $`c_k`$. Without these constraints, because adjacent bytes are almost always positively correlated ($`p(c_i \mid h) > p(c_i)`$), the model prefers to keep continuing whenever N-grams clear `min_count` (avoiding the $`-1000`$ penalty), gluing cross-word phrases into oversized fragments—the classic under-segmentation bias analyzed by Goldwater et al. (2006).
2. **Conflating token-initial and global byte distributions**: The first-byte factor uses the unconditional corpus byte frequency $`p(c_1)`$ rather than the conditional distribution $`P(c_1 \mid \mathrm{BOW})`$ given a word start. In English, for instance, space `' '` accounts for only ~17% of all bytes but starts over half of all tokens. Using unconditional $`\log p(\text{' '})`$ systematically over-penalizes cutting at true word boundaries while under-penalizing cuts inside common letter pairs.

#### From "substring probability × boundary events" to the generative refinement

Introduce an explicit end-of-word probability $`q(h) = P(\mathrm{EOW} \mid h) \in (0,1)`$ (a context-dependent generalization of Eq. (4) in Goldwater et al., 2006), so continuation has probability $`1 - q(h)`$. By the chain rule, the joint probability of observing substring $`w = c_1\cdots c_k`$ as a complete word starting at a random byte position factorizes as:

$$P(c_1,\dots,c_k) \times \underbrace{P(\mathrm{BOW} \mid c_1)}_{\text{word-start event}} \times \underbrace{\prod_{j=1}^{k-1}\big(1 - q(h_j)\big) \cdot q(h_k)}_{\text{continuation and termination events}}$$

where $`h_j = c_1\cdots c_j`$ (truncated to the most recent $`n`$ bytes for $`j \ge n`$). By Bayes' rule, the first two factors combine into $`P(c_1)P(\mathrm{BOW} \mid c_1) = P(c_1, \mathrm{BOW}) = P(\mathrm{BOW})\,P(c_1 \mid \mathrm{BOW})`$. Dividing by the global word-start density constant $`q_0 := P(\mathrm{BOW}) = N_{\text{tokens}}/N_{\text{bytes}}`$ yields the **conditional probability of generating word $`w`$ given a word start**. Writing $`p_{\text{bow}}(c) := P(c \mid \mathrm{BOW})`$:

$$P_{\text{gen}}(w) = p_{\text{bow}}(c_1) \prod_{j=2}^{k} p(c_j \mid c_1 \cdots c_{j-1}) \times \left[\prod_{j=1}^{k-1} \big(1 - q(c_1 \cdots c_j)\big)\right] \times q(c_1 \cdots c_k)$$

Under this substring-times-boundary factorization, interior bytes **should indeed retain raw substring N-grams** (naturally preserving corpus-wide statistical sharing), while all boundary constraints are carried explicitly by $`q(h)`$, with no extra approximation required.

#### Substituting into the Viterbi recurrence

Keep all $`n`$ states and the recurrence $`H(i, v) = E(i, v) + \max_u [H(i-1, u) + T_{u, v}]`$ unchanged, modifying only:
- **Token-start emission**: $`E(i, 0) = \log p_{\text{bow}}(c_i)`$;
- **Transition matrix**: with $`h_u = c_{i-u-1}\cdots c_{i-1}`$ (the most recent $`n`$ bytes when $`u = n-1`$),
  $$T_{u, v} = \begin{cases}
  \log q(h_u), & v = 0 \quad (\text{end previous word}) \\
  \log\big(1 - q(h_u)\big), & v = \min(u+1, n-1) \quad (\text{continue current word}) \\
  -\infty, & \text{otherwise}
  \end{cases}$$

The log-score advantage of cutting from state $`u`$ over continuing is $`\log\frac{p_{\text{bow}}(c_i)}{p(c_i \mid h_u)} + \log\frac{q(h_u)}{1-q(h_u)}`$, placing boundary cuts and continuations on the same probabilistic scale.

> **Emissions vs. transitions**: Any emission independent of the predecessor state $`u`$ can equivalently be folded into position-dependent transitions $`T'_{u,v}(i) = T_{u,v} + E(i,v)`$, giving the pure-transition recurrence $`H(i,v) = \max_u [H(i-1,u) + T'_{u,v}(i)]`$. We keep $`\log p_{\text{bow}}(c_i)`$ in $`E(i,0)`$ only because it does not depend on $`u`$ and thus factors out of $`\max_u`$. If the token-initial distribution is instead conditioned on the previous word's ending as $`P(c_i \mid h_u, \mathrm{EOW})`$, it no longer factors out and must reside inside $`T_{u,0}(i)`$.

#### Calibration & three-pass training

Estimating $`q(h)`$ from the raw first-pass BNLM fragments creates a positive-feedback loop that reinforces gluing errors. BytePiece instead uses **cross-model calibration**:
1. **Pass 1**: Count $`1\sim n`$ byte N-grams (Section 3.3).
2. **Pass 2**: Run classic BNLM ($`T=0`$) pre-segmentation and prune to the largest requested size $`K_0 = \max(\text{max\_vocab\_size})`$ via Section 3.5, yielding a clean intermediate Unigram vocabulary $`V_0`$ with Viterbi usage counts $`N(w)`$.
3. **Analytic boundary estimation** (computed purely over $`V_0`$, with no extra corpus scan):
   - **BOW**: $`p_{\text{bow}}(b) = \dfrac{N_{\mathrm{pre}}(b) + 256\,p(b)}{\sum_{w \in V_0} N(w) + 256}`$, where $`N_{\mathrm{pre}}(b)`$ sums counts of words in $`V_0`$ starting with byte $`b`$ (the visit count of the 1-byte window $`(b)`$ below), smoothed with a Dirichlet prior proportional to the raw byte distribution $`p(b)`$;
   - **EOW (hierarchical suffix-backoff smoothing)**: for every byte position $`j`$ of each word $`w = c_1\cdots c_k`$ in $`V_0`$, define its **state context** $`h_j = c_{\max(1, j-n+1)}\cdots c_j`$ of length $`\min(j, n)`$ (isomorphic to the context key of DP state $`\min(j-1, n-1)`$: a word-initial prefix when $`|h| < n`$, and a rolling intra-word $`n`$-byte window when $`|h| = n`$). Let $`N_{\mathrm{pre}}(h) = \sum_{w,\, j:\, h_j = h} N(w)`$ be the total count of contiguous intra-word visits to window $`h`$, and $`N_{\mathrm{eow}}(h) = \sum_{w:\, h_k = h} N(w)`$ the count of words terminating at window $`h`$ (always $`0 \le N_{\mathrm{eow}}(h) \le N_{\mathrm{pre}}(h)`$; for $`|h| < n`$, $`N_{\mathrm{eow}}(h) = 0`$ simply means $`h \notin V_0`$). For lengths $`1`$ through $`n`$:
     $$q(h) = \frac{N_{\mathrm{eow}}(h) + \tilde{q}(h[1:])}{N_{\mathrm{pre}}(h) + 1}, \qquad q_0 = \frac{\sum_{w \in V_0} N(w)}{\sum_{w \in V_0} |w|\,N(w)}$$
     Here $`q_0`$ is the global average termination rate $`P(\mathrm{BOW})`$ above, and $`\tilde{q}(h[1:])`$ follows the **exact same suffix-backoff chain** used at DP query time (falling back through $`h[1:], h[2:], \dots`$ when unseen, down to $`q_0`$). When $`N_{\mathrm{eow}}(h) = 0`$, $`\log q(h) = \log \tilde{q}(h[1:]) - \log(N_{\mathrm{pre}}(h)+1)`$ yields a soft penalty on the same scale as byte emissions (averaging $`\approx -1.94`$ nats/byte) rather than a $`-1000`$-style ban: Pass 3 is an **open-vocabulary generator** and must retain an escape hatch to segment novel words outside $`V_0`$.
4. **Pass 3**: Re-run BNLM Viterbi over the corpus with the calibrated $`E(i,0)`$ and $`T_{u,v}`$ to generate a cleaner candidate pool, then export the final vocabulary via Section 3.5.

Here BOW/EOW denote **token-level word boundaries**, independent of the optional sequence-level `<bos>`/`<eos>` control tokens at inference. Boundary calibration affects only **training-time candidate generation**; the exported model remains a standard Unigram vocabulary, leaving **inference speed, model format, and randomized sampling completely unchanged**. Pass `boundary_calibration=False` to restore the classic two-pass pipeline.

### 3.5 Candidate Counting & Multi-Stage Pruning

During the second pass (or the third pass when boundary calibration is enabled), the BNLM Viterbi tagger segments the corpus and counts all candidate pieces, followed by three pruning stages:

1. **Count & length filtering**: Keep all 256 single bytes, plus pieces satisfying $`\mathrm{len}(w) \le L_{\max}`$ (`max_piece_length`) and $`\mathrm{count}(w) \ge c_{\min}`$ (`min_count`). Discarded pieces are re-segmented with the currently retained vocabulary, and their counts are redistributed to the resulting sub-pieces.
2. **Wasted-piece elimination**: Build a Unigram model over the retained vocabulary with $`s(w) = \log \mathrm{count}(w) - \log \sum_{w'} \mathrm{count}(w')`$, and Viterbi-decode each piece $`w`$ itself. If the optimal segmentation of $`w`$ is not $`w`$ (i.e., there exists $`w = w_1 \circ w_2 \circ \cdots`$ with $`\prod_i p(w_i) > p(w)`$), then $`w`$ can never appear in any optimal segmentation and is redundant. Remove it, redistribute its count to its sub-pieces, and repeat until convergence.
3. **Vocabulary size truncation (exact deletion NLL criterion, since v0.8.3)**: If the vocabulary still exceeds `max_vocab_size - 3` (reserving `<pad>`, `<bos>`, `<eos>`), pieces are ranked by the **exact global NLL increase $`\Delta\mathrm{NLL}(w)`$ caused by deleting them** instead of raw frequency. Let $`N = \sum_{w'} c_{w'}`$ and $`p_w = c_w / N`$. For each multi-byte piece $`w`$, find its best alternative segmentation $`\mathrm{alt}(w) = (u_1, \dots, u_k)`$ while forbidding the single-piece edge (subword $`u`$ occurs $`m_u`$ times, $`\sum_u m_u = k`$). Deleting $`w`$ re-segments its $`c_w`$ occurrences into subwords, increasing the total token count to $`N + (k-1)c_w`$ and renormalizing all surviving probabilities. The exact total NLL increase is:
   $$\Delta\mathrm{NLL}(w) = c_w \ln p_w + \big[N + (k-1)c_w\big]\ln\Big(1 + (k-1)p_w\Big) - \sum_{u} \Big[(c_u + m_u c_w)\ln(p_u + m_u p_w) - c_u \ln p_u\Big]$$
   Since the total byte count is fixed, minimizing $`\Delta\mathrm{NLL}(w)`$ directly minimizes the increase in cross-entropy BPB; its first-order expansion is exactly $`c_w(\mathrm{PMI}(w) - 1)`$, where $`\mathrm{PMI}(w) = \ln\frac{p_w}{\prod_u p_u^{m_u}}`$. Truncation proceeds in **4 geometric rounds**, shrinking from $`N_0`$ candidates to the target $`K = \text{max\_vocab\_size} - 3`$ via $`n_r = \mathrm{round}\big(N_0 (K / N_0)^{r/4}\big)`$ ($`r = 1, 2, 3, 4`$): each round drops the lowest-cost pieces in ascending $`\Delta\mathrm{NLL}(w)`$ (single bytes have $`+\infty`$ cost and are always kept; ties break by `(-count, -len, w)`), redistributes counts, runs Stage 2, and recomputes costs. Early rounds discard weak tail candidates in bulk, while later rounds remove fewer pieces for finer boundary re-evaluation and avoid empty slots left by single-shot hard cuts (4 rounds empirically match 8-round convergence). When multiple target sizes are requested, they are pruned sequentially from largest to smallest in a single training run.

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

This is **perfect sampling**: it is exactly equivalent to enumerating all segmentations for Subword Regularization, while retaining the same $`\mathcal{O}(l \cdot m)`$ linear complexity as Viterbi decoding. Here $`l`$ is the full plain-text segment length between special tokens, so for any realistic input (up to the 1 GB safety cap), sampling is strictly equivalent to enumerating all segmentations of the entire segment for Subword Regularization.

---

## References

1. Su, J. [BytePiece: A More Pure and Effective Tokenizer](https://kexue.fm/archives/9752), 2023. (in Chinese)
2. Su, J. [Random Segmentation: From Viterbi Decoding to Viterbi Sampling](https://kexue.fm/archives/9768), 2023. (in Chinese)
3. Su, J. [Random Segmentation Revisited: From Viterbi Sampling to Perfect Sampling](https://kexue.fm/archives/9811), 2023. (in Chinese)
4. Su, J. [Unsupervised Word Segmentation Based on Language Models](https://kexue.fm/archives/3956), 2016. (in Chinese)
5. Kudo, T. [Subword Regularization: Improving Neural Network Translation Models with Multiple Subword Candidates](https://arxiv.org/abs/1804.10959), 2018.
6. Goldwater, S., Griffiths, T. L., & Johnson, M. [Contextual Dependencies in Unsupervised Word Segmentation](https://aclanthology.org/P06-1085/), COLING-ACL 2006.
