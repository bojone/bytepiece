[Home](../README_en.md) · [Guide](guide_en.md) · **Algorithm** · [Implementation](implementation_en.md) · [Benchmarks](benchmarks_en.md) · [Models](../models/README_en.md) · [Changelog](CHANGELOG_en.md) · [Tests](../tests/README_en.md) &nbsp;|&nbsp; [中文](algorithm.md)

# How BytePiece works

Suppose a vocabulary contains `a`, `b`, `c`, `ab` and `bc`. Should we split `abc` into `ab + c` or `a + bc`? If both are useful, how can we sample a segmentation according to its weight? And why did we add `ab` to the vocabulary in the first place?

All three questions concern the same graph. **Tokenization** finds a highest-scoring path, **sampling** draws a path according to its weight, and **training** determines which edges exist and what each edge scores.

[1. Bytes and boundaries](#1-bytes-and-preprocessing) · [2. Best path](#2-viterbi-tokenization) · [3. Vocabulary learning](#3-grow-and-prune) · [4. Sampling paths](#4-perfect-sampling) · [References](#references)

## 1. Bytes and preprocessing

### 1.1 From bytes to pieces

Write an ordinary span of input as a byte sequence $`x=(x_1,\ldots,x_l)`$, with $`x_i\in\{0,\ldots,255\}`$. A **piece** is a nonempty byte string in the ordinary vocabulary $`V`$. Each occurrence of a piece in a segmentation is a token. One piece can occur many times in a document.

A trained vocabulary retains all 256 single bytes. Every byte string therefore has at least one valid path: one token per byte. Even if a Chinese character has no entry of its own, the tokenizer can represent its UTF-8 bytes individually. To recover text, concatenate the bytes of the pieces before decoding.

### 1.2 Normalization and boundaries

- **Input.** BytePiece normalizes `str` to Unicode NFC before encoding it as UTF-8. For example, `e` followed by `\u0301` yields the same bytes as `é`. Decoding recovers the normalized text. For `bytes` input, BytePiece uses the bytes as supplied.
- **Training.** Pieces cannot cross document boundaries. Spaces, punctuation and newlines can all occur in a piece, as in `:\n    `. The default `isolate_digits=0` adds no boundaries. A positive integer `k` separates ASCII digits from other content and limits each digit piece to `k` digits. With `'inf'`, digit runs remain separate and only `max_piece_length` limits their length.
- **Encoding.** The tokenizer emits recognized atomic symbols separately and segments the ordinary spans between them. The training option `ensure_unicode=True` constrains the construction of multibyte pieces, as described in §3.2.

The optimality and sampling results below apply to **one complete span**. Training and encoding use windows of at most 16 MiB and 1 GiB, respectively. For longer spans the decoder traces back from the window end to a piece boundary, emits the leading portion and resumes at that boundary. Training counts adjacent pairs across windows. Later windows cannot revise the portion already emitted.

## 2. Viterbi tokenization

### 2.1 Scoring a path

Take byte boundaries $`0,1,\ldots,l`$ as vertices. Whenever $`w_{i,e}=x_{i+1}\cdots x_e`$ is an available piece, draw an edge from $`i`$ to $`e`$ with score $`s(w_{i,e})`$. All edges point to the right. Each path from 0 to $`l`$ corresponds to exactly one segmentation. Write $`\Omega(x)`$ for the set of all valid segmentations.

In a Unigram vocabulary built from counts, $`s(w)=\ln p(w)`$. The score of a path is the sum of its edge scores:

$$
S(\boldsymbol w)=\sum_{j=1}^k s(w_j),\qquad
\boldsymbol w^\ast\in\mathop{\arg\max}_{\boldsymbol w\in\Omega(x)} S(\boldsymbol w).
$$

**Example: three paths.** Give `a`, `b`, `c`, `ab` and `bc` probabilities 0.20, 0.10, 0.10, 0.10 and 0.15, respectively. The remaining pieces account for 0.35 of the probability mass and do not match `abc`. For ease of calculation, the table shows path weights $`\exp S`$.

| Segmentation | Calculation | Path weight |
| :--- | :--- | ---: |
| `a + b + c` | 0.20 × 0.10 × 0.10 | 0.002 |
| `ab + c` | 0.10 × 0.10 | 0.010 |
| `a + bc` | 0.20 × 0.15 | **0.030** |

`a + bc` wins. Both it and `ab + c` have two tokens, but its weight is three times as large. Taking the negative base-2 logarithm of the weight gives the path cost in bits, $`-S/\ln 2`$. Dividing by the fixed input length in bytes gives the BPB of this segmentation under the model.

**What is normalized?** Piece probabilities satisfy $`\sum_{w\in V}p(w)=1`$. For a fixed token count $`k`$, the product weights also sum to one over $`V^k`$. Summing over all lengths would contribute one for each length. A probability distribution over all finite byte strings would require a length or stopping rule and a sum over paths spelling the same string. In §4 we normalize only over the finite set $`\Omega(x)`$ for a given input.

### 2.2 A recurrence over the last piece

Let $`I(e)=\{i:0\le i\lt e,\ w_{i,e}\in V\}`$ contain the valid predecessors of endpoint $`e`$, counting only available edges. If an optimal path ends with $`i\to e`$, its prefix ending at $`i`$ must also be optimal. Otherwise we could improve the whole path by replacing just that prefix. Hence

$$
F(0)=0,\qquad
F(e)=\max_{i\in I(e)}\big[F(i)+s(w_{i,e})\big].
$$

Record a maximizing predecessor $`r(e)`$. Start at $`e=l`$ and repeatedly set $`e\leftarrow r(e)`$ until reaching 0 to recover the pieces in reverse order. The implementation visits starts in ascending order and updates only on a strict improvement. At a tied endpoint, the earlier start wins, giving the longer final piece.

A double-array trie finds matching pieces starting at each byte. If the longest piece occupies $`L_{\max}`$ bytes, the forward pass takes $`O(lL_{\max})`$ time, linear in the input length for a fixed vocabulary. Forward scores need only the last $`L_{\max}`$ positions. Traceback storage grows with the span length. See [Implementation](implementation_en.md).

## 3. Grow-and-Prune

So far we have taken the vocabulary and scores as given. To learn them, **Grow** estimates how much a merge would save. **Prune** estimates how much it would cost to split a piece back up. The two stages use the following sign conventions and units:

| Stage | Quantity | Favorable sign | Unit |
| :--- | :--- | :--- | :--- |
| Grow | Cost before merging minus cost after merging | Positive gain | nat |
| Unigram Prune | Cost after splitting minus cost before splitting | Negative delta | nat |
| Higher-order Prune | Cost after splitting minus cost before splitting | Negative delta | bit |

![Growing a vocabulary from single bytes and pruning it with unigram or higher-order leave-one-out costs](assets/architecture_en.svg)

Let $`C_{d,w}`$ count occurrences of piece $`w`$ in document $`d`$. Write $`C_w=\sum_d C_{d,w}`$, $`T_d=\sum_w C_{d,w}`$ and $`T=\sum_d T_d`$. The corpus contains $`B`$ bytes after the preprocessing in §1. Changing the segmentation changes $`T`$ while keeping $`B`$ fixed. Natural logarithms give costs in nats. Divide by $`\ln 2`$ to convert to bits.

### 3.1 Grow: the gain from a merge

**Fix the current segmentation.** The unigram maximum likelihood estimate is $`p(w)=C_w/T`$. Write $`\phi(x)=x\ln x`$, with $`\phi(0)=0`$. The in-sample negative log likelihood is

$$
\mathcal L_1=-\sum_{w:C_w\gt 0} C_w\ln\frac{C_w}{T}
=\phi(T)-\sum_{w\in V}\phi(C_w).
$$

Consider a single merge $`u+v\to uv`$ that creates a new piece `uv` from $`f`$ disjoint adjacent pairs. The total falls to $`T-f`$, and the new piece has count $`f`$. For $`u\ne v`$, each component loses $`f`$ occurrences. For $`u=v`$, one piece loses $`2f`$ occurrences. For instance, a run of three `a` tokens yields only one `aa` merge.

Set $`A(x,f)=\phi(x)-\phi(x-f)`$. The other terms cancel, giving the [unigram merge gain](https://kexue.fm/archives/5476):

$$
G(u,v)=\mathcal L_{\mathrm{before}}-\mathcal L_{\mathrm{after}}
=A(T,f)+\phi(f)-\begin{cases}
A(C_u,f)+A(C_v,f), & u\ne v, \\
A(C_u,2f), & u=v.
\end{cases}
$$

The difference is exact for this change in counts. When ranking candidates, the trainer gives even an unobserved single byte a count of one and uses the resulting working counts and total. Several merges can compete for the same position. After adding a batch of pieces, the trainer tokenizes the corpus again to see how often each piece is used.

**Connection to pointwise mutual information.** When $`f`$ is small relative to the counts, $`A(x,f)\approx f(\ln x+1)`$. For distinct $`u,v`$, substitution yields

$$
G(u,v)\approx f\left(\ln\frac{fT}{C_u C_v}-1\right).
$$

The logarithm has the form of pointwise mutual information (PMI). It compares the observed pair count $`f`$ with the reference count $`C_uC_v/T`$ under independence. Document boundaries and disjoint pairing affect this approximation. For $`T=400`$, $`C_u=C_v=25`$ and $`f=4`$, the approximation gives −0.240 nats while the original expression gives **+0.417 nats**. The trainer uses the original expression. A threshold on PMI alone would miss this candidate.

### 3.2 Grow: batches and vocabulary snapshots

**How are candidates generated?** Round zero starts with all single bytes. A $`256\times256`$ table counts adjacent byte pairs, from which the trainer adds up to 256 new pieces. Subsequent rounds use the current vocabulary to run Viterbi and collect piece counts and pair counts in the same pass. A candidate must satisfy the length and byte constraints, occur at least twice as a pair and have positive merge gain.

Rank pairs by decreasing gain, then decreasing pair count. Break remaining ties by ascending bytewise lexicographic order, first on the left piece and then on the right. Different pairs can spell the same byte string. The trainer skips strings it has already tried.

**How many pieces can a round add?** Suppose a round starts with $`M`$ ordinary pieces. Removing unused multibyte pieces leaves $`M_{\mathrm{live}}`$ entries. After round zero, the maximum number of additions per round is

$$
\min\big(\lfloor 1.5M\rfloor,2^{20}-1\big)-M_{\mathrm{live}}.
$$

For example, a round starting with 1,000 pieces and retaining 950 can add up to 550. Actual growth also depends on the number of eligible candidates.

**How does a character emerge from bytes?** The UTF-8 bytes of `中` are `E4 B8 AD`. The first merge gives `E4 B8`, which cannot yet be decoded on its own. Appending `AD` completes the character. The default `ensure_unicode=True` uses six states to distinguish complete pieces from intermediate prefixes:

| State | Meaning | Allowed state on the right |
| :--- | :--- | :--- |
| 0 | Complete UTF-8 string | 0 |
| 1 | One continuation byte, `80`–`BF` in hexadecimal | None |
| 2, 3, 4 | Valid proper prefix of one character, needing 1, 2 or 3 more continuation bytes, respectively | 1 |
| 5 | Any other byte string | None |

This table checks the states of the two operands. The result is classified again because some leading bytes place tighter restrictions on the second byte. When exporting a snapshot, the trainer removes incomplete or invalid multibyte pieces and credits their counts to the constituent bytes, including repeated bytes. All single bytes remain available.

**When does pruning begin?** Subtract the three built-in symbols and any entries reserved at training time from `max_vocab_size` to get the ordinary piece budget $`K`$, with a minimum of 256. A tier with $`K=256`$ can be exported at round zero. Larger budgets use the threshold $`\lceil 1.5K\rceil`$. For `min_compression` alone, see §3.5.

Each round collects counts before checking the vocabulary size at the start of that round. Tiers that reach their thresholds prune independent copies of the current snapshot. The remaining tiers then take the new pieces. If there are no more candidates, all remaining tiers use the current snapshot. Tiers share the growth process. Unigram pruning can also share leave-one-out statistics for the same snapshot. Higher-order pruning re-encodes the corpus for each tier.

### 3.3 Unigram Prune: from a count delta to a leave-one-out correction

**Why leave out a document?** Suppose a piece occurs 50 times. If all 50 occurrences fall in one document, the count drops to zero when we exclude it. If they occur once each in 50 documents, excluding any one of them leaves 49 occurrences. Leave-one-document-out (LOO) scoring distinguishes these cases.

Take $`\varepsilon=10^{-4}`$. For a fixed segmentation and vocabulary, the unigram LOO probability and the full LOO loss are

$$
\begin{aligned}
p^{(-d)}(w)&=\frac{C_w-C_{d,w}+\varepsilon}{T-T_d+\varepsilon |V|},\\
\Phi(w)&=\sum_{d:C_{d,w}\gt0} C_{d,w}\ln(C_w-C_{d,w}+\varepsilon),\\
\mathcal L_{\mathrm{LOO}}&=\sum_d T_d\ln(T-T_d+\varepsilon |V|)-\sum_w\Phi(w).
\end{aligned}
$$

With only a compression target, unigram Grow uses this full loss to decide when to stop. Recomputing the same objective for every deletion would require updating subpiece counts and lengths in each document. Pruning starts from a simpler difference.

**Step 1: derive the in-sample delta with all other boundaries fixed.** Temporarily disable multibyte piece $`w`$ and run Viterbi on its bytes using the remaining pieces. Suppose the replacement has length $`k\ge2`$ and contains $`m_u`$ copies of each piece $`u`$, with $`\sum_u m_u=k`$. Replacing all $`f=C_w`$ occurrences of $`w`$ adds $`a_u=m_u f`$ occurrences of each subpiece and increases the total by $`h=(k-1)f`$. The count identity in §3.1 gives

$$
\Delta_{\mathrm{MLE}}(w)=\phi(T+h)-\phi(T)+\phi(f)
-\sum_u\big[\phi(C_u+a_u)-\phi(C_u)\big].
$$

For example, both copies of `a` in `aa → a + a` contribute to the same count, adding $`2f`$ in total. Since $`\phi`$ is nonlinear, combine these contributions before taking the difference. This delta is exact for the counts under one substitution rule. A positive value means the split increases cost.

**Step 2: correct the contribution of the deleted piece.** On entering unigram pruning, compute and save a correction for each candidate from the initial snapshot:

$$
\delta\Phi(w)=\min\big(0,\Phi(w)-\phi(C_w)\big).
$$

Subsequent rounds retain this correction and use current pooled counts for the subpieces and total length. Set $`\widetilde T=T+\varepsilon |V|`$ and $`\widetilde C_u=C_u+\varepsilon`$. Grouping common logarithmic terms gives the unigram deletion score used in the implementation:

$$
\begin{aligned}
\widehat\Delta_1(w)={}& f\ln\frac{f}{\widetilde T}+\delta\Phi(w)
+(T+h)\ln\left(1+\frac{h}{\widetilde T}\right)\\
&-\sum_u\left[\widetilde C_u\ln\left(1+\frac{a_u}{\widetilde C_u}\right)
+a_u\ln\frac{\widetilde C_u+a_u}{\widetilde T}\right].
\end{aligned}
$$

Setting $`\varepsilon=0`$ and $`\delta\Phi=0`$ and using $`\sum_u a_u=f+h`$ recovers $`\Delta_{\mathrm{MLE}}`$. This is also the score used with external counts and no document statistics. With the correction, $`\widehat\Delta_1`$ approximates the change in the full LOO loss.

**Step 3: delete a batch and redistribute counts.** Single bytes are exempt from deletion. The trainer first filters out multibyte pieces with counts below two, then removes dead pieces. If splitting a piece's own bytes strictly improves its score, any ordinary path containing that piece can be improved in place. The trainer removes the piece, credits its count to the replacements, updates scores and repeats the check.

While the vocabulary exceeds its budget, each round uses a temporary cap of $`\max(K,\lfloor |V|/2\rfloor)`$, applies the selection rule in §3.5, redistributes counts and removes dead pieces. Once the cap is met, unigram pruning with LOO corrections allows up to two cleanup rounds for further beneficial deletions within budget.

### 3.4 Higher-order Prune: the cost of a split in context

#### Training: compare rules on a common corpus

With `order` set to an integer above 1 or `'inf'`, Grow still ranks merges by unigram gain. Prune uses the [any-gram](https://github.com/bojone/any-gram) hierarchical gated model with its document-prefix cache enabled by default (`cache=True`).

Each round starts by tokenizing the training corpus with Viterbi under the current vocabulary, yielding token sequences $`D`$ grouped by document. For each observed multibyte piece $`w`$, the trainer still uses unigram scores to find the alternative segmentation. Replacing every occurrence of $`w`$ in $`D`$ with that segmentation yields $`D_w`$. Each rule starts from the same $`D`$.

Let $`\theta`$ denote the gates calibrated on $`D`$, $`n`$ the order and $`a`$ the cache setting. Given a corpus $`X`$, $`P_{n,a}^{(-d)}`$ uses global counts from $`X`$ with document $`d`$ excluded. At fixed gates, the target delta for a single rule is

$$
\begin{aligned}
\mathcal L_{n,a}(X;\theta)&=-\sum_d\sum_{t=1}^{|X_d|}\log_2 P_{n,a}^{(-d)}(X_{d,t}\mid X_{d,\lt t};\theta),\\
\Delta_{\mathrm{fix}}(w)&=\mathcal L_{n,a}(D_w;\theta)-\mathcal L_{n,a}(D;\theta).
\end{aligned}
$$

The base model uses counts from the training fold. At finite order $`n`$ it uses at most the last $`n-1`$ tokens. At unbounded order it uses all matching suffixes with successors. The optional cache also uses frequencies and suffix matches from the observed prefix of the current document. It updates after each prediction and resets at document boundaries.

Higher-order pruning uses `exact=False` and keeps the gates $`\theta`$ calibrated on $`D`$. Eligible split rules can share a scan of $`D`$ to estimate each $`\Delta_{\mathrm{fix}}(w)`$. If only one distinct rule changes the corpus, finite orders give the full fixed-gate delta and unbounded order can still give an estimate.

The fast path recomputes the replacement block and affected following positions locally and estimates effects outside that window. Even documents without $`w`$ can see different global counts after edits elsewhere. See [Replacement perturbations in any-gram](https://github.com/bojone/any-gram/blob/main/docs/perturbation_en.md).

`ag_bp_splits_v1` writes cost deltas in candidate order (bits after the split minus bits before it), matching Python’s `delta_bits()`. BytePiece reuses source token counts from this round of encoding to compute the number of extra tokens.

Each round selects deletions as in §3.5, then re-encodes the corpus and updates counts. Higher-order scoring runs for up to two rounds, followed by cleanup of unused and dead pieces. The exported tokenizer still uses a Unigram vocabulary.

#### Evaluation: compare vocabularies on a common held-out set

Use each tokenizer $`\tau`$ to encode both the training corpus and the held-out set, fitting a language model on the training corpus. Let held-out document $`d`$ occupy $`L_d`$ bytes and contain $`T_d`$ tokens after segmentation. Evaluation uses all training counts (`loo=-1`):

$$
\mathrm{BPB}_{n,a}(\tau)=-\frac{1}{\sum_d L_d}\sum_d\sum_{t=1}^{T_d}\log_2 P_{n,a}(x_{d,t}\mid x_{d,\lt t}).
$$

With a fixed tokenizer, switching the evaluation cache on and off measures its contribution to prediction. With a fixed evaluator version, order and cache setting, switching tokenizers compares pruning methods. Training uses LOO statistics to select pieces. The held-out set measures the performance of the resulting vocabulary. See the [pruning comparison](benchmarks_en.md#21-higher-order-pruning).

### 3.5 Vocabulary cap and minimum compression

Vocabulary size affects the number of rows in the embedding table. Sequence length affects the number of tokens the model processes. For $`B`$ training bytes, a target minimum of $`C`$ B/Tok implies a target token count of at most $`B/C`$. Here $`K`$ excludes reserved entries.

| Budget | When Grow exports | How Prune selects |
| :--- | :--- | :--- |
| Only $`K`$ | At the growth threshold in §3.2 | Meet the vocabulary cap and allow further beneficial deletions |
| Only $`C`$ | Once compression reaches the target, compare successive LOO costs to set the threshold as described below | Select beneficial deletions within the token budget. Compression may exceed the target. |
| Both $`K,C`$ | Use the threshold for $`K`$ | Prioritize the vocabulary cap if the two constraints conflict |

With only $`C`$ set, the trainer monitors the full LOO loss in §3.3 for unigram pruning or the base model's LOO cost at the requested higher order. At the first increase over the previous observation, let $`M`$ be the vocabulary size at the start of the round. Set the export threshold to $`\min(\lceil 1.5^2 M\rceil,2^{20}-1)`$. This allows roughly two rounds at full growth. Actual growth may be slower, or a lack of candidates may stop it early.

**How much of the budget goes to this round?** Suppose there are $`M_{\mathrm{live}}`$ active pieces and $`T_0`$ corpus tokens. This total excludes the minimum counts assigned to unused byte fallbacks. With a vocabulary cap, the remaining deletion quota is $`D=\max(0,M_{\mathrm{live}}-K)`$; otherwise, set $`D=0`$. For $`C\gt 1`$, the remaining token budget is $`B_{\mathrm{tok}}=\max(0,B/C-T_0)`$. Each piece spans at least one byte, so set $`B_{\mathrm{tok}}=+\infty`$ when $`C=1`$ or the compression target is omitted.

With $`m`$ higher-order rounds left, allocate a minimum of $`D_r=\lceil D/m\rceil`$ deletions and a budget of $`B_r=B_{\mathrm{tok}}/m`$ to this round. Recompute both from the actual counts in the next round. Unigram pruning uses the temporary cap in §3.3 to set the quota and has access to the entire remaining token budget. Once the cap is met, the cleanup rounds share only the token budget.

For candidate $`w_i`$, let $`\Delta_i`$ be its individual deletion score, $`k_i`$ the length of its alternative split and $`\delta_i=(k_i-1)C_{w_i}`$ the extra tokens. Set a price $`\lambda\ge0`$ per extra token and choose a deletion set $`S`$ by solving

$$
\begin{aligned}
\Delta(S)&=\sum_{i\in S}\Delta_i,\qquad H(S)=\sum_{i\in S}\delta_i,\\
S^\ast(\lambda)&\in\mathop{\arg\min}_{|S|\ge D_r}\big[\Delta(S)+\lambda H(S)\big].
\end{aligned}
$$

At a fixed price, each deletion costs $`\Delta_i+\lambda\delta_i`$. Select every negative-cost item. If fewer than $`D_r`$ qualify, take the cheapest remaining items until the quota is met. This gives an optimum of the linear subproblem.

**Why can raising the price never increase the linear estimate of token growth?** Take $`0\le\lambda_1\lt\lambda_2`$ and write $`S_j=S^\ast(\lambda_j)`$. Optimality at the two prices gives

$$
\begin{aligned}
\Delta(S_1)+\lambda_1 H(S_1)&\le\Delta(S_2)+\lambda_1 H(S_2),\\
\Delta(S_2)+\lambda_2 H(S_2)&\le\Delta(S_1)+\lambda_2 H(S_1).
\end{aligned}
$$

Adding the inequalities gives $`(\lambda_2-\lambda_1)[H(S_2)-H(S_1)]\le0`$, hence $`H(S_2)\le H(S_1)`$. This monotonicity motivates a search over prices.

**Check the whole set against the budget.** Suppose the vocabulary contains `abc` and `ab` but no `bc`. If the best alternative to `abc` is `ab + c`, deleting `abc` alone adds one token per occurrence. If the batch also deletes `ab`, only `a + b + c` remains, adding two tokens per occurrence. To capture this dependency, the trainer masks all pieces in $`S`$ at once and segments each deleted piece with the remaining vocabulary. Keeping the original outer boundaries and counts fixed gives

$$
\widehat{\Delta T}_{\mathrm{nested}}(S)=\sum_{w\in S}\big[k_w(V\setminus S)-1\big]C_w,
$$

where $`k_w(V\setminus S)`$ counts the pieces in the replacement for $`w`$ under the remaining vocabulary. The trainer tries a price of zero first. If the joint increase exceeds the round's budget $`B_r`$, it checks a set that meets the quota by taking the smallest individual token increases. If that set uses up or exceeds the budget, the quota takes priority. If there is room to spare, the trainer raises the price and uses bisection, retaining a feasible set it has checked. It rounds costs to the nearest millionth for comparison.

The monotonicity proof applies to the unrounded linear quantity $`H`$. Removing several pieces can change their alternatives, and re-encoding a whole document can move the outer boundaries as well. To check the achieved compression, encode the training corpus with the exported vocabulary.

### 3.6 Comparison with classical BPE

Both approaches can start with single bytes and merge adjacent pieces. They differ in how a merge affects later segmentations.

| Question | Classical byte-level BPE | BytePiece |
| :--- | :--- | :--- |
| Which pairs are merged during training? | Typically the most frequent pair at each step | Batches of candidates ranked by unigram merge gain |
| How are competing segmentations resolved? | By learned merge priority | By the total score of each path |
| What does the encoder retain? | Vocabulary and merge priorities | Vocabulary and piece scores |

Return to `abc`. If `a + b` takes priority over `b + c` in BPE and no longer merge applies, the result is `ab + c`. The Unigram vocabulary in §2 selects `a + bc`. The two decisions reflect different scoring rules. Speed, memory and compression also depend on the implementation and corpus. See [Benchmarks](benchmarks_en.md) for the configurations measured.

## 4. Perfect sampling

![Two recurrences on the same graph: Viterbi takes the maximum, sampling sums path weights](assets/viterbi_sampling_en.svg)

### 4.1 From the best path to a distribution over paths

For a given input $`x`$ and inverse temperature $`\alpha\ge0`$, define a distribution on the same paths as in §2:

$$
P_\alpha(\boldsymbol w\mid x)=\frac{\exp(\alpha S(\boldsymbol w))}{Z(l)},\qquad
Z(l)=\sum_{\boldsymbol v\in\Omega(x)}\exp(\alpha S(\boldsymbol v)).
$$

In the `abc` example, at $`\alpha=1`$ the three weights sum to $`0.002+0.010+0.030=0.042`$. The probability of drawing `a + bc` is therefore $`0.030/0.042=5/7`$. At $`\alpha=0`$, each valid path has probability $`1/3`$. As $`\alpha`$ tends to infinity, the mass concentrates on the paths of highest score. A negative `alpha` has a separate meaning in the API: it selects deterministic Viterbi decoding.

Suppose three equally weighted candidates arrive in sequence. Tossing a fair coin between each new candidate and the current winner gives each of the first two candidates probability $`1/4`$, but the last one probability $`1/2`$. At the second toss, the current winner represents both earlier candidates. It should carry their combined weight.

### 4.2 Prefix partition functions and weighted reservoir sampling

Group the paths to $`e`$ by their last edge. For each valid predecessor $`i\in I(e)`$, all paths to $`i`$ can take the same final edge. The empty prefix has exactly one empty path of weight one, so

$$
Z(0)=1,\qquad Z(e)=\sum_{i\in I(e)}Z(i)\exp\big(\alpha s(w_{i,e})\big).
$$

Let $`A(e)=\ln Z(e)`$. Replacing the maximum in §2 by a log-sum-exp gives the forward recurrence for sampling:

$$
A(0)=0,\qquad A(e)=\mathop{\mathrm{logsumexp}}_{i\in I(e)}\big[A(i)+\alpha s(w_{i,e})\big].
$$

The decoder keeps one sampled predecessor per endpoint. Let $`W`$ be the total weight of the groups seen so far and $`q`$ the weight of the incoming group. Replace the predecessor with the incoming start with probability $`q/(W+q)`$, then set $`W\leftarrow W+q`$. The first group with positive weight is always selected. If an earlier group has weight $`u`$, its probability of remaining selected after the update is

$$
\frac{u}{W}\cdot\frac{W}{W+q}=\frac{u}{W+q}.
$$

Thus each predecessor is selected in proportion to its group's weight. Consider a path through $`0=e_0\lt e_1\lt\cdots\lt e_k=l`$. Each endpoint's choice depends only on the group weights and an independent random draw. Multiplying the conditional probabilities along the traceback cancels all intermediate partition functions:

$$
\prod_{j=1}^k\frac{Z(e_{j-1})\exp\big(\alpha s(w_j)\big)}{Z(e_j)}
=\frac{\exp(\alpha S(\boldsymbol w))}{Z(l)}.
$$

This is **perfect sampling**: in exact arithmetic, the recurrence is equivalent to enumerating all valid segmentations of the complete span and sampling from the target distribution. The implementation accumulates weights in log space and visits the same edges as Viterbi, with the same $`O(lL_{\max})`$ time bound. See §1.2 for the windowing rule on long inputs.

## References

1. Su, J. [BytePiece: A More Pure and Higher-Compression Tokenizer](https://kexue.fm/archives/9752), 2023. (in Chinese)
2. Su, J. [Minimum Entropy Principle (II): Vocabulary Construction](https://kexue.fm/archives/5476), 2018. (in Chinese)
3. Su, J. [Random Segmentation: From Viterbi Decoding to Viterbi Sampling](https://kexue.fm/archives/9768), 2023. (in Chinese)
4. Su, J. [Random Segmentation Revisited: From Viterbi Sampling to Perfect Sampling](https://kexue.fm/archives/9811), 2023. (in Chinese)
5. Kudo, T. [Subword Regularization: Improving Neural Network Translation Models with Multiple Subword Candidates](https://arxiv.org/abs/1804.10959), 2018.
6. Su, J. [From Substrings to Words: Boundary Calibration for Unsupervised Word Segmentation](https://kexue.fm/archives/12036), 2026. (in Chinese; legacy BNLM pipeline in `0.6.3`–`0.9.3`)
7. Su, J. [A Scaling Law for the Count Threshold (`min_count='auto'`)](https://kexue.fm/archives/12042), 2026. (in Chinese; legacy BNLM pipeline in `0.6.3`–`0.9.3`)
