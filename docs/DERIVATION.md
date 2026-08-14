# Deriving FlashAttention from first principles

This document derives both the tiled forward pass and the backward pass by hand.
Every equation here maps onto a specific line in `flash_attn_triton/kernels/`.

Notation: a single (batch, head) slice, with

- $Q \in \mathbb{R}^{N \times d}$, $K, V \in \mathbb{R}^{N \times d}$
- $\tau = 1/\sqrt{d}$ the softmax scale
- $S = \tau QK^\top \in \mathbb{R}^{N \times N}$ the score matrix
- $P = \mathrm{softmax}_{\text{row}}(S)$
- $O = PV$

The entire problem is that $S$ and $P$ are $N \times N$. At $N = 8192$ with fp16
and 32 heads, one such matrix is 4 GB. FlashAttention's claim is that we never
need it — not in the forward pass, and not in the backward pass either.

---

## 1. Forward: online softmax

### 1.1 The safe softmax, and why it resists tiling

Numerically stable softmax subtracts the row max:

$$p_j = \frac{e^{s_j - m}}{\sum_k e^{s_k - m}}, \qquad m = \max_k s_k$$

The subtraction is not optional. With $\tau^{-1}$-scaled dot products of
realistic magnitude, $s_j$ routinely reaches 20–30; $e^{30} \approx 10^{13}$
still fits fp32, but the sum over thousands of terms does not reliably, and in
fp16 $e^{12}$ already overflows.

The difficulty is that $m$ is a property of the **whole row**. A tiled kernel
sees one block of $s$ at a time, so it cannot know $m$ when it processes the
first block. Classic implementations solve this with three passes over the row
(max, then sum, then normalise) — three trips through HBM, which is exactly the
cost we are trying to eliminate.

### 1.2 The rescaling identity

Online softmax fixes this with one observation. Suppose after processing some
prefix of the row we hold a running max $m^{(t)}$ and running sum

$$\ell^{(t)} = \sum_{j \le t} e^{s_j - m^{(t)}}$$

Now a new block arrives with block max $\tilde m$, and the max increases to
$m^{(t+1)} = \max(m^{(t)}, \tilde m)$. Every previously accumulated term was
divided by the *old* max, but

$$e^{s_j - m^{(t)}} = e^{s_j - m^{(t+1)}} \cdot e^{m^{(t+1)} - m^{(t)}}$$

so the old sum can be repaired by a single scalar multiply:

$$\boxed{\;\ell^{(t+1)} = \alpha\,\ell^{(t)} + \sum_{j \in \text{block}} e^{s_j - m^{(t+1)}}, \qquad \alpha = e^{m^{(t)} - m^{(t+1)}}\;}$$

Since $m^{(t)} \le m^{(t+1)}$, we have $\alpha \in (0, 1]$ — the correction only
ever *shrinks* what is already accumulated, so it cannot overflow.

### 1.3 Extending it to the output

The same correction applies to the unnormalised output accumulator
$\mathrm{acc}^{(t)} = \sum_{j \le t} e^{s_j - m^{(t)}} v_j$:

$$\mathrm{acc}^{(t+1)} = \alpha\,\mathrm{acc}^{(t)} + \sum_{j \in \text{block}} e^{s_j - m^{(t+1)}} v_j$$

and at the end $O_i = \mathrm{acc}^{(T)} / \ell^{(T)}$.

This is the whole forward algorithm. Note that $\alpha$ multiplies a
$(B_M \times d)$ accumulator, not a $(B_M \times N)$ matrix — the cost of the
correction is proportional to the *output* size, not the score-matrix size,
which is why it is essentially free.

**In the code** (`forward.py`): `m_i`, `l_i`, `acc` are the three accumulators;
`alpha = tl.math.exp2(m_i - m_ij)` is the correction; `acc = acc * alpha[:, None]`
rescales, and the loop skips key blocks entirely under causal masking via
`hi = (start_m + 1) * BLOCK_M`.

### 1.4 The base-2 substitution

We compute $2^x$ rather than $e^x$, because `exp2` is a single hardware
instruction (`ex2.approx.f32`) whereas `exp` costs an extra multiply. Folding
$\log_2 e$ into the score scale:

$$e^{s - m} = 2^{\log_2(e)\,(s-m)} = 2^{\hat s - \hat m}, \qquad \hat s = s \log_2 e$$

The kernel therefore keeps `m_i` in base-2 units and converts back only once, when
writing the log-sum-exp:

$$L_i = \log \sum_j e^{S_{ij}} = \hat m_i \ln 2 + \log \ell_i$$

### 1.5 What is stored

The forward pass writes $O$ (size $N \times d$) and $L$ (size $N$) — and nothing
else. The $O(N^2)$ intermediate is gone. Storing $L$ rather than the separate
$(m, \ell)$ pair is a small but real choice: it is one array instead of two, and
it is the form the backward pass actually wants.

---

## 2. Backward: gradients by hand

Given $dO = \partial \mathcal{L} / \partial O$, we want $dQ$, $dK$, $dV$.

### 2.1 The two easy ones

From $O = PV$, straightforwardly:

$$dV = P^\top\, dO \qquad\Longrightarrow\qquad dV_j = \sum_i P_{ij}\, dO_i$$

$$dP = dO\, V^\top \qquad\Longrightarrow\qquad dP_{ij} = dO_i \cdot V_j$$

### 2.2 Through the softmax

This is the step that looks like it needs $O(N^2)$ working memory, and does not.

Softmax is applied per row, so rows are independent. For a single row with
$p = \mathrm{softmax}(s)$, the Jacobian is

$$\frac{\partial p_j}{\partial s_k} = p_j(\delta_{jk} - p_k)$$

Therefore

$$dS_k = \sum_j dP_j \frac{\partial p_j}{\partial s_k}
      = \sum_j dP_j\, p_j (\delta_{jk} - p_k)
      = p_k\, dP_k - p_k \sum_j p_j\, dP_j$$

$$\boxed{\;dS_{ij} = P_{ij}\big(dP_{ij} - D_i\big), \qquad D_i = \sum_j P_{ij}\, dP_{ij}\;}$$

The Jacobian is a full $N \times N$ matrix per row, but it collapses into a
**single scalar per row**, $D_i$. That is the fact that makes a memory-efficient
backward pass possible at all.

### 2.3 Computing $D_i$ without the score matrix

As written, $D_i = \sum_j P_{ij} dP_{ij}$ still ranges over all keys. But
substitute $dP_{ij} = dO_i \cdot V_j$:

$$D_i = \sum_j P_{ij} (dO_i \cdot V_j) = dO_i \cdot \Big(\sum_j P_{ij} V_j\Big) = dO_i \cdot O_i$$

$$\boxed{\;D_i = \sum_d O_{id}\, dO_{id}\;}$$

A row-wise dot product of two $N \times d$ tensors we already have. This is the
single cheapest and most important identity in the backward pass: it turns an
$O(N^2)$ reduction into an $O(Nd)$ one, and it is why `_attn_bwd_preprocess`
exists as a tiny standalone kernel.

### 2.4 Back to Q and K

From $S = \tau QK^\top$:

$$dQ_i = \tau \sum_j dS_{ij} K_j, \qquad dK_j = \tau \sum_i dS_{ij} Q_i$$

### 2.5 Recomputation

Every formula above needs $P$, which we deliberately did not store. We rebuild it
tile by tile from the saved log-sum-exp:

$$P_{ij} = \exp(S_{ij} - L_i), \qquad S_{ij} = \tau\, Q_i \cdot K_j$$

Because $L_i$ is the *exact* row log-sum-exp computed in the forward pass, this
recomputation is not an approximation and needs no second max-finding pass. It
costs one extra $QK^\top$ per tile. That trade — recompute cheap FLOPs to avoid
expensive HBM traffic — is the same trade as gradient checkpointing, applied at
the level of a single operator.

**In the code** (`backward.py`): `p = tl.math.exp2((qk - lse[:, None]) * LOG2_E)`.

---

## 3. Work partitioning, and why there are two backward kernels

Look at the reduction axes:

| gradient | formula | reduces over |
|---|---|---|
| $dV_j$ | $\sum_i P_{ij} dO_i$ | queries $i$ |
| $dK_j$ | $\tau \sum_i dS_{ij} Q_i$ | queries $i$ |
| $dQ_i$ | $\tau \sum_j dS_{ij} K_j$ | keys $j$ |

$dK$/$dV$ reduce over $i$; $dQ$ reduces over $j$. A single kernel can only make
one of these a private, in-register accumulation. The other must be summed
*across* thread blocks — which in practice means `atomic_add` into HBM.

That has three costs: it is non-deterministic (floating-point addition is not
associative, so results vary run to run); fp16 atomics are slow; and it requires
zero-initialising the gradient buffer first.

So we split:

- **`_attn_bwd_dkdv`** — one program per key block, loops over query blocks.
  $dK_j$, $dV_j$ accumulate privately in fp32 registers.
- **`_attn_bwd_dq`** — one program per query block, loops over key blocks.
  $dQ_i$ accumulates privately.

Both recompute $S$ and $P$ for the tiles they touch, so the score matmul happens
twice overall. In exchange the implementation is deterministic, atomic-free, and
each output element is written exactly once. `test_backward_is_deterministic`
pins that property down.

This split is the same partitioning FlashAttention-2 describes, and it is one
place where the "core FlashAttention only" scope of the project bends slightly —
FA-1 as published sequentialises differently. The reason is practical rather
than aspirational: the FA-1 loop order maps poorly onto Triton's programming
model, where the unit of parallelism is a whole tile-processing program.

---

## 4. Causal masking

With a causal mask, query $i$ may attend only to keys $j \le i$. Applied
naively this is a `where` on the scores — correct, but it does the same amount
of work and simply discards half of it.

Because the mask is block-structured, whole tiles can be skipped:

- **Forward** (`hi = (start_m + 1) * BLOCK_M`): query block $m$ never loads key
  blocks strictly above the diagonal.
- **dQ kernel**: same bound.
- **dK/dV kernel** (`lo = start_n * BLOCK_N`): key block $n$ never loads query
  blocks below the diagonal.

Only the diagonal tiles need an element-wise mask; off-diagonal tiles are either
fully kept or never loaded. This is why causal attention is genuinely ~2x
cheaper here, not merely 2x more masked.

The requirement `BLOCK_M == BLOCK_N` in the backward kernels exists so that
`lo` lands on a query-block boundary; with mismatched block sizes it would need
an extra partial-block prologue for no benefit.

---

## 5. Numerical precision choices

| quantity | dtype | why |
|---|---|---|
| $Q, K, V, O$, gradients | fp16 / bf16 | tensor-core inputs; halves HBM traffic |
| $m_i, \ell_i$, `acc`, $dQ/dK/dV$ accumulators | fp32 | accumulate over thousands of terms; fp16 accumulation loses ~3 decimal digits by $N=4096$ |
| $L_i$ (log-sum-exp) | fp32 | the backward pass exponentiates it — error here is amplified by $e^{(\cdot)}$ |
| $P$ before the $PV$ matmul | cast to fp16/bf16 | required to hit the tensor cores; values are in $[0,1]$ so the cast is benign |

An empty row (all keys masked) would divide by $\ell_i = 0$. This can only
happen for padding rows past the end of the sequence, whose results are
discarded by masked stores — but the kernel initialises the running max to a
large finite negative number rather than $-\infty$, so that $(-\infty) -
(-\infty) = \mathrm{NaN}$ never arises in the first place. NaNs are much harder
to trace back to their origin than a slightly odd sentinel value.

---

## References

1. Dao, Fu, Ermon, Rudra, Ré. *FlashAttention: Fast and Memory-Efficient Exact
   Attention with IO-Awareness.* NeurIPS 2022.
2. Dao. *FlashAttention-2: Faster Attention with Better Parallelism and Work
   Partitioning.* 2023.
3. Shah et al. *FlashAttention-3: Fast and Accurate Attention with Asynchrony
   and Low-precision.* 2024.
4. Rabe, Staats. *Self-attention Does Not Need $O(n^2)$ Memory.* 2021.
5. Milakov, Gimelshein. *Online normalizer calculation for softmax.* 2018.
