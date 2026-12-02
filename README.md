# Gaussian Self-Attention at Long Contexts

**Sharp Rates, Score Rank, and Causal Masks**

Niles Yang · Research manuscript · Revised 2 December 2026

The v2 manuscript tests finite-length attention forecasts on Qwen3.5-27B and Qwen3.5-122B-A10B at one million tokens. [Revised manuscript (PDF)](icml2027-v2/paper.pdf) · [LaTeX source and reproduction instructions](icml2027-v2/) · [Supplementary materials](icml2027-v2/supplementary.zip)

The 28 November manuscript and its experiments are documented below. [Earlier English manuscript (PDF)](paper.pdf) · [arXiv source package](arxiv/gaussian-attention-v1.tar.gz) · [中文逐步证明（PDF）](verification-zh.pdf) · [相关文献对照](prior-art.md)

If every query concentrates on a few keys, can averaging the outputs still remove value noise? Two queries that select the same key inherit the same noise. This paper studies how often that happens in a single attention head on a shared context of $n$ independent, fixed-dimensional Gaussian tokens. It covers full attention and causal attention, where each query sees only its own prefix.

## How score rank affects pooling

Let $A_n=H_n B$ be the score matrix, where $B$ is fixed with operator norm one and rank $r$. The scalar values are independent standard Gaussians, independent of all score coordinates. The population output is then zero. For row outputs $Y_i$, the mean individual squared error is $Q_n=\frac{1}{n}\sum_i Y_i^2$ and the squared pooled mean is $P_n=(\frac{1}{n}\sum_i Y_i)^2$.

When $\liminf_{n\to\infty} H_n/\sqrt{2\log n}>0$, Theorem 6 establishes the following sharp orders for both masks.

$$
\mathbb E Q_n=\Theta(1),\qquad
\mathbb E P_n=\Theta\!\left((\log n)^{-(r-1)/2}\right).
$$

At rank one, the pooled error stays of order one. At rank three, it falls as $1/\log n$, even though the individual error stays of order one. The rates also separate below this score scale. For example, at $H_n^2=\log n/\log\log n$ and rank three, the expected individual and pooled errors decay as $(\log n)^{-1+o(1)}$ and $(\log n)^{-3+o(1)}$, respectively. [Theorem statements](growing-results.tex) · [Proofs](growing-proof.tex)

## How long a context resolves a weak score direction

Theorem 10 allows the normalized matrix to vary with length. Write $a_n=\sqrt{2\log n}$ and let its singular values be $1=\sigma_{1,n}\ge\cdots\ge\sigma_{d,n}\ge0$. At $H_n\ge h a_n$ for fixed $h>0$, the expected squared pooled mean is bounded above and below by constant multiples of $\prod_{j=2}^d(1+a_n\sigma_{j,n})^{-1}$. The constants depend only on $d,h$. For Gaussian marks and $d\ge2$, the variance of the average squared row output $Q_n$ vanishes exactly when $a_n\sigma_{2,n}\to\infty$. A second singular value $\varepsilon$ becomes relevant at $\log n\asymp\varepsilon^{-2}$. [Theorems 10 and 11](spectrum-results.tex) · [Proofs](spectrum-proof.tex)

For planar hardmax with $\varepsilon_n a_n\to1$, the limiting full and causal risks are 0.1672 and 0.0934. At 32,768 tokens the corresponding simulations give 0.1874 and 0.1070, with Monte Carlo standard errors 0.0043 and 0.0041. All rows share a single set of tokens. [Crossover figure](spectrum-crossover.pdf) · [Finite-context estimates](spectrum-study.csv)

## Fixed strength and the hardmax limit

- At fixed score norm $H$, the sharp worst-case exponent for the expected absolute error of a pooled 1-Lipschitz statistic is $\min\{1/2,1/(1+H^2)\}$. For every $H$, a two-coordinate head attains it (Theorem 1).
- In rank-one hardmax with independent Gaussian values, the full-attention pooled mean converges to a Gaussian with variance $1/2$. Under causal attention, successive prefix records give a Gaussian variance mixture with unconditional variance $1/4$ (Theorem 8).

## A fixed-budget test on Qwen2.5-0.5B

Section 4 applies the column weights to the precision of a stored value vector. On all 5,153 English LAMBADA examples, a 2/4-bit allocation answers 2,674 final words correctly, compared with 2,571 for a 2-bit/BF16 allocation, 2,682 for BF16, and 2,697 for uniform 4-bit. With the 2/4-bit counts and reconstruction errors held fixed, averaging squared attention over historical queries answers 2,683 correctly. Pooling queries before squaring gives a paired difference of −0.17 percentage points (95% interval −0.60 to +0.27). [Experiment and controls](experiments/value-cache/README.md)

For eight 16,384-token prefixes on H100, packed prefix KV tensors occupy 969 MiB versus 1,536 MiB in BF16. With the same split-attention implementation, whole-device usage during decode falls from 4,307 to 3,989 MiB and step time rises from 3.324 to 3.572 ms. The underlying squared-weight, rate-allocation and packed-decoding ideas have precedents in QAQ, RDKV and ReadKV. The supplement documents which controls reproduce individual scoring principles. [Prior work and public versions](prior-art.md) · [Timing records](experiments/value-cache/packed-speed.json)

## 中文导读

中文稿第 8 节给出打分强度随上下文增长时的定理。核验秩指数可从第 9.1–9.2 节读起。上界通过两个查询方向的夹角估计它们分给同一键的权重，下界通过统计能承载这些权重的极值键数得到。第 11 节计算独立值模型的因果极限，第 12 节改用键的投影本身作值，两种情况下的池化误差有不同的尺度。[中文证明稿](verification-zh.pdf) · [第 8–12 节源码](growing-zh.typ)

第 13 节给出两种查询聚合规则的推导、按字节计算的预算、逐题配对的对照结果和实际显存及耗时。[中文实验章节](value-cache-zh.typ) · [逐题结果](experiments/value-cache/matched-lambada-greedy.json)

第 14 节从球面帽的概率和极值键的计数推导对奇异谱统一的上下界，再用两个不同长度的前缀推导二维临界曲线。[中文逐步证明](spectrum-zh.typ)

## Reproduce the calculations

From the repository root, use Python 3 with NumPy and SciPy. Matplotlib generates the figures.

~~~bash
python -m pip install numpy scipy matplotlib
python check_rates.py
python check_growing.py
python check_spectrum.py
~~~

The first script numerically minimizes four fixed-strength rate functions at 79 strengths. The second checks finite rank-one hardmax risks by enumerating all key orders through $n=8$, and independently evaluates the record moments and Gaussian integrals used in the proofs. The third checks the crossover integral against direct simulation of the limiting Poisson points for two prefix ratios, and checks the finite-context algorithm against dense attention.

To regenerate the three figures, print the finite-temperature estimates for Table 1, and write the finite-context crossover measurements, run

~~~bash
python check_rates.py --plot phase-diagram.pdf
python check_growing.py --softmax --plot growing-horizon.pdf
python check_spectrum.py --plot spectrum-crossover.pdf --table spectrum-study.csv
~~~

## Build the manuscripts

The English source uses pdfLaTeX. The Chinese proof uses Typst with Libertinus Serif and Noto Sans SC. The figure PDFs are included in the repository.

~~~bash
pdflatex -halt-on-error paper.tex
pdflatex -halt-on-error paper.tex
typst compile --pdf-standard 2.0 verification-zh.typ
~~~

OpenAI Codex assisted the author with mathematical derivations, drafting, literature searches, figures, computational checks and cache experiments. The English manuscript includes the full AI disclosure.
