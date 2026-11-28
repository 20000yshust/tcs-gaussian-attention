# Gaussian Self-Attention at Long Contexts

**Sharp Rates, Score Rank, and Causal Masks**

Niles Yang · Research manuscript · 28 November 2026

[English manuscript (PDF)](paper.pdf) · [中文逐步证明（PDF）](verification-zh.pdf) · [相关文献对照](prior-art.md)

If every query concentrates on a few keys, can averaging the outputs still remove value noise? Two queries that select the same key inherit the same noise. This paper studies how often that happens in a single attention head on a shared context of $n$ independent, fixed-dimensional Gaussian tokens. It covers full attention and causal attention, where each query sees only its own prefix.

## How score rank affects pooling

Let $A_n=H_n B$ be the score matrix, where $B$ is fixed with operator norm one and rank $r$. The scalar values are independent standard Gaussians, independent of all score coordinates. The population output is then zero. For row outputs $Y_i$, the mean individual squared error is $Q_n=\frac{1}{n}\sum_i Y_i^2$ and the squared pooled mean is $P_n=(\frac{1}{n}\sum_i Y_i)^2$.

When $\liminf_{n\to\infty} H_n/\sqrt{2\log n}>0$, Theorem 6 establishes the following sharp orders for both masks.

$$
\mathbb E Q_n=\Theta(1),\qquad
\mathbb E P_n=\Theta\!\left((\log n)^{-(r-1)/2}\right).
$$

At rank one, the pooled error stays of order one. At rank three, it falls as $1/\log n$, even though the individual error stays of order one. The rates also separate below this score scale. For example, at $H_n^2=\log n/\log\log n$ and rank three, the expected individual and pooled errors decay as $(\log n)^{-1+o(1)}$ and $(\log n)^{-3+o(1)}$, respectively. [Theorem statements](growing-results.tex) · [Proofs](growing-proof.tex)

## Fixed strength and the hardmax limit

- At fixed score norm $H$, the sharp worst-case exponent for the expected absolute error of a pooled 1-Lipschitz statistic is $\min\{1/2,1/(1+H^2)\}$. For every $H$, a two-coordinate head attains it (Theorem 1).
- In rank-one hardmax with independent Gaussian values, the full-attention pooled mean converges to a Gaussian with variance $1/2$. Under causal attention, successive prefix records give a Gaussian variance mixture with unconditional variance $1/4$ (Theorem 8).

## 中文导读

中文稿第 8 节给出打分强度随上下文增长时的定理。核验秩指数可从第 9.1–9.2 节读起。上界通过两个查询方向的夹角估计它们分给同一键的权重，下界通过统计能承载这些权重的极值键数得到。第 11 节计算独立值模型的因果极限，第 12 节改用键的投影本身作值，两种情况下的池化误差有不同的尺度。[中文证明稿](verification-zh.pdf) · [第 8–12 节源码](growing-zh.typ)

## Reproduce the calculations

From the repository root, use Python 3 with NumPy and SciPy. Matplotlib generates the figures.

~~~bash
python -m pip install numpy scipy matplotlib
python check_rates.py
python check_growing.py
~~~

The first script numerically minimizes four fixed-strength rate functions at 79 strengths. The second checks finite rank-one hardmax risks by enumerating all key orders through $n=8$, and independently evaluates the record moments and Gaussian integrals used in the proofs.

To regenerate Figures 1 and 2 and print the finite-temperature estimates for Table 1, run

~~~bash
python check_rates.py --plot phase-diagram.pdf
python check_growing.py --softmax --plot growing-horizon.pdf
~~~

## Build the manuscripts

The English source uses pdfLaTeX. The Chinese proof uses Typst with Libertinus Serif and Noto Sans SC. The figure PDFs are included in the repository.

~~~bash
pdflatex -halt-on-error paper.tex
pdflatex -halt-on-error paper.tex
typst compile verification-zh.typ
~~~

OpenAI Codex assisted the author with mathematical derivations, drafting, literature searches, figures, and computational checks. The English manuscript includes the full AI disclosure.
