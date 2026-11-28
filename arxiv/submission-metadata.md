# arXiv 投稿信息

上传 `gaussian-attention-v1.tar.gz`，主文件选 `paper.tex`，编译器选 `pdfLaTeX`。用同目录的 `gaussian-attention-v1.pdf` 核对网站生成的预览。[arXiv 投稿入口](https://arxiv.org/submit)

## Title

```text
Gaussian Self-Attention at Long Contexts: Sharp Rates, Score Rank, and Causal Masks
```

## Authors

```text
Niles Yang
```

## Abstract

```text
Can averaging softmax rows remove value noise when each row concentrates on a few keys? We study one head on a shared context of $n$ independent Gaussian tokens in fixed dimension. At fixed score norm $H$, the sharp worst-case exponent for the expected absolute error of a pooled 1-Lipschitz statistic is $\min\{1/2,1/(1+H^2)\}$ for full and causal attention. A two-coordinate head attains it for each $H$, addressing the Gaussian sharpness question of Bohbot et al. (ICML 2026). Let $a_n=\sqrt{2\log n}$ and write the score matrix as $H_nB_n$, where $B_n$ has singular values $1=\sigma_{1,n}\ge\cdots\ge\sigma_{d,n}$. For i.i.d. centered unit-variance values independent of the scores, the expected squared pooled mean equals the probability that two rows sampled uniformly with replacement independently draw the same key from their weights. For either mask and $H_n\ge h a_n$ with fixed $h>0$, this risk has order $\prod_{j=2}^d(1+a_n\sigma_{j,n})^{-1}$ uniformly in the spectrum. For $d\ge2$ it then vanishes exactly when $a_n\sigma_{2,n}\to\infty$. When $H_n\to\infty$ and $H_n=o(a_n)$, the risk acquires a further factor $\exp[-(2+o(1))\log n/H_n^2]$. In planar hardmax attention a weak second direction yields distinct full and causal crossover curves with rank-one endpoints $1/2$ and $1/4$. On Qwen2.5-0.5B, a 2/4-bit value cache gains 2.00 percentage points in LAMBADA accuracy over a 2-bit/BF16 allocation. With bit counts and candidate reconstruction errors fixed, pooling before squaring changes accuracy by $-0.17$ points relative to averaging squared weights (95% paired interval $[-0.60,0.27]$). With eight 16,384-token prefixes on an H100, the 2/4-bit cache reduces prefix KV storage by 36.9% and steady device memory by 7.4% while increasing decode time per step by 7.5% relative to BF16 in the same implementation.
```

## Comments

```text
27 pages, 3 figures, 3 tables. Code, experimental data, and a Chinese companion with detailed proofs are available at https://github.com/20000yshust/tcs-gaussian-attention/tree/a0dafcfa5b65a953ea3c97d29cdc1d3f85c15c35
```

## 分类与许可

- 建议主分类选 `cs.LG`（Machine Learning）。论文研究长上下文自注意力，并在训练好的语言模型上检验值缓存分配。
- 可选交叉分类为 `math.PR`（Probability）。概率论内容包括高斯极值、前缀记录过程和两个查询命中同一极值的概率。
- 本次首发的 Journal reference、DOI 和 Report number 字段留空。分发许可由作者在提交页面选择。

[arXiv 分类说明](https://arxiv.org/category_taxonomy) · [标题和摘要格式](https://info.arxiv.org/help/prep.html) · [分发许可说明](https://info.arxiv.org/help/license/index.html)
