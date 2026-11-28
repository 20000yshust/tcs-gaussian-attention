# 高斯注意力上下文收敛率的文献核查

核查日期为 2026 年 11 月 28 日。研究对象为固定维数、同一上下文内 i.i.d. 高斯 token 的 softmax 自注意力。固定白化打分矩阵时，求单 token、池化 Lipschitz 统计量与池化均值的上下界。允许 \(A_n=H_nB\) 随长度变化时，求共享键条件下的两查询重叠、误差对固定打分秩的依赖，以及全注意力与因果注意力的极限分布。比较文献时区分分数与值是否共用坐标、维数是否增长、观测量及收敛方式。

## 明确的公开问题

Bohbot、Letrouit、Peyré 和 Vialard 的 ICML 2026 论文第 7 节将高斯输入下的紧性列为开放问题。正式稿第 6 页的**定理 5.1** 对给定 Lipschitz 池化统计量给出高概率上界，通用次高斯指数为 \(1/[2(1+32H^2)]\)。命题 D.5 针对高斯线性均值给出 \(1/[2(1+H^2)]\) 的上界指数。本稿证明，对固定 \(A,V\)，\(\sup_h\mathbb E L_n(h)\le n^{-\min(1/2,1/(1+H^2))+o(1)}\)；每个 \(H\) 有具体的头和固定 \(h\) 同时在期望与概率指数意义下达到。论文第 7 页的**命题 5.3** 求了一维全注意力硬最大值的常数，值使用键坐标本身。单位方差时其池化均值平方的渐近值为 \(\pi^2/(24\log n)\)。本稿在该模型另求得因果常数 \(1/(4\log n)\)。[ICML 正式稿](https://proceedings.mlr.press/v306/bohbot26a.html) · [作者预印本](https://arxiv.org/abs/2512.10656v3)

## 最接近的工作

| 文献 | 已证明的内容和量词 |
|---|---|
| Boursier 与 Boyer，ICML 2026 | 给出高斯总体 softmax 的线性表达式，命题 3.1 对独立查询给出次高斯均方上界，命题 3.4 研究梯度，定理 5.2 研究上下文线性回归。本文沿用总体表达式，补出单 token 的精确期望均方指数，并处理同一上下文、临界对数因子和池化观测量。 [原文](https://arxiv.org/abs/2512.11784) |
| Cole、Nelsen 与 Furuya，2026 | 研究次高斯测度上的多层稳定性和 Wasserstein 距离，包括经验输入测度。其结论以分布类上的 Hölder 连续性和 Wasserstein 经验误差给出上界。这里要求固定高斯和固定头，求对单头池化误差与均方误差同时成立的匹配指数。 [原文](https://arxiv.org/abs/2610.07717) |
| Chen、Lin、Liu 与 Rigollet，2026 | 上下文流的传播混沌。假设 A1 要求上下文分布紧支撑，假设 B 下得到参数型 \(n^{-1/2}\) 界。高斯范数尾部与可主导 softmax 的离群键是本稿两个相变的来源。 [原文](https://arxiv.org/abs/2605.16747) |
| Jerschow，2026 年 11 月版 | 研究维数与 token 数成比例、查询和键独立时的注意力矩阵谱边缘。其观测量是去除 Perron 方向后的前若干奇异值。 [原文](https://arxiv.org/abs/2609.23949v4) |
| Cohen，2026 年 11 月版 | 给定确定性键值表，构造同时服务查询球内任意查询的压缩子集。本文的期望和典型指数针对从固定高斯分布独立取得的上下文。 [原文](https://arxiv.org/abs/2609.06327v3) |
| Park，2026 年 10 月版 | 用分层随机能量模型求带相关干扰项的植入检索阈值，维数和干扰项规模一同增长。 [原文](https://arxiv.org/abs/2610.34682v2) |
| Hayase 与 Karakida，2026 | 以单行最大 logit 附近的间隙计数确定逆温度尺度，覆盖若干增长规律。本文在高斯模型采用已知的单行尺度 \(\sqrt{2\log n}\)，要计算的量还涉及不同查询共享同一键的概率。[原文](https://arxiv.org/abs/2605.12697) |
| Giorlandino 与 Goldt，ICLR 2026 | 第 3.2 节结果 1、式 (12) 给出增长宽度和长度极限下的行权重平方和 \((1-\beta_c/\beta)_+\)，用于分析初始化时的信号传播。本稿在固定秩对随机查询半径再积分，另外给出行风险集中成立的秩条件和两查询的池化率。[原文](https://arxiv.org/abs/2505.24333) |
| Calka 与 Yukich；Dombry、Ribatet 与 Stoev；Andoni 等 | 分别研究高斯凸包的面与边界尺度、多个极值取自同一观测的概率、以及固定夹角的带符号极值坐标哈希碰撞指数。本稿沿用这些几何与极值背景，证明温度有限、各前缀长度不同、冻结查询可能稀少时的池化匹配上界与下界。[高斯凸包](https://arxiv.org/abs/1403.1010) · [极值同源](https://arxiv.org/abs/1503.05748) · [角度哈希，定理 1](https://arxiv.org/abs/1509.02897) |

Mroueh、Rennie 与 Goel 的随机 Maxout 特征论文把两个固定方向的高斯投影选中同一极大键的概率明确写成局部性核。对本稿而言，这是全注意力硬最大值情形下的两查询碰撞对象。有新内容的部分在于对随机半径与方向积分、温度仍有限时的匹配尺度、共享样本以及因果前缀。[Random Maxout Features，定理 1 及第 2.1 节](https://arxiv.org/abs/1506.03705)

固定查询的高斯配分函数、极值统计和重要性采样截断已有概率论基础。英文稿附录 A 和中文稿第 2 节给出所需估计的独立证明。新计算是对高斯查询分布再优化，处理同一上下文的查询自身项，以及对两个查询共享同一离群键的事件求精确指数。相同的指数在因果掩码下的证明利用变长前缀。优先权范围应具体表述到这些结论。[高斯 REM 的配分函数涨落](https://arxiv.org/abs/cond-mat/0007175) · [重要性采样的样本量](https://arxiv.org/abs/1511.01437) · [随机能量模型中参与比的有限尺度修正](https://arxiv.org/abs/1410.1432v2)

## 检索证据

通过 ICML 正式页定位全文，并复核同一论文的 arXiv v3。OpenAlex 的前向引文索引返回 11 项，包括两篇 ICML 论文、上下文流、关于高斯混合和测度变换的工作、以及 coreset。对可能重叠的成果逐项核对正文。上表列出最接近的量词和观测量。[OpenAlex 前向引文](https://api.openalex.org/works?filter=cites%3AW4417296668)

补查了 arXiv 对 attention horizon、token sample complexity、Gaussian softmax attention、random energy model、lognormal weights、participation ratio 等词的组合，还查了 DataCite 与 Crossref 的题名和摘要。DataCite 的精确组合「Gaussian softmax attention 或 token sample complexity 或 attention horizon 或 pooled attention」与「sharp、tight、phase transition、context-length 或 error exponent」联合查询无命中。较宽查询找到以上论文及方向相关工作。可取得的公开材料中，未查到同一最优 pooled Lipschitz 指数、一般非零值映射的单 token 临界对数阶或因果掩码下的四个匹配指数。检索结论限于可取得的公开记录，不能确证未公开结果或所有未索引文献的状态。

变强度部分补查了 arXiv、Crossref 和 DataCite 上与 length-dependent inverse temperature、shared keys、softmax participation ratio、Gaussian polytopes、extremal concurrence、rank-one hardmax 及 causal pooling 有关的公开记录。针对标题或摘要含 attention、hardmax 或 hard-max，以及 causal、Gaussian 或 extreme value 的组合检索，返回了上述 Bohbot 等论文。已核对的公开文献中，未定位到同一条件下 \(a_n^{-(r-1)}\exp[-(2+o(1))\log n/H_n^2]\) 的交叉尺度公式、因果独立值的方差混合律或同坐标因果硬最大值的 \(1/4\) 对数常数。单行冻结尺度、行参与比、高斯凸包的极值点数阶、全注意力同坐标常数均有在先文献。此次检索不能排除尚未索引或采用不同术语表述的相同定理。

## 本次修订的公开记录与应用核查

### 公开版本记录

2026 年 11 月 28 日本次修订前，可匿名读取的 GitHub 仓库是公开仓库，默认分支为 main。提交 3e4d6e2 已含英文理论稿、中文证明、图及数值核验脚本。提交 91509c8 增加 README，同一快照的文件树仍只有理论稿及其材料。两次提交日期均为 2026 年 11 月 28 日。这些可核对的公开版本证明理论稿已经对外可见。此次新增的 Qwen 缓存实验、LAMBADA 逐题结果和 H100 计时不在这两个版本内。[首次理论稿提交](https://github.com/20000yshust/tcs-gaussian-attention/commit/3e4d6e2fd1d26bf2c15566e327dd6b4b7db7a34b) · [修订前公开文件树](https://github.com/20000yshust/tcs-gaussian-attention/tree/91509c8dbc239ddb2f8fcc3ddfa2577dc40624c3)

以完整英文题名核查 arXiv、OpenAlex 和 DataCite，并查看 Crossref 题名检索返回的候选条目，未找到这篇署名稿的同题索引记录。GitHub 的可见提交与会议录、期刊论文、arXiv 登记是不同的公开记录。对理论部分还重查了 Bohbot 等的正式稿及 OpenAlex 的前向引用。已核对材料中未找到在本文相同假设下同时给出固定强度匹配指数、变强度共享列秩律及因果极限的独立论文。这是有范围的检索结果。[Bohbot 等，ICML 2026](https://proceedings.mlr.press/v306/bohbot26a.html) · [前向引用索引](https://api.openalex.org/works?filter=cites%3AW4417296668)

### V 缓存实验的在先工作

| 已公开工作 | 与本实验直接重合之处 | 能在本文检验的差别 |
|---|---|---|
| MiKV、ZipCache、KIVI，2024 | 按重要性在词元间分配不同精度、用注意力识别重要词元，以及按词元低比特量化 V 均已有实现。 | 本文对相同 2/4 位数直方图中的排序规则做受控比较。 [MiKV](https://arxiv.org/abs/2402.18096) · [ZipCache](https://arxiv.org/abs/2405.14256) · [KIVI，ICML 正式稿](https://proceedings.mlr.press/v235/liu24bz.html) |
| QAQ，2024 年 3 月 7 日预印本 | 第 4.1 节在给定单次查询、独立值量化误差的条件下，写出各位置的方差贡献等于注意力平方乘以误差方差。 | 本文先对同一查询头的多个因果查询取均值。单次查询时，平方加权的恒等式已有先例。 [QAQ v1](https://arxiv.org/abs/2403.04643v1) |
| HeadQ，2026 年 5 月 5 日预印本，5 月 19 日由作者撤回 | 初稿第 3.2 节式 (12)–(13) 与附录 A 命题 2 在固定查询下展开 V 输出误差，给出平方注意力乘以词元残差能量的对角项。 | 该版本记录了这一公式的公开时间。本文的同配额对照还比较了先按时间平均与先平方这两种评分方式。 [HeadQ 初稿](https://arxiv.org/abs/2605.03562v1) · [撤回记录](https://arxiv.org/abs/2605.03562v3) |
| RDKV，2026 年 5 月 8 日预印本 | 式 (2) 用累计注意力给每个 V 词元加权，式 (6) 用经验失真表在预算下选位数。第 3.3 节按位宽分段，保留新词元尾部，在内核内解码。 | 本文维持 BF16 键与固定的 2/4 配额。加入“历史注意力乘实际均方根误差下降量”的排序对照，RDKV 还联合处理键的精度和词元淘汰。 [RDKV](https://arxiv.org/abs/2605.08317) |
| RateQuant，2026 年预印本 | 第 3.3 节按敏感度乘以升位后的失真下降量分配比特。 | 该文的分配单位为头，本文在单个物理头内对具体 V 词元评分。 [RateQuant v2](https://arxiv.org/abs/2605.06675v2) |
| ReadKV，2026 年 10 月 8 日预印本 | 式 (3) 对共享物理头的各查询头求当前注意力的平方和。第 3.3 节按该权重乘以校准失真的边际下降量分配读取深度。它已经公开了“平方加权＋边际收益＋共享头”的组合。 | ReadKV 逐次决定渐进码的读取位数。本文在预填充后固定存储位数，测每个实际 V 的 2/4 位重构误差，并比较先平均再平方与先平方再平均。这里报告的是历史窗口上的受控规则，不代表完整 ReadKV 系统的性能。 [ReadKV](https://arxiv.org/abs/2610.11245) |
| 注意力加权 V 投影、注意力感知变换编码和服务基准，2026 | 已有研究用固定权重的输出误差作共享头校准、分解注意力失真，或联合测任务质量和系统成本。 | 本文额外报告在相同分块注意力实现内只改变存储精度的对照，以及预填充、解码和整卡显存的区别。 [Salfati](https://arxiv.org/abs/2604.11501v2) · [Attention-Aware Transform Coding](https://arxiv.org/abs/2608.14191) · [Agrawal 和 Mayer](https://arxiv.org/abs/2607.05399) |

补查使用了 arXiv 题名与摘要、OpenAlex、DataCite、Crossref，检索词覆盖 KV cache、value cache、mixed precision、attention-weighted、squared attention、marginal distortion、rate-distortion、pooled attention、Qwen2.5-0.5B 与 LAMBADA，并对上列最接近的原文逐式核查。查阅的材料中没有定位到与本文完全相同的历史池化排序、字节配额和整组逐题及同内核测量。既有工作足以排除对混合精度、按注意力平方分配精度、按失真收益分配或打包解码的一般性首创主张。不同术语、尚未索引或未公开的成果仍可能重合。

同档位的新对照也改变了贡献表述。LAMBADA 全部 5,153 题上，池化分数比 2-bit＋少量 BF16 多答对 103 题，但比“逐查询平方 × 同一个实测失真收益”少答对 9 题，逐题配对差为 −0.17 个百分点（95% 区间 −0.60 至 +0.27）。这组证据支持固定预算的配置改进，对池化排序本身优于强对照没有给出明确结果。[英文稿应用章节](value-cache-study.tex) · [保存的逐题比较](experiments/value-cache/matched-lambada-greedy.json)

### 弱奇异方向与二维临界曲线

Hüsler 和 Reiss 于 1989 年证明了两列接近共线的高斯样本最大值的联合极限，相关系数偏离一的临界量级为 $1/\log n$。Dombry、Ribatet 和 Stoev 的例 6、式 (23) 给出了 Brown–Resnick 模型的二元极值同源概率，即本文条件核在两个键表等长时的 $K_s(1)$。随机 Maxout 的局部性核也已把两个固定方向取到同一个高斯键写成概率。[Hüsler–Reiss](https://doi.org/10.1016/0167-7152(89)90106-5) · [Dombry 等，例 6](https://arxiv.org/abs/1503.05748) · [Random Maxout Features](https://arxiv.org/abs/1506.03705)

本次修订处理随上下文变化的整组奇异值，让共享同一组键的 softmax 池化误差的上下界同时保留 $\prod_{j=2}^{d}(1+\sqrt{2\log n}\,\sigma_{j,n})^{-1}$，常数不依赖最小奇异值。二维硬最大值曲线对随机查询的柯西斜率差积分。因果情形还要对嵌套前缀比 $q$ 积分，条件核含来自额外键的 $q^{-1}-1$ 项。补查的 OpenAlex 与 Crossref 结果及上述原文中未定位到相同假设下的谱一致软权重定理。经典的近共线尺度和等长前缀同源核均已在正文明确归属。[定理陈述](spectrum-results.tex) · [完整推导](spectrum-proof.tex)

### 复核入口

- 英文研究稿为 [paper.pdf](paper.pdf)，中文证明为 [verification-zh.pdf](verification-zh.pdf)。
- 运行 <code>python check_spectrum.py --table spectrum-study.csv --plot spectrum-crossover.pdf</code> 复现二维近秩一的积分、有限样本结果与图。中文第 14 节给出奇异值乘积和临界函数的逐步证明。
- 运行 <code>python check_rates.py</code> 数值复算四个变分公式，需 NumPy 和 SciPy。<code>python check_rates.py --plot phase-diagram.pdf</code> 可用 Matplotlib 生成论文图。变分公式的全参数证明见两个稿件的解析推导。
- 运行 <code>python check_growing.py</code> 复算全部 \(n\le8\) 的有限样本秩一硬最大值风险、记录递推矩、Stein 等式、角度和径向积分，以及同坐标极值常数。<code>python check_growing.py --plot growing-horizon.pdf</code> 重现第二张图，使用固定随机种子，每个长度抽 80 组上下文。模拟中各行共享键，并按权重解析平均独立值；每个点的误差线为 1.96 个 Monte Carlo 标准误。 <code>python check_growing.py --softmax</code> 重现英文表 1 的有限温度模拟，并列出长度 256 与 1024 的值。这里使用同一 token 的打分坐标同时生成键和查询，每个长度与秩取 64 个上下文。
- 在本目录用 pdfLaTeX 连编两次 <code>paper.tex</code>。变强度定理从 <code>growing-results.tex</code> 读起，证明从 <code>growing-proof.tex</code> 读起。中文用 <code>typst compile --pdf-standard 2.0 verification-zh.typ</code> 编译，所用字体为 Libertinus Serif 和 Noto Sans SC。第 8–12 节在 <code>growing-zh.typ</code>，第 13 节在 <code>value-cache-zh.typ</code>，第 14 节在 <code>spectrum-zh.typ</code>。两份文稿均署名 Niles Yang。
