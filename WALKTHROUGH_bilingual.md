# Project walkthrough / 项目全流程说明
### NHANES 2011–2018 extension of an explainable vascular-depression ML pipeline
### 可解释血管性抑郁机器学习流程在 NHANES 2011–2018 上的方法学扩展

---

## 0. Starting point / 出发点

**EN.** The source project is Zhang et al., *BMC Medicine* 2025;23:448 — an explainable machine-learning
model for vascular depression (VaDep) in older adults. They enrolled 602 participants in Wuhan
(236 VaDep, 366 controls), externally validated on 171 more, compared six tree-ensemble algorithms,
used SHAP to reduce the winning LightGBM model to eight features, and reported AUROC 0.937
internally and 0.896 externally. The eight features were white-matter-hyperintensity score, age,
VEGF, IL-6, BDNF, TNF-α, lacune count and serotonin.

**中文.** 源项目是 Zhang 等人发表于 *BMC Medicine* 2025;23:448 的研究——一个针对老年人血管性抑郁
（VaDep）的可解释机器学习模型。该研究在武汉纳入 602 名受试者（236 例 VaDep、366 例对照），另用
171 例进行外部验证，比较了六种树集成算法，并用 SHAP 将最优的 LightGBM 模型压缩到 8 个特征，内部
验证 AUROC 为 0.937、外部验证为 0.896。这 8 个特征是：脑白质高信号评分、年龄、VEGF、IL-6、BDNF、
TNF-α、腔隙性梗死灶数目和 5-羟色胺。

**The question this extension asks / 本次扩展要回答的问题.** What survives when the same pipeline is
moved to a nationally representative population where neither neuroimaging nor those serum
biomarkers exist, and where the disorder is rare rather than artificially enriched?
把同一套流程搬到一个具有全国代表性的人群中——既没有神经影像，也没有那些血清标志物，而且疾病
是低患病率而非人为富集——还能剩下什么？

---

## 1. Data assembly / 数据构建

**EN.** Twenty-one NHANES component families were downloaded across four cycles (2011–2012 "G" through
2017–2018 "J") from CDC/NCHS: demographics, PHQ-9, blood pressure, medical conditions, kidney,
smoking, alcohol, activity, sleep, body measures, lipids, HbA1c, biochemistry, complete blood count,
hs-CRP, urine albumin-creatinine, and the cognitive battery. Two components proved cycle-restricted:
hs-CRP exists only in 2015–2018, and the cognitive tests only in 2011–2014.

**中文.** 从 CDC/NCHS 下载了 4 个周期（2011–2012 "G" 至 2017–2018 "J"）共 21 类 NHANES 组件文件：
人口学、PHQ-9、血压、疾病史、肾脏、吸烟、饮酒、体力活动、睡眠、人体测量、血脂、糖化血红蛋白、
生化、血常规、超敏 CRP、尿白蛋白肌酐比，以及认知测验。其中两类只在部分周期存在：超敏 CRP 仅见于
2015–2018，认知测验仅见于 2011–2014。

---

## 2. Rebuilding the phenotype without MRI / 在没有 MRI 的情况下重建表型

**EN.** The original case definition needs MRI (Fazekas white-matter-hyperintensity grade, lacune
count). NHANES has no neuroimaging, so vascular burden was reconstructed from six clinical
components: stroke; cardiac disease (heart failure, coronary disease, angina, MI); hypertension
(diagnosis, medication, or measured ≥140/90); diabetes (diagnosis, insulin, or HbA1c ≥ 6.5%);
chronic kidney disease (CKD-EPI 2021 eGFR < 60, ACR ≥ 30, or self-report); and dyslipidaemia.
Participants carrying **≥ 2** components form the analytic stratum; cases are PHQ-9 ≥ 10 within it,
contrasted against non-depressed participants of comparable vascular burden.

**中文.** 原研究的病例定义依赖 MRI（Fazekas 白质高信号分级、腔隙灶计数）。NHANES 没有神经影像，
因此血管负荷由六个临床成分重建：卒中；心脏疾病（心衰、冠心病、心绞痛、心梗）；高血压（诊断、
用药或实测 ≥140/90）；糖尿病（诊断、胰岛素或 HbA1c ≥ 6.5%）；慢性肾病（CKD-EPI 2021 eGFR < 60、
ACR ≥ 30 或自报）；血脂异常。携带 **≥ 2** 个成分者构成分析层；该层内 PHQ-9 ≥ 10 者为病例，与血管
负荷相当但无抑郁者作对照。

| | Original / 原研究 | This extension / 本扩展 |
|---|---|---|
| Design / 设计 | Hospital case-control / 医院病例对照 | Household survey, weighted / 入户调查，加权 |
| n | 602 | 4,725 |
| Case prevalence / 病例比例 | 39% | 8.8% (weighted / 加权) |

**EN.** The prevalence gap is the point, not a flaw: a model trained where 39% of people are cases
says little about a clinic where 9% are.
**中文.** 患病率的差距本身就是研究对象，而不是缺陷：在 39% 为病例的样本中训练出的模型，对 9%
患病率的真实场景参考价值有限。

---

## 3. Preprocessing, following the original / 按原文流程预处理

**EN.** Questionnaire skip patterns were resolved first (a missing "on BP medication" for someone
without hypertension is a structural zero, not missing data). Then the original's rules: drop
features with > 20% missingness, median/mode imputation, one-hot encoding, and a VIF > 10
collinearity screen. Nine variables were dropped for missingness — the cognitive battery, hs-CRP and
the fasting lipids, all cycle- or subsample-restricted. The VIF screen removed systolic blood
pressure (the exact sum of the retained diastolic and pulse-pressure terms), the systemic
immune-inflammation index, and the hypertension diagnosis flag. **55 features** remained.

**中文.** 先处理问卷跳转逻辑（无高血压者"是否服降压药"的缺失是结构性零值，而非缺失数据）。随后
执行原文规则：剔除缺失率 > 20% 的变量、中位数/众数填补、独热编码、VIF > 10 的共线性筛查。因缺失
剔除 9 个变量——认知测验、超敏 CRP 与空腹血脂，均受周期或亚样本限制。VIF 筛查移除了收缩压（它正好
等于保留的舒张压与脉压之和）、系统免疫炎症指数和高血压诊断标志。最终保留 **55 个特征**。

---

## 4. Six algorithms under nested cross-validation / 六种算法与嵌套交叉验证

**EN.** XGBoost, LightGBM, Random Forest, Extra Trees, AdaBoost and Bagging were fitted under nested
5 × 3 cross-validation — an upgrade on the original's single 80/20 split with grid search, which
leaves selection optimism in the reported numbers. Performance was estimated with survey weights and
confidence intervals from a bootstrap that resamples primary sampling units within strata.

**中文.** 使用 XGBoost、LightGBM、随机森林、极端随机树、AdaBoost 和 Bagging，在 5 × 3 嵌套交叉验证
下拟合——相较原文"单次 80/20 划分 + 网格搜索"是一处改进，后者会把模型选择带来的乐观偏倚留在所报
指标中。性能估计使用抽样权重，置信区间来自在层内对初级抽样单元重抽样的自助法。

| Model / 模型 | Weighted AUROC / 加权 AUROC | 95% CI |
|---|---|---|
| XGBoost | **0.772** | 0.752–0.795 |
| LightGBM | 0.769 | 0.747–0.792 |
| Bagging | 0.766 | 0.742–0.788 |
| AdaBoost | 0.743 | 0.719–0.767 |
| Extra Trees | 0.703 | 0.683–0.724 |
| Random Forest | 0.679 | 0.654–0.704 |

**EN.** XGBoost and LightGBM are statistically indistinguishable (DeLong p = 0.55). Discrimination is
roughly 0.17 AUROC below the original's internal estimate.
**中文.** XGBoost 与 LightGBM 在统计上无法区分（DeLong p = 0.55）。判别能力比原文内部验证低约 0.17。

---

## 5. SHAP and the eight-feature model / SHAP 与 8 特征模型

**EN.** SHAP ranking followed by sequential forward selection reached a plateau at **eight features**
(weighted AUROC 0.775), matching all 55 (0.769) — the same compression the original reported. But the
features are different in kind: sleep complaint, income-to-poverty ratio, sleep duration, vascular
burden count, age, two education levels, marital status. Vascular burden enters at rank 4; **no
laboratory analyte enters the top eight.**

**中文.** SHAP 排序加序贯前向选择在 **8 个特征** 处达到平台（加权 AUROC 0.775），与全部 55 个特征
（0.769）相当——与原文报告的压缩程度一致。但特征的性质完全不同：睡眠主诉、收入贫困比、睡眠时长、
血管负荷计数、年龄、两个教育水平、婚姻状况。血管负荷排在第 4 位；**前 8 名中没有任何实验室指标。**

---

## 6. Transport, calibration, net benefit / 迁移、校准与净获益

**EN.** Trained on 2011–2014 and applied to the held-out 2015–2018 cycles, XGBoost scored 0.763
against 0.759 internally — a drop of −0.003, where the original lost 0.041 moving to its external
cohort. Calibration slope was 0.98–1.29 with intercept near zero and needed no correction; isotonic
recalibration actually degraded it. Decision-curve analysis gives net benefit above screen-everyone
from a 4% threshold probability and above screen-no-one up to 42%.

**中文.** 在 2011–2014 上训练、应用于留出的 2015–2018 周期，XGBoost 得 0.763，而内部为 0.759——下降
−0.003；原文迁移到外部队列时下降 0.041。校准斜率 0.98–1.29、截距接近零，无需校正；等渗回归再校准
反而使其变差。决策曲线分析显示：阈概率 4% 以上优于"全部筛查"，42% 以下优于"不筛查"。

---

## 7. The ablation — the central result / 消融分析：核心结果

**EN.** Features were added in nested blocks:

| Block added / 加入的模块 | Cumulative AUROC / 累积 AUROC | Increment / 增量 |
|---|---|---|
| Demographic (17) / 人口学 | 0.704 | — |
| + Lifestyle (7) / 生活方式 | 0.781 | **+0.077** |
| + Vascular (15) / 血管 | 0.779 | **−0.002** |
| + Laboratory (16) / 实验室 | 0.777 | **−0.001** |

**EN.** Leave-one-block-out agrees: removing lifestyle costs 0.063 and demographics 0.039, while
removing the vascular block costs −0.002 and the laboratory block 0.001. The blocks are *not*
uninformative alone (vascular 0.606, laboratory 0.610) — they are redundant with demography. The
three blocks excluded by the missingness rule behave identically in their own subsamples: hs-CRP adds
**0.000**, cognition 0.004, fasting lipids 0.006.

**中文.** 留一模块分析结论一致：移除生活方式损失 0.063、人口学损失 0.039，而移除血管模块为 −0.002、
实验室模块为 0.001。这些模块单独使用并非无信息（血管 0.606、实验室 0.610）——它们与人口学信息
高度冗余。因缺失率被剔除的三个模块在各自亚样本中表现相同：超敏 CRP 增量 **0.000**、认知 0.004、
空腹血脂 0.006。

---

## 8. Robustness checks / 稳健性检验

**EN.**
1. **Case definition.** Refitting on all 6,674 adults ≥ 60 gave 0.777 against 0.778 in the vascular
   stratum, with SHAP rank concordance Spearman ρ = 0.898. Vascular stratification does not change
   what the model learns.
2. **Criterion contamination.** The top feature — "ever told a doctor of trouble sleeping" — overlaps
   PHQ-9 item 3. Dropping both sleep variables lowers weighted AUROC from 0.778 to 0.718. Sleep
   carries real but partly circular signal; the vascular and laboratory blocks stay non-contributory
   in that variant.

**中文.**
1. **病例定义.** 在全部 6,674 名 ≥60 岁成人上重拟合得 0.777，血管层内为 0.778，SHAP 排序一致性
   Spearman ρ = 0.898。血管分层并未改变模型学到的内容。
2. **标准污染.** 首位特征"是否曾因睡眠问题就医"与 PHQ-9 第 3 条目重叠。剔除两个睡眠变量后，加权
   AUROC 由 0.778 降至 0.718。睡眠承载真实但部分循环的信号；在该变体中血管与实验室模块仍无贡献。

---

## 9. What the project concluded / 结论

**EN.**
1. **The architecture transports; the performance does not.** The six-algorithm comparison, the
   gradient-boosting winner and the eight-feature SHAP compression all reproduce. AUROC falls from
   0.937 to 0.772.
2. **In NHANES, the vascular signal is redundant with social position.** Every vascular and
   inflammatory feature the survey offers, hs-CRP included, is absorbed by demographics and
   lifestyle. This does not refute the vascular-depression hypothesis — it shows the hypothesis
   cannot be tested with clinical surrogates, and that the original model's performance most
   plausibly rested on the imaging and neurotrophic assays no population survey carries.
3. **A model can be well-calibrated and clinically useful while being biologically uninformative.**
   The eight-feature model transports with stable calibration and positive net benefit, yet its
   content is sleep complaint, poverty and education — a case-finding tool, not a mechanistic one.

**中文.**
1. **架构可迁移，性能不可迁移.** 六算法比较、梯度提升胜出、8 特征 SHAP 压缩均可复现，但 AUROC 从
   0.937 降至 0.772。
2. **在 NHANES 中，血管信号与社会经济地位冗余.** 该调查提供的全部血管与炎症特征（含超敏 CRP）都被
   人口学和生活方式吸收。这并不否定血管性抑郁假说——它说明该假说无法用临床替代指标检验，原模型的
   性能很可能依赖于任何人群调查都不具备的影像与神经营养因子检测。
3. **模型可以校准良好、具临床效用，却不提供生物学信息.** 8 特征模型迁移稳定、净获益为正，但其内容
   是睡眠主诉、贫困和教育——它是一个病例发现工具，而非机制工具。

---

## 10. Limitations / 局限性

**EN.** No neuroimaging, so this is depression within a clinically vascular stratum, not vascular
depression as originally defined. PHQ-9 ≥ 10 is a screening threshold, not a diagnosis. NHANES is
cross-sectional, so "diagnosis" means concurrent detection. Vascular history is self-reported, which
biases the vascular block toward the null. The sleep-duration instrument changed between cycles.
Hyperparameters were fixed at modal nested-CV values for the downstream analyses, and the SHAP
ranking used for forward selection was computed on the full stratum, which mildly favours the reduced
model — the temporal validation is the unbiased check.

**中文.** 无神经影像，因此这是"临床血管层内的抑郁"，而非原文定义的血管性抑郁。PHQ-9 ≥ 10 是筛查
阈值而非诊断。NHANES 为横断面，"诊断"实为同期识别。血管病史为自报，会使血管模块的效应偏向无效。
睡眠时长的测量工具在周期间有变更。下游分析的超参数固定为嵌套交叉验证的众数取值，用于前向选择的
SHAP 排序在全层上计算，会轻微有利于简化模型——时间外部验证是无偏的检验。

*Research output, not clinical guidance. / 本文为研究产出，不构成临床指导。*
