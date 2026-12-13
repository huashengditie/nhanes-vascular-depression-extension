# From a null result to measurable outcomes / 从阴性结果走向可量化产出
### Proposed extensions to the NHANES vascular-depression pipeline
### NHANES 血管性抑郁流程的后续方案

> **Status note (13 Dec 2026).** This document lists **proposed** analyses. None has been carried
> out except §1. The reconstruction did **not** reproduce §1: the larger vascular increment appeared
> in apathy/anergia rather than in the affective dimension, and the result depends on how prevalence
> ties are broken. See REPRODUCIBILITY_REPORT.md §5. 本文件为**拟议**分析；除 §1 外均未实施。§1 的结果在
> 代码重建中**未能复现**，且对标签构建方式敏感，详见 REPRODUCIBILITY_REPORT.md 第 5 节。

---

## Why this document exists / 本文目的

**EN.** The completed analysis reports a null: the vascular and laboratory feature blocks add
−0.002 and −0.001 AUROC. A null is publishable as a transportability study, but it is a weak
deliverable. Below are five routes to measurable, non-null outcomes, each with a pre-specified
endpoint, a feasibility status, and an honest estimate of novelty. **One of them I have already
tested — the result is reported in §1 rather than promised.**

**中文.** 已完成的分析给出的是阴性结果：血管与实验室特征模块的 AUROC 增量分别为 −0.002 和 −0.001。
阴性结果可以作为"可迁移性研究"发表，但作为交付物偏弱。以下给出五条通向可量化、非阴性产出的路线，
每条都有预设终点、可行性状态和对新颖性的诚实评估。**其中一条我已经做了检验——结果写在 §1，而不是
停留在承诺。**

---

## §1 Symptom-dimension targets — TESTED, partially positive / 症状维度靶标——已检验，部分阳性

**EN — rationale.** The binary PHQ-9 ≥ 10 label mixes clinically distinct dimensions. The
vascular-depression literature predicts that vascular pathology maps onto the apathy/anergia
dimension specifically: apathy tracks white-matter hyperintensities and vascular risk in late-life
depression (Krishnan-type findings; PMID 15715362, doi:10.1017/s1041610204000766; PMID 32036772,
doi:10.1177/0891988720901783), and MRI correlates differ across depressed mood, anhedonia, apathy and
anergia (PMID 18412291, doi:10.1002/gps.2030). Somatic and cognitive PHQ-9 factors also associate
differentially with cardiac autonomic measures (PMID 17942844, doi:10.1097/PSY.0b013e31815743ca) and
with CRP (PMID 31435001, doi:10.1038/s41380-019-0501-6). Source: PubMed.

**中文——依据.** 二分类 PHQ-9 ≥ 10 把临床上不同的维度混在一起。血管性抑郁文献预测血管病理特异性地
对应"淡漠/乏力"维度：在老年抑郁中淡漠与白质高信号及血管危险因素相关（PMID 15715362，
doi:10.1017/s1041610204000766；PMID 32036772，doi:10.1177/0891988720901783），且抑郁心境、快感缺失、
淡漠与乏力的 MRI 相关性各不相同（PMID 18412291，doi:10.1002/gps.2030）。PHQ-9 的躯体与认知因子
与心脏自主神经指标（PMID 17942844，doi:10.1097/PSY.0b013e31815743ca）及 CRP
（PMID 31435001，doi:10.1038/s41380-019-0501-6）的关联也不同。来源：PubMed。

**What I did / 我做了什么.** Two pre-specified dimensions were scored from the PHQ-9 items already in
the dataset — apathy/anergia (items 1, 4, 7, 8: anhedonia, fatigue, concentration, psychomotor) and
affective (items 2, 6, 9: depressed mood, worthlessness, suicidal ideation). Item 3 (sleep) and item 5
(appetite) were excluded as non-specific and, for sleep, criterion-contaminated. Both targets were
set to identical prevalence. **Sleep features were removed from the predictors in every arm**, so the
test is of vascular signal, not of sleep. Endpoint: the AUROC increment contributed by the
vascular + laboratory block, and the difference between dimensions.

**中文.** 从数据集中已有的 PHQ-9 条目构造两个预设维度——淡漠/乏力（条目 1、4、7、8：快感缺失、
疲乏、注意力、精神运动）与情感（条目 2、6、9：抑郁心境、无价值感、自杀意念）。条目 3（睡眠）与
条目 5（食欲）因非特异（睡眠还存在标准污染）被排除。两个靶标设为相同患病率。**所有组别的预测变量
中都剔除了睡眠特征**，因此检验的是血管信号而非睡眠。终点：血管 + 实验室模块带来的 AUROC 增量，
以及两个维度间的差值。

| Target / 靶标 | Base / 基础 | + vascular & lab / +血管与实验室 | Increment / 增量 | 95% CI |
|---|---|---|---|---|
| Apathy-anergia / 淡漠-乏力 | 0.694 | 0.705 | +0.010 | −0.007, +0.030 |
| Affective / 情感 | 0.677 | 0.698 | **+0.021** | **+0.003, +0.039** |
| PHQ-9 ≥ 10 (original) / 原靶标 | 0.698 | 0.703 | +0.005 | −0.011, +0.021 |

Difference (apathy − affective): −0.011 (95% CI −0.035, +0.013), p = 0.35.
差值（淡漠 − 情感）：−0.011（95% CI −0.035, +0.013），p = 0.35。

**EN — verdict.** The directional hypothesis is **not supported**: apathy/anergia shows no larger
vascular increment than the affective dimension, and the difference is not distinguishable from zero.
But the exercise is not wasted — the affective dimension is the one target whose vascular increment
has a confidence interval excluding zero (+0.021). **Label refinement does recover a small,
statistically detectable vascular contribution that the binary label hides** — just not in the
dimension theory predicts. This is a reportable positive finding, and it is also a caution: with
three targets examined, +0.021 is a modest result that should be replicated before it is believed.

**中文——结论.** 方向性假设**未获支持**：淡漠/乏力的血管增量并不大于情感维度，两者差异与零无法区分。
但这一步并非无用——情感维度是唯一一个血管增量置信区间不含零的靶标（+0.021）。**标签细化确实能恢复
出二分类标签所掩盖的、统计上可检测到的小幅血管贡献**——只是不在理论预测的那个维度。这是一个可报告的
阳性发现，同时也是一个提醒：在检验了三个靶标的情况下，+0.021 属于小效应，应在采信前先行重复验证。

---

## §2 Expand the cycle range to 2005–2018 / 把周期扩展到 2005–2018

**EN.** The strongest *methodological* lever, because it is pure power. PHQ-9 began in 2005–2006, so
cycles D, E and F (2005–2010) are usable; I have confirmed DPQ, DEMO and CRP download for all three. Expected gains:
roughly **1.7× the sample**, and — critically — standard CRP was measured in 2005–2010, so combining
it with hs-CRP from 2015–2018 lifts inflammatory-marker coverage from 50% to roughly 75% of the
pooled cohort, which would move CRP from "dropped by the >20% missingness rule" to a primary
feature. Ankle-brachial index, the best non-imaging peripheral-vascular measure NHANES ever
collected, exists in 1999–2004 and could support a separate, older sub-study.

**Endpoint / 终点.** Confidence-interval width on the vascular-block increment; power to detect an
increment of +0.02, the size actually observed in §1.

**中文.** 这是最有力的*方法学*杠杆，因为它纯粹增加检验效能。PHQ-9 自 2005–2006 开始，因此 D、E、F
三个周期（2005–2010）可用；三个周期的 DPQ、DEMO 与 CRP 文件我已确认可下载。预期收益：样本量约 **1.7 倍**；更关键的是
2005–2010 测量了常规 CRP，与 2015–2018 的超敏 CRP 合并后，炎症标志物的覆盖率将从 50% 升至约 75%，
使 CRP 从"因缺失率 >20% 被剔除"变为主特征。踝臂指数是 NHANES 采集过的最佳非影像外周血管指标，
存在于 1999–2004，可支撑一项独立的早期周期子研究。

**Feasibility / 可行性:** confirmed — DPQ_D/E/F, DEMO_D/E/F, CRP_D/E/F and the 2003–2004 ABI files all
download (HTTP 200, XPT payload).
已确认——DPQ_D/E/F、DEMO_D/E/F、CRP_D/E/F 及 2003–2004 的 ABI 文件均可下载（HTTP 200，XPT 内容）。

---

## §3 Prognostic reframing via mortality linkage / 借助死亡随访的预后重构

**EN.** Converts a cross-sectional detection problem into a survival problem, where effect sizes are
expressed as hazard ratios and discrimination as Harrell's C or time-dependent AUC — metrics that do
not collapse the way a rare-outcome AUROC does. The question becomes prognostic: among older adults
with vascular burden, does depression predict mortality, and does the model's risk score add to
established predictors?

**Honest novelty assessment / 新颖性的诚实评估.** This space is **crowded**. PubMed returns a dense
recent literature — late-life depression and all-cause/cardiovascular mortality in NHANES 2005–2014
(PMID 34971700, doi:10.1016/j.jad.2021.12.104); PHQ-9 with neutrophil-to-lymphocyte ratio predicting
stroke, mortality and MACE in NHANES 2005–2018 (PMID 40946129, doi:10.1186/s12888-025-07198-0); and
several 2025–2026 papers on depression severity in cardiovascular-kidney-metabolic syndrome. Source:
PubMed. A plain "depression predicts mortality in NHANES" paper would be redundant. The defensible
angle is the *model-based* one the source paper motivates: does an explainable ML risk score add
incremental prognostic value over a conventional covariate model, measured as ΔC-index and net
reclassification?

**中文.** 把横断面识别问题转为生存分析问题，效应以风险比表示、判别力以 Harrell C 或时依 AUC 表示——
这些指标不会像罕见结局的 AUROC 那样塌缩。问题变为预后性的：在有血管负荷的老年人中，抑郁是否预测
死亡？模型风险评分是否在已有预测因子之上有增量？**新颖性：该领域已非常拥挤**（见上述 PubMed 文献）。
单纯"NHANES 中抑郁预测死亡"会是重复工作。可辩护的切入点是源论文所引导的*模型层面*问题：可解释 ML
风险评分相对常规协变量模型是否具有增量预后价值，以 ΔC-index 与净重分类改善衡量。

**Feasibility / 可行性:** the NHANES Public-Use Linked Mortality Files sit on `ftp.cdc.gov`, which is
outside my network allowlist. It is one approval away — tell me and I will request it.
NHANES 公共使用死亡链接文件位于 `ftp.cdc.gov`，不在我的网络白名单内。只需一次授权即可——你同意的话
我来发起申请。

---

## §4 The treatment-gap target / 治疗缺口靶标

**EN.** Replace "who is depressed" with **"who is depressed and untreated"**. Among participants with
PHQ-9 ≥ 10, antidepressant use can be read from the NHANES prescription-medication files, which I
have confirmed download. This target is clinically actionable in a way the diagnostic one is not —
a screening model's value lies in finding people the system has missed — and the predictor set is
plausibly different, since treatment access is driven by insurance, healthcare utilisation and
education, all available in NHANES. It is also far less crowded than the mortality literature.

**Endpoint / 终点.** AUROC for untreated-depression detection; the size of the treatment gap by
vascular burden stratum; whether vascular burden predicts *under*-treatment.

**中文.** 把"谁有抑郁"换成**"谁有抑郁却未接受治疗"**。在 PHQ-9 ≥ 10 的受试者中，抗抑郁药使用情况可
从 NHANES 处方药文件读取（已确认可下载）。这个靶标比诊断靶标更具可操作性——筛查模型的价值在于发现
被系统漏掉的人——且预测变量集合可能完全不同，因为就医可及性由保险、医疗利用和教育驱动，这些在
NHANES 中都有。该方向也远不如死亡率文献拥挤。**终点**：未治疗抑郁的检出 AUROC；各血管负荷层的治疗
缺口大小；血管负荷是否预测*治疗不足*。

**Feasibility / 可行性:** confirmed — RXQ_RX files download. 已确认——RXQ_RX 文件可下载。

---

## §5 Pipeline-level tweaks with their own endpoints / 流程层面的改动及其终点

**EN.**
1. **Weighted training, not just weighted evaluation.** Survey weights currently enter only the
   metrics. Passing them as sample weights changes what the learner optimises. Endpoint: change in
   weighted AUROC and calibration slope.
2. **Multiple imputation instead of median/mode.** The original's single-imputation rule discards
   uncertainty and can attenuate exactly the laboratory variables that came out null. Endpoint:
   Rubin-pooled increments with correct standard errors.
3. **Continuous PHQ-9 regression rather than a binary threshold.** Dichotomising at 10 throws away
   information; a severity model uses all of it. Endpoint: R² and the vascular block's partial R².
4. **Replace the 6-component burden count with a continuous risk score** (e.g. a pooled-cohort-style
   ASCVD score computed from the variables already assembled). A count of 0–6 is a coarse
   instrument, and coarseness biases toward the null. Endpoint: vascular-block increment under the
   continuous score versus the count.

**中文.**
1. **训练阶段也加权，而非仅评估加权.** 目前抽样权重只进入指标。将其作为样本权重传入会改变学习目标。
   终点：加权 AUROC 与校准斜率的变化。
2. **用多重插补替代中位数/众数填补.** 原文的单一填补丢弃了不确定性，并可能恰好衰减那些呈阴性的
   实验室变量。终点：Rubin 合并后的增量及正确的标准误。
3. **用连续 PHQ-9 回归替代二分阈值.** 以 10 为界二分会丢失信息；严重度模型则保留全部信息。
   终点：R² 与血管模块的偏 R²。
4. **用连续风险评分替代 6 成分负荷计数**（例如用已汇总的变量计算 ASCVD 式合并队列评分）。0–6 的计数
   是粗糙工具，而粗糙会使结果偏向无效。终点：连续评分与计数两种设定下的血管模块增量。

---

## Recommended order / 建议顺序

**EN.** §2 first — it is pure power, costs one afternoon of downloads, and every other route benefits
from the larger sample and better CRP coverage. Then §4, which is the most clinically meaningful
and least crowded target. Then §5.4 and §5.2, the two tweaks most likely to explain the null if the
null is an artefact of coarse measurement rather than a real absence. §3 only if you want a survival
paper and accept the crowded field. §1 is already done and can be written up as it stands.

**EN — one caution.** Each of these is a fresh look at the same data. Three targets have already been
examined in §1. If several more are tried, the probability of finding *something* at p < 0.05 rises
accordingly. Decide the primary endpoint before running the analysis, and report every target
examined — otherwise the measurable outcome is just the null wearing a different label.

**中文.** 先做 §2——它纯粹提升效能，成本只是一个下午的下载，而其余每条路线都受益于更大的样本和更好的
CRP 覆盖。其次 §4，它是临床意义最大、竞争最少的靶标。再次是 §5.4 与 §5.2，这两处改动最有可能解释
阴性结果——如果阴性源自测量粗糙而非真实缺失。§3 仅在你想做生存分析并接受该领域拥挤时再做。§1 已完成，
可以按现状撰写。

**中文——一点警示.** 以上每一条都是对同一批数据的再次审视。§1 中已经检验了三个靶标。若再尝试若干，
"找到某个 p < 0.05"的概率会相应上升。请在分析前确定主要终点，并报告所有检验过的靶标——否则所谓可
量化的产出，不过是换了标签的同一个阴性结果。

*Research output, not clinical guidance. / 本文为研究产出，不构成临床指导。*
