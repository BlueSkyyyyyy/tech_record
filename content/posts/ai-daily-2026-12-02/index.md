---
title: "AI 日报 2026-12-02：88 篇 HF Daily Papers — harness 把决定权交回模型、世界模型改做条件渲染、agent 过长程交付关"
subtitle: "Freehand 11 个设置全胜官方 harness、平均 +5.1 分且成本 −49%；Sage-Med 85.8% Macro-F1、病理 ICC 0.930；HandsOffBench 与 EnterpriseSim 把「最终交付」变成主指标"
date: 2026-12-02
draft: false
weight: 11
series: ["ai-daily"]
tags: ["AI 日报", "系列", "论文速览", "agent", "世界模型", "具身智能", "多模态", "推理效率", "评测"]
categories: ["LLM算法"]
summary: "2026-12-02 的 HF Daily Papers 共 88 篇、1308 upvotes：36 篇上双、28 篇低于 3 票，Top 10 占 54.1%；主线是 harness 撤掉预设（Freehand 11 设全胜、+5.1 分、成本 −49%）、世界模型转向条件渲染与闭环一致性（CohereWorld、WorldCompiler +16–17 分），以及长程 agent 在交付级基准上普遍打对折（EnterpriseSim 95%→65%）。"
---

12-02 这一期有 **88 篇**、**1308** 票。热度比昨天集中：榜首 Freehand 占 11.9%，Top 10 合计 54.1%，中间层不厚；28 篇低于 3 票，长尾仍然值得按主题扫。

三条线值得先看：agent harness 开始做减法，Freehand 只留 shell、memory、meter，却在 11 个设置上全胜三家官方 harness；世界模型从自由生成转向「按外部规格渲染」，并用闭环回访一致性验收；长程 agent 则被放进 HandsOffBench、EnterpriseSim、RoboEscape 这类交付级环境，单步能力与最终完成率之间的落差被量化出来。

{{< doc_include "code/ai-daily/docs/2026-12-02.md" >}}
