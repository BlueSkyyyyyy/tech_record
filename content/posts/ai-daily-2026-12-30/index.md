---
title: "AI 日报 2026-12-30：40 篇 HF Daily Papers — 实时数字人视频流、agent 直接改模型权重、自改进先过噪声关"
subtitle: "YiMu 以 105 票领跑，因果化流式生成 768p/24fps 音视频数字人且 TTFT 900ms；When Agents Can Rewrite Model Weights 89 票证明无梯度改权重可修行为与训练故障；Ruler-SI 48 票按噪声分配验证预算，省 35% token 且同预算多保留 21 个百分点增益"
date: 2026-12-30
draft: false
weight: 2
series: ["ai-daily"]
tags: ["AI 日报", "系列", "论文速览", "视频生成", "Agent", "LLM系统", "具身智能", "评测"]
categories: ["LLM算法"]
summary: "2026-12-30 的 HF Daily Papers 共 40 篇、613 upvotes：18 篇上双、8 篇不足 3 票，Top 10 占 69.5%，YiMu 以 105 票居首；主线是实时可控视频与代码世界模型、agent 直接编辑权重与噪声校准的自改进，以及 LLM 系统侧抠训练/解码成本和机器人空间基准。"
---

12-30 这一期共 **40 篇**、合计 **613** 票：Top 10 拿走 426 票（69.5%），前三名 242 票（39.5%），18 篇票数上双、8 篇不足 3 票，中位数 8.5 票。头部由 YiMu（105 票）与「When Agents Can Rewrite Model Weights」（89 票）领跑，交互视频、agent 训练与系统优化几条线并行。

今天最值得先看四条线：YiMu 把小步蒸馏与因果骨干做到 768p/24fps、TTFT 900ms 的实时数字人音视频；agent 开始直接编辑模型权重、做长程信用分配与带噪声校准的自我改进；LossSlice、MemGist、Cast 与 Omni-Flow 分别从稀疏监督、混合记忆、多 agent 共置与复合多模态运行时抠成本；机器人侧则围绕空间几何、点图预训练与地图接地出基准。

{{< doc_include "code/ai-daily/docs/2026-12-30.md" >}}
