---
title: "AI 日报 2026-12-03：64 篇 HF Daily Papers — 具身评测换 143 种身体、世界模型接几何、像素空间统一生成"
subtitle: "EmbodiVerse 用 1,000 任务 / 143 种身体考跨具身泛化，Neso 纯仿真 RL 把 LIBERO-Spatial 从 0.2% 拉到 70.6%；GameSWE 在真实游戏运行时里最好只有 69.0%，Beers 则保住 VLM 理解做像素生成"
date: 2026-12-03
draft: false
weight: 12
series: ["ai-daily"]
tags: ["AI 日报", "系列", "论文速览", "具身智能", "世界模型", "多模态", "agent", "推理效率", "训练系统"]
categories: ["LLM算法"]
summary: "2026-12-03 的 HF Daily Papers 共 64 篇、1215 upvotes：26 篇上双、12 篇低于 3 票，Top 10 占 65.3%、榜首独占 19.8%；主线是具身评测转向 143 种身体与故障注入（EmbodiVerse 1,000 任务、Neso 0.2%→70.6%）、世界模型接上几何与可检索记忆（WAMderer、DriveBlox、CodecMem），以及统一多模态回到像素空间（Beers、WeGen2）。"
---

12-03 这一期有 **64 篇**、**1215** 票。热度高度向头部集中：榜首 EmbodiVerse 一篇占 19.8%，Top 10 合计 65.3%；26 篇上双，12 篇低于 3 票，中间层很薄。

三条线值得先看：具身智能开始考「没见过的身体」，EmbodiVerse 用 1,000 个任务横跨 143 种 embodiment 并注入传感器/执行器故障，Neso 则用纯仿真 RL 把 LIBERO-Spatial 从 0.2% 拉到 70.6%；世界模型从比画面转向接几何、物理与记忆，WAMderer 对齐相机轨迹、DriveBlox 用代码定义的 blocks world 做条件、PhysVideo 要求生成器自测物理账单；统一多模态把生成搬回像素空间，Beers 与 WeGen2 都在保留 VLM 理解的前提下做原生 RGB 预测。Agent 侧的关键词是「交付」：GameSWE 在真实游戏运行时里最好只有 69.0%，3AGameFactory 则发现单件资产好并不等于能拼成可玩游戏。

{{< doc_include "code/ai-daily/docs/2026-12-03.md" >}}
