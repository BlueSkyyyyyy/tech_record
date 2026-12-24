---
title: "AI 日报 2026-12-10：68 篇 HF Daily Papers — 代码成了万能接口、视觉编码器被重造、agent 上实验台"
subtitle: "Coding2Anything 用「执行 / 完成 / 需求保持」三档重划 agent 评测；CausalViT 在百万 token 下把历史内存压成定长；PsyPhys-Bench 证明 31 个 VLM 读不出心率（r ≤ 0.17）"
date: 2026-12-10
draft: false
weight: 11
series: ["ai-daily"]
tags: ["AI 日报", "系列", "论文速览", "agent", "视觉编码器", "世界模型", "VLA", "视频生成", "3D重建", "推理系统", "MoE", "遗忘学习"]
categories: ["LLM算法"]
summary: "2026-12-10 的 HF Daily Papers 共 68 篇、1032 upvotes：21 篇上双、29 篇不足 3 票，Top 10 占 67.7%、榜首 15.7%，中位数 3.5；主线是代码成为通用生成/控制接口（Coding2Anything 162↑），视觉编码器被重造（CausalViT 153↑ 在百万 token 下历史内存恒定，PsyPhys-Bench 116↑ 发现 31 个 VLM 的心率估计 r ≤ 0.17），以及 agent 评测从答题转向动手交付（OpticsLab 44↑、TWMI-Bench 35↑、Spec2Repo 34↑ 的 73.2% 能力点 vs 8.7% 完整解决率）。"
---

12-10 这一期有 **68 篇**、**1032** 票。篇数比 12-09 多 12 篇，总票数只多 7 票，分布却明显向头部集中：Top 10 占 67.7%（昨天 53.5%），前三名占 41.8%，中位数从 11.5 掉到 3.5，29 篇不足 3 票。两篇高票工作吸走了大部分注意力，中间层比昨天薄。

三条线值得先看：代码正被当成通用接口，Coding2Anything 把媒体生产、交互世界与物理控制收进同一范式，并要求区分「执行成功 / 任务完成 / 需求保持」；视觉编码器被重新造，CausalViT 用 KDA + MoTA 在百万 token 下保持定长历史内存，PsyPhys-Bench 则指出 VLM 的生理感知失败发生在编码器前几层；agent 评测从答题转向动手，OpticsLab 把 agent 放上光学实验台，Spec2Repo 只给行为规格和空仓库。

{{< doc_include "code/ai-daily/docs/2026-12-10.md" >}}
