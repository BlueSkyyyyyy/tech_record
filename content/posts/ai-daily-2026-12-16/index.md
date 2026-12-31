---
title: "AI 日报 2026-12-16：39 篇 HF Daily Papers — 全景几何靠预测、世界模型交给 agent 搭骨架、记忆开始讲可证明"
subtitle: "360°-JEPA 用旋转前后同一射线的表征预测适配全景，85k 全景 1.5 GPU 小时、DINOv3-L 深度涨 10+ 点并拿 232 票；JiT-World 让 agent 搭 3D box、视频模型按 2D box 渲染；CertMem 只在所有修复中都成立时才回答"
date: 2026-12-16
draft: false
weight: 12
series: ["ai-daily"]
tags: ["AI 日报", "系列", "论文速览", "世界模型", "3D", "机器人", "具身智能", "agent", "记忆", "多模态", "视频理解", "训练系统", "推理加速", "注意力机制", "MoE"]
categories: ["LLM算法"]
summary: "2026-12-16 的 HF Daily Papers 共 39 篇、647 upvotes：13 篇上双、8 篇不足 3 票，Top 10 占 77.9%，榜首 360°-JEPA 一篇 232 票占 35.9%；主线是视觉表征改预测物理不变量（360°-JEPA 232↑、DRAWAM 8↑）、世界模型把状态维护交给 agent（JiT-World 66↑）、agent 可靠性转向可证明与可审计（CertMem 9↑、AgentEcho 7↑、Sage Evolve 36↑）。"
---

12-16 这一期有 **39 篇**、**647** 票。票仓比篇数更集中：Top 10 拿走 504 票（77.9%），榜首 360°-JEPA 的 232 票就占了 35.9%，中位数只有 7 票。最值得先看的三条线是：视觉表征用「预测同一条物理射线」绕开几何标注、世界模型把状态维护拆给 agent 与视频模型、agent 记忆与评测开始要求可证明和可审计。

本文按主题分成六组，覆盖当天全部 39 篇，组内按 upvotes 降序；票数低于 3 的论文压到两条要点但不省略。赶时间可以直接看开头的 Top 10 表，或跳到结尾的三个观察。

{{< doc_include "code/ai-daily/docs/2026-12-16.md" >}}
