---
title: "AI 日报 2026-12-21：36 篇 HF Daily Papers — 图像思维被拆穿、终端 agent 自己出题、流式重建省 40% 内存"
subtitle: "Thinking With Images 在 13 个 benchmark 上被拆成分辨率补差；RTE 用模型失败点递归造题，Terminal-Bench 2.1 从 42.70% 升到 62.64%；Delta3R 帧级 delta 记忆把模块峰值内存降约 40%"
date: 2026-12-21
draft: false
weight: 11
series: ["ai-daily"]
tags: ["AI 日报", "系列", "论文速览", "多模态", "agent", "世界模型", "3D重建", "机器人", "RL", "模型合并", "推理优化", "数学", "评测"]
categories: ["LLM算法"]
summary: "2026-12-21 的 HF Daily Papers 共 36 篇、707 upvotes：16 篇上双、9 篇不足 3 票，Top 10 占 80.3%，榜首 Thinking With Images 157 票占 22.2%；主线是图像思维被拆成分辨率补差、视频生成模型不会真推理、agent 训练环境转向失败驱动与语料挖掘、流式 3D 重建靠 delta 记忆与几何稀疏注意力扩展。"
---

12-21 这一期有 **36 篇**、**707** 票，总量比 12-18 回落，但票仓更集中：Top 10 拿走 568 票（80.3%），榜首 Thinking With Images 一篇 157 票占 22.2%，前三名合计 45.8%；16 篇上双，9 篇不足 3 票，中位数 5 票。

最值得先看的四条线：多模态的图像思维被 13 个 benchmark 的系统消融拆穿，训练后模型不用它平均一样准；VideoGym 用七级泛化测试证明视频生成模型的后训练只是拟合熟悉题型；agent 训练从人工搭环境转向「按失败点递归造题」（RTE）与「从网页语料挖轨迹」（Web2LongTraj）；3D 重建进入流式与稀疏注意力阶段，Delta3R 省约 40% 模块峰值内存，WorldMirror 3 在 600 帧上快 4.5× 并可扩到 2,000+ 帧。

本文按主题分成六组，覆盖当天全部 36 篇，组内按 upvotes 降序；票数低于 3 的论文压到两条要点但不省略。赶时间可以直接看开头的 Top 10 表，或跳到结尾的三个观察。

{{< doc_include "code/ai-daily/docs/2026-12-21.md" >}}
