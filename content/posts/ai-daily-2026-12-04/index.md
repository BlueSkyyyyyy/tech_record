---
title: "AI 日报 2026-12-04：78 篇 HF Daily Papers — GUI 接地按人时计费、世界模型自己找机位、视频生成压到一步"
subtitle: "Time to Ground 用 9,160 个真实录屏任务与人类专家耗时给 38 个模型排序；SWM2 让 agent 自己推机位与高度（航拍相机误差 −65.9%）；TensorLean 在 143 个生产 kernel 里找出 66 个未知 correctness bug"
date: 2026-12-04
draft: false
weight: 10
series: ["ai-daily"]
tags: ["AI 日报", "系列", "论文速览", "GUI agent", "computer use", "世界模型", "具身智能", "视频生成", "训练系统", "形式化验证"]
categories: ["LLM算法"]
summary: "2026-12-04 的 HF Daily Papers 共 78 篇、1484 upvotes：31 篇上双、30 篇低于 3 票，Top 10 占 66.5%、榜首独占 18.7%；主线是 GUI/computer-use 开始按人时算效率（Time to Ground 9,160 任务、GPL 37.6%→48.0%）、世界模型自己选机位并接物理（SWM2 航拍相机误差 −65.9%、ABot 150K→1.2M 样本）、视频生成压到一步（DDMD-V 82.25 对 81.75、AnyFlow 2.0），以及 TensorLean 在 143 个生产 kernel 里验证出 66 个未知 bug。"
---

12-04 这一期有 **78 篇**、**1484** 票，比昨天的 64 篇多出 14 篇。热度依旧向头部集中：榜首 Time to Ground 一篇 277 票，占 18.7%；Top 10 合计 987 票，占 66.5%。31 篇上双，但另一头也很长——30 篇不足 3 票。78 篇里 59 篇给了代码链接，这个比例比票数分布更能说明当天的成色。

最值得先看的是四条线：GUI/computer-use 开始算「人时」，Time to Ground 直接指出扩展推理与 zoom 通常在赔效率，GPL 则只改奖励参照物就把 OSWorld 从 37.6% 抬到 48.0%；世界模型从「生成得像」转向「自己决定看哪、物理后果接不接得住」，SWM2 与 ABot-World-0.5 分别从机位选择和交互数据 scaling 切入；视频生成继续压步数与显存，DDMD-V 一步反超 50 步 teacher；训练系统这条暗线最硬，TensorLean 首次对 FlashAttention-2/3/4、DeepGEMM、Liger 的 143 个生产 kernel 做形式化验证，找出 66 个此前未知的 correctness bug。

{{< doc_include "code/ai-daily/docs/2026-12-04.md" >}}
