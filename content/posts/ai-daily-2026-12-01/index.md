---
title: "AI 日报 2026-12-01：94 篇 HF Daily Papers — 世界模型按「回到现场」验收、agent 开始搜技能、循环 MoE 被拆穿"
subtitle: "AAAWorld 用 1001 款游戏、11,794 次真人评测定标准；Skill-Venus 搜技能 +6.3% 且调用 −26.4%；LoopTitan 证明匹配预算下参数复用本身几乎不涨点"
date: 2026-12-01
draft: false
weight: 10
series: ["ai-daily"]
tags: ["AI 日报", "系列", "论文速览", "世界模型", "agent", "具身智能", "多模态", "推理效率", "评测"]
categories: ["LLM算法"]
summary: "2026-12-01 的 HF Daily Papers 共 94 篇、1679 upvotes：48 篇上双、25 篇低于 3 票，Top 10 占 44.8%；主线是世界模型按回访持久性验收（Paintress 60 秒 ROI-LPIPS 0.1630、Ref-Renderer 省 38× 外观 token）、agent 从搜工具到搜技能（Skill-Venus +6.3% / −26.4%），以及循环 MoE 与权重编辑的负结果（LoopTitan 非复用对照保留全部增益）。"
---

12-01 这一期有 **94 篇**、**1679** 票，热度结构很反常：上双比例高达 51.1%，但榜首只占 6.4%，Top 10 合计 44.8%——头部很平、长尾很厚，适合按主题扫而不是只读第一名。

三条线值得先看：世界模型开始用「回去还认得」验收，AAAWorld 拿 1,001 款游戏和真人试玩打分，Paintress 把外观存进 3D Gaussian 记忆；agent 的增益更多来自技能检索、harness 与步级监督，Skill-Venus、Bowerbird、TransHarness 都给了可复现的数字；效率侧则是一轮「清算」，LoopTitan 证明循环本身几乎不送增益，WSP 的头条提升有 93% 可以靠关闭 thinking 复现。


{{< doc_include "code/ai-daily/docs/2026-12-01.md" >}}
