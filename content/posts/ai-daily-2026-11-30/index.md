---
title: "AI 日报 2026-11-30：74 篇 HF Daily Papers — 世界模型开始记得住、agent 开始自己改自己、推理开始省着算"
subtitle: "EponaX 3.5 万小时驾驶数据、GRPO 后 92.5 PDMS，实车 10 Hz 跑 240 km；BaseRSI 免训练把 harness 收益写进 KV 神经元；LongWM-Bench 用 60–180 秒 rollout 把 12 个世界模型的「重访记忆」拉开"
date: 2026-11-30
draft: false
weight: 10
series: ["ai-daily"]
tags: ["AI 日报", "系列", "论文速览", "世界模型", "具身智能", "agent", "多模态生成", "推理加速", "评测"]
categories: ["LLM算法"]
summary: "2026-11-30 的 HF Daily Papers 共 74 篇、959 upvotes：28 篇上双、21 篇低于 3 票，前十名占 54.3%、前二十名 73.4%；主线是世界模型的持久记忆（LongWM-Bench 12 个模型、M2R 40 FPS）、agent 自进化写进权重（BaseRSI 89 票、Maco-RL 43.6→60.1），以及推理与训练的硬成本（DMTP 接受长度 +35.64%、PocketRL 4.71 美元训 7B）。"
---

11-30 这一期有 74 篇、959 票，是近期体量最大的一期，但热度比前几期分散：榜首 EponaX 111 票只占 11.6%，前十名合计 54.3%——一半以上的票散在 Top 10 之外，值得按主题读。

三条主线：世界模型从「生成得像」转向「回去还认得」，LongWM-Bench 用 60–180 秒的 rollout 把 12 个交互世界模型拉到重访记忆上比较；agent 的自我改进开始写进权重与技能图，BaseRSI 免训练把 harness 增益回归进 KV 神经元，Maco-RL 把 27B 从 43.6 推到 60.1；效率侧则给出硬账，DMTP 长上下文接受长度 +35.64%，PocketRL 用一张 RTX 5090、4.71 美元训 7B。

正文 74 篇全覆盖，分六组、组内按 upvotes 降序；赶时间可以先看 Top 10 表和每篇的「数字」一行。

{{< doc_include "code/ai-daily/docs/2026-11-30.md" >}}
