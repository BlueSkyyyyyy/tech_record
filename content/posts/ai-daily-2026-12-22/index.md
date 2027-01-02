---
title: "AI 日报 2026-12-22：54 篇 HF Daily Papers — agent 团队自己改组、假负例拖垮代码检索、机器人异步省钱"
subtitle: "SMAT 让 147 个 agent 3 小时造出击败 5 个 SMT-COMP 2026 冠军的求解器；代码检索 6 个 benchmark 上 58.9%–92.6% 的相关候选被错标为负例；AsyncRUA 与 SwiftWAM 把机器人执行推向异步与 0.85B 实时闭环"
date: 2026-12-22
draft: false
weight: 10
series: ["ai-daily"]
tags: ["AI 日报", "系列", "论文速览", "agent", "多 agent", "harness", "代码检索", "机器人", "具身智能", "世界模型", "3D生成", "推理优化", "数学", "评测"]
categories: ["LLM算法"]
summary: "2026-12-22 的 HF Daily Papers 共 54 篇、1,100 upvotes：22 篇上双、10 篇不足 3 票，Top 10 占 69.7%，榜首 SMAT 201 票占 18.3%；主线是多 agent 从单调度者走向全员自组织，代码/agent 评测开始清算假负例与下游可维护性，机器人与世界模型集体转向异步执行、小参数与物理经验。"
---

12-22 这一期有 **54 篇**、**1,100** 票，比 12-21 的 36 篇 707 票明显回升，票仓仍集中在头部：Top 10 拿走 767 票（69.7%），榜首 SMAT 一篇 201 票占 18.3%，前三名合计 42.5%；22 篇上双，10 篇不足 3 票，中位数 7.5 票。

最值得先看的三条线：多 agent 的「组织权」被下放给全体成员，SMAT 3 小时内造出超过 5 个 SMT-COMP 2026 赛道冠军的 SMT 求解器；代码与 agent 评测开始追问标签和交付之后的长期代价——Hidden Positives 发现 6 个代码检索 benchmark 上 58.9%–92.6% 的潜在正例被标成负例，ProgramBench Pro 的黑盒 GUI 重建最高分只有 69.1；机器人方向集体转向异步与低算力，AsyncRUA 把同步循环改为异步，SwiftWAM 用 0.85B 模型在 LIBERO 改写上做到 80.7%、0.63B 异步版在单张 RTX 4090 跑 15–30Hz 闭环。

本文按主题分五组，覆盖当天全部 54 篇，组内按 upvotes 降序；票数低于 3 的论文压到两条要点但不省略。赶时间可直接看开头的 Top 10 表，或跳到结尾的三个观察。

{{< doc_include "code/ai-daily/docs/2026-12-22.md" >}}
