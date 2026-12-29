---
title: "AI 日报 2026-12-24：42 篇 HF Daily Papers — 记忆写入模型双 204 票登顶、网站重建 agent 卡在交互、机器人单次前向生成提速 30×"
subtitle: "MemoraX W1 与 WebsiteBench 各 204 票并列榜首；记忆写入省 52.1% token 只掉 3.13 分；网站重建交互工作流仅 21.8%；OneFlow 单次前向生成把 GR00T 延迟压到 9.77 ms"
date: 2026-12-24
draft: false
weight: 4
series: ["ai-daily"]
tags: ["AI 日报", "系列", "论文速览", "Agent", "记忆系统", "机器人", "世界模型", "评测", "3D视觉"]
categories: ["LLM算法"]
summary: "2026-12-24 的 HF Daily Papers 共 42 篇、985 upvotes：19 篇上双、15 篇不足 3 票，Top 10 占 78.9%，MemoraX W1 与 WebsiteBench 各 204 票并列榜首；主线是专用记忆写入模型与可执行记忆、网站/工作/科研 agent 评测揭出交付缺口，以及机器人流水线去噪与单次前向生成的效率突破。"
---

12-24 这一期有 **42 篇**、**985** 票，头部高度集中：Top 10 拿走 777 票（78.9%），榜首 MemoraX W1 与 WebsiteBench 各 204 票、合计 41.4%，前三名占 50.9%；19 篇上双，15 篇不足 3 票，中位数 7.5 票。

最值得先看三条线：记忆写入变成 9B 专用模型加两段 RL，Efficient Writer 少写 52.1% 的序列化记忆 token 只掉 3.13 分，MemAP 则把经验变成可执行程序；评测继续加压真实工作流，WebsiteBench 里最强模型单页响应通过 71.2%，交互工作流只剩 21.8%，探索过的状态流 89.7% 没复现；机器人与具身方向，OneFlow 把流式去噪摊到相邻重规划步、单次前向生成动作，配合执行引擎最高端到端加速 30×，GR00T N1.7 延迟 9.77 ms。

{{< doc_include "code/ai-daily/docs/2026-12-24.md" >}}
