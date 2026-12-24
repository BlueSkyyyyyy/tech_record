---
title: "AI 日报 2026-12-09：56 篇 HF Daily Papers — 自蒸馏的熵校准、RSI 要过隐藏输入、harness 的 2.1× 税"
subtitle: "ECOS 用熵校准稳住奖励外推；RSI-Exam 让 19 个系统在隐藏输入上只跑一次，最高 48.7/100；HarnessTax 量出同模型换 harness 成本差 2.1×"
date: 2026-12-09
draft: false
weight: 11
series: ["ai-daily"]
tags: ["AI 日报", "系列", "论文速览", "后训练", "自蒸馏", "递归自改进", "agent", "世界模型", "视频生成", "3D 生成", "量化"]
categories: ["LLM算法"]
summary: "2026-12-09 的 HF Daily Papers 共 56 篇、1025 upvotes：31 篇上双、12 篇不足 3 票，Top 10 占 53.5%、榜首 8.4%，中位数 11.5；主线是后训练开始控制 student 的熵与可达性（ECOS 15 组设置更稳，Not All Teachers Are Reachable 指出跨规模 overlap 卡在 0.75），RSI 改用隐藏输入与独立算子验证验收（RSI-Exam 最强 48.7/100，Armil 11 个版本吞吐 10.17×），以及 agent 与推理的隐形开销被量化（HarnessTax 成本差 2.1×，F2R 用 2.64 次 rollout 拿回多数投票 79.5% 的增益）。"
---

12-09 这一期有 **56 篇**、**1025** 票。篇数比 12-08 少 20 篇，总票数降 12.5%，但分布更平：Top 10 只占 53.5%，榜首 86 票占 8.4%，中位数从 4.5 抬到 11.5，31 篇上双；56 篇里 50 篇给了代码或项目页，占 89.3%。没有一枝独秀的爆款，中间层却更厚。

三条线值得先看：后训练从「造更强 teacher」转向「管住 student」——ECOS 用熵校准防崩，Not All Teachers Are Reachable 说明跨规模 teacher 可能根本不可达；RSI 开始按隐藏输入与独立验证验收，RSI-Exam 最强系统只有 48.7/100，Armil 则用算子验证挡住会污染 baseline 的静默数值错误；agent 的隐形开销被摆上台面，HarnessTax 量出同模型换 harness 成功率不变、成本差 2.1×。

{{< doc_include "code/ai-daily/docs/2026-12-09.md" >}}
