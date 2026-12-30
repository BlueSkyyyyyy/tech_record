---
title: "AI 日报 2026-12-25：42 篇 HF Daily Papers — 3D 游戏 agent 换需求登顶、自改进 harness 要过留出题、渲染去掉 3D VAE 提速 2×"
subtitle: "3DGameAgentBench 136 票领跑；RSIBench 里 Opus 5 留出集 +8.33pp、GPT-5.5 训练涨留出反跌 8.33pp；PixRenderer 无 VAE 后快 2 倍、显存近半；2KB Token 把 KV 压 64–72 倍"
date: 2026-12-25
draft: false
weight: 4
series: ["ai-daily"]
tags: ["AI 日报", "系列", "论文速览", "Agent", "世界模型", "具身智能", "推理系统", "评测", "多模态"]
categories: ["LLM算法"]
summary: "2026-12-25 的 HF Daily Papers 共 42 篇、821 upvotes：19 篇上双、6 篇不足 3 票，Top 10 占 72.6%，3DGameAgentBench 以 136 票居首；主线是 agent 自改进 harness 必须过留出集、评测开始盯需求变更与专业工作流交付，以及推理/渲染效率从拆掉循环状态、3D VAE 与 KV 存储结构里榨出来。"
---

12-25 这一期有 **42 篇**、**821** 票，头部集中：Top 10 拿走 596 票（72.6%），前两名合计 29.7%，前三名占 39.3%；19 篇上双，6 篇不足 3 票，中位数 9 票。

最值得先看三条线：一是 agent 自改进的受控考卷，RSIBench 固定权重只让 agent 改 Pi harness，Claude Opus 5 留出集 +8.33 个百分点，GPT-5.5 训练集涨 8.33 个百分点、留出集反跌 8.33 个百分点，RSI-Galaxy 则把演化出的 harness 蒸馏回 Qwen3.6-27B；二是评测开始盯「需求变了之后还对不对」，3DGameAgentBench 追踪 65 个 3D 游戏、529 次需求变更，1,525 个构建里 53 个过最终轮测试、25 个却挂在此前仍生效的测试上；三是效率继续从拆结构下手，ReSink 修好混合模型保留循环状态导致的 attention sink 失效、延迟开销低于 0.7%，PixRenderer 去掉 3D VAE 后同质量下快 2 倍、峰值显存近半。

{{< doc_include "code/ai-daily/docs/2026-12-25.md" >}}
