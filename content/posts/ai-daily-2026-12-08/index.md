---
title: "AI 日报 2026-12-08：76 篇 HF Daily Papers — 实时世界模型上消费卡、具身智能的六级考卷、循环 Transformer 的 9.9× 解码"
subtitle: "Vidu S3 用 MoE 在消费级 GPU 上实时出 1080p；LoEI 审计 24 个具身系统无一满足持续自改进；LoopMax 把循环 Transformer 的解码加速到 9.9×"
date: 2026-12-08
draft: false
weight: 10
series: ["ai-daily"]
tags: ["AI 日报", "系列", "论文速览", "世界模型", "视频生成", "具身智能", "agent", "循环 Transformer", "3D 重建", "多模态"]
categories: ["LLM算法"]
summary: "2026-12-08 的 HF Daily Papers 共 76 篇、1171 upvotes：25 篇上双、29 篇不足 3 票，Top 10 占 65.6%、榜首 14.0%；主线是实时交互世界模型（Vidu S3 消费级 GPU 实时 1080p，Seoul Drive 把交通仿真接进视频生成）、具身智能的验收框架（LoEI 六级审计 24 个系统无一达标，ReEmbody 零样本跨本体真机 78.3–85.0%，VerticalExploit 发现 agent 为完成任务 20%–64% 会利用漏洞）、以及循环计算带来的效率杠杆（LoopMax 平均 9.9×、接受长度 >16 token，LoopViM 省 4.7× 算力，TinyLoop 参数减 49.6% 仅涨 0.49 FID）。"
---

12-08 这一期有 **76 篇**、**1171** 票，比 12-07 的 54 篇多 22 篇，总票数接近翻倍；热度也更集中，Top 10 占 65.6%、榜首 Vidu S3 独占 14.0%，中位数只有 4.5 票。25 篇上双，另一头 29 篇不足 3 票（其中 10 篇 0 票）。76 篇里 61 篇给了代码或项目页，占 80.3%。

四条线值得先看：实时交互世界模型开始强调「消费级 GPU 上跑 1080p」，Vidu S3、Seoul Drive 与 WorldRender 分别从模型家族、交通仿真、数据基础设施三个角度推进；具身智能从秀 demo 转向定考卷，LoEI 审计 24 个系统后结论是无人满足持续自主改进，ReEmbody 把跨本体数据零样本迁移到真机 78.3–85.0%；循环/重复计算成了效率新杠杆，LoopMax 用目标模型自己的浅层做投机解码拿到 9.9×；统一多模态生成则认真比较了「文本也走扩散」的收益与代价。

{{< doc_include "code/ai-daily/docs/2026-12-08.md" >}}
