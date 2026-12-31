---
title: "AI 日报 2026-12-29：36 篇 HF Daily Papers — 全双工语音解耦对话与后台执行、世界模型转实时流式渲染、agent 评测开始验收过程"
subtitle: "LLaDA3.0-Live 以 68 票领跑，Talker 首帧约 10ms 且把搜索/电脑操作委派解耦；GWM-Elysium-v1 63 票用状态协议把规划接进流式世界模型，接缝断裂率 17.5% 降到 0.6%；C2A-Kernel-Bench 与 TouchOrPose 等基准开始验收「过程是否可信」"
date: 2026-12-29
draft: false
weight: 3
series: ["ai-daily"]
tags: ["AI 日报", "系列", "论文速览", "全双工语音", "世界模型", "Agent", "具身智能", "评测"]
categories: ["LLM算法"]
summary: "2026-12-29 的 HF Daily Papers 共 36 篇、441 upvotes：17 篇上双、8 篇不足 3 票，Top 10 占 66.7%，LLaDA3.0-Live 以 68 票居首；主线是全双工语音把对话与后台执行解耦、世界模型用状态协议连接规划与流式渲染，以及评测从看分数转向验收过程与基线。"
---

12-29 这一期共 **36 篇**、合计 **441** 票：Top 10 拿走 294 票（66.7%），前三名 164 票（37.2%），17 篇票数上双、8 篇不足 3 票，中位数 9 票。票数分布比前一期分散，语音交互、世界模型、agent 与机器人各占一块，评测类论文明显增多。

今天最值得先看三条线：LLaDA3.0-Live、Chronicle、OMNIVIA 都在把「前台实时听说」与「后台推理/工具调用」拆成两层；GWM-Elysium-v1 用有状态协议连接 Omni Planner 与流式渲染器，Look Ahead 与 Coding-WAM 用共享预测 Brain、代码仿真孪生等中间接口连接规划和控制；C2A-Kernel-Bench、TouchOrPose、Countersign 则要求模型在剩余预算里持续优化、超过仅姿态基线、并留下可独立复核的搜索记录。

{{< doc_include "code/ai-daily/docs/2026-12-29.md" >}}
