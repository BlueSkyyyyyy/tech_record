---
title: "AI 日报 2027-01-01：21 篇 HF Daily Papers — Agent 反改环境登顶、用失败回放教机器人、视频自评自练"
subtitle: "MetaEnv 47 票领跑，提出把环境适配给 agent；RoboITT 只重放已有失败轨迹把真机成功率从 14% 拉到 84%；webProgramBench 用 14,302 个可执行测试证明前沿模型还无法从零重建真实应用"
date: 2027-01-01
draft: false
weight: 2
series: ["ai-daily"]
tags: ["AI 日报", "系列", "论文速览", "Agent", "机器人", "世界模型", "多模态", "评测"]
categories: ["LLM算法"]
summary: "2027-01-01 的 HF Daily Papers 共 21 篇、257 upvotes：7 篇上双、8 篇不足 3 票，Top 10 占 92.6%，MetaEnv 以 47 票居首；主线是 agent 改造环境与从失败中学习、编码 agent 的真实应用验收，以及视频与推理侧的细节化省算力。"
---

01-01 这一期共 **21 篇**、合计 **257** 票，Top 10 拿走 238 票（92.6%），前三名 127 票（49.4%）。篇数不多，但机器人/世界动作模型占了前七里的四席，榜单明显被具身与 agent 霸占。

今天最值得先看三条线：MetaEnv 把「环境适配 agent」作为新的优化范式，RoboITT 从失败轨迹里同时教预防与恢复，DreamOne 用视频自评在测试时自改进；webProgramBench 与 ABForge 把 agent 评测推向跨层可执行验收与受控实验设计；Dropout Forcing、HiBlock、RII 则说明改一个训练或注意力细节就能换来长视频稳定性、跨域块大小选择与大幅抗干扰提升。

{{< doc_include "code/ai-daily/docs/2027-01-01.md" >}}
