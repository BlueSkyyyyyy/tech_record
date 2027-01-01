---
title: "AI 日报 2026-12-11：50 篇 HF Daily Papers — 代码成了通用中间表示、世界模型学会锚定、机器人靠代码省掉思维链"
subtitle: "3D Coding 用 50 个数据集/71 个 benchmark 给 3D 生成建地图；PyRUA-Coder 用代码动作 + 行级注释替掉思维链，token 省 18–45×；GoodCodeBench 揭出 90.2% 补丁过测试、51.5% 过不了可维护性 review"
date: 2026-12-11
draft: false
weight: 16
series: ["ai-daily"]
tags: ["AI 日报", "系列", "论文速览", "代码生成", "3D生成", "世界模型", "具身智能", "VLA", "agent", "harness", "视频生成", "MoE", "训练系统"]
categories: ["LLM算法"]
summary: "2026-12-11 的 HF Daily Papers 共 50 篇、991 upvotes：28 篇上双、19 篇过 20 票、10 篇不足 3 票，Top 10 占 56.3%；主线是代码成为跨模态的通用表示（3D Coding 126↑、Qwen-SVG 47↑、Code as Pixels 30↑）、世界模型开始给物体发持久锚点（Object Anchor 86↑、Worlds at Anchor 14↑、DONK 6↑），以及机器人改用代码动作替掉思维链（PyRUA-Coder 49↑ 省 18–45× token）。"
---

12-11 这一期有 **50 篇**、**991** 票。比 12-10 少 18 篇，总票数少 41 票，头部却更集中：Top 10 拿走 558 票（56.3%），榜首 3D Coding 126 票是第二名的 1.5 倍，19 篇过 20 票，10 篇不足 3 票。中位票数 13.5，说明今天没有大模型发布级别的爆点，注意力集中在几篇「给领域画地图」和「改动作接口」的工作上。

三条线值得先看：一是代码成了跨模态的中间表示，3D Coding 把几何写成程序、Qwen-SVG 把音频写成 MDCT 系数、Code as Pixels 让 coding agent 直接改像素；二是世界模型从「多给几何条件」转向「给对象一个持久锚点」，Object Anchor 把实例身份塞进 RoPE，DONK 干脆把实体状态解码成可读写的一行 token；三是机器人侧开始怀疑思维链本身，PyRUA-Coder 认为代码动作已经隐含空间与因果，显式推理可以整段删掉，换来 18–45× 的 token 节省。

{{< doc_include "code/ai-daily/docs/2026-12-11.md" >}}
