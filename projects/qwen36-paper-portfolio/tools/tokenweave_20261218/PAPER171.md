# 一个 q38_weave wheel 支持两档部署

[完整验证与复现](../../reports/Q38_WEAVE_VALIDATION.md) · [用户安装入口](../../plugin/q38_weave/) · [证据](../../../../.agents/experiments/exp-20261224-tokenweave-unified-plugin.yaml)

2026-12-24，yyp 原安装版 vLLM、vLLM-Ascend 0.30.0。将两档的共同代码收敛到一份 Python 包中，模型服务读取自身配置，不需要用户选择构建。明确启用 `q38_weave` 才接管。

| 配置 | 入口注册 | 权重常驻 | VTC 形状保护 |
| --- | --- | --- | --- |
| 33280 | measure 和 verify 通过 | 关 | 通用检查 |
| 66048 | measure 和 verify 通过 | 开 | 额外限制已验证形状 |

使用同一份 wheel，SHA-256 为 `044e89aa4dc2560a439ba56ce3a42407fe512e59d096008b9c1d5e8c37f1792f`。yyp 的 `tw171-wheel.YYxI0pgH` 保存独立安装副本、四份检查日志和清单。对照 [check171.py](check171.py) 复核。检查使用真实插件元数据、Worker 和 Runner 类，构造与两档服务一致的配置字段，替换设备初始化函数，不调用模型。另验证禁用、重复注册及拒绝进程内切档。未触发权重加载、GDN 或 TP4 计算。历史服务没有换包。

本地 146 项测试通过。两档历史交付的源码与 wheel 原样保留。历史单轮收益、两项全量精度、在跑的 MMLU 均属于 0.1。0.2.0 需独立证明长程、数值、状态与实机收益。
