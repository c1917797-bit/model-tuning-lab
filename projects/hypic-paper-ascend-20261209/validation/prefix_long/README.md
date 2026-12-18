# 长程逐项复核

仅供诊断。这些脚本不打入插件 wheel。设备入口依赖 yyp 的许可、物理卡映射、原始运行计划和在机保留的数据。其他环境需重新生成对应入口，不能复用这里的授权与调度配置。复核实际运行见[报告](../../reports/HYPIC_LONG_DIAG_030.md)。

## 对照顺序

1. 将本目录脚本复制到本次独立验证子目录，权限限制为本人。链接本机已批准的 model、manifest.json 和 active.json，运行 `python3 -B stage_aligned.py .` 注册只读观察器，运行 `python3 -B compare_long.py` 检查八道题的固定摘要。只在该次服务的 PYTHONPATH 加载观察器。
2. 通过 MAIN 队列分阶段启动，保留原始输出目录。所有启动命令使用唯一标签。设置 `YYP_MAIN_ADMIT` 指向维护者的 main_admit.py，先核对 run_long.sh 的计划路径、截止和映射。历史 A 与 B 首轮曾直接使用同一底层 main-device-stage.sh，后续使用队列。A 的参数形式为 `bash run_long.sh A hauto-A-TAG`，B 的形式为 `bash run_long.sh B hauto-B-TAG --site "$SITE"`。B 的 site 同级 wheels 目录保留原始 wheel，核对散列和安装文件。
3. 在初始目录启动 dev1 B 和独立原生 A。dev1 B 依次运行整段旁路、冷建档、热命中和并发，A 用 16384 的原生分块运行独立单题和并发。运行 `python3 -B audit_long.py "$B1" "$A1"`。输出记录差异，退出 0 仅说明证据完整。
4. 运行 `python3 -B stage_aligned.py "$NEW2"`，在新目录链接同三份在机文件并复制 run_long.sh。换用 dev2，B 的原生阈值与 A 一致，使用 aligned 开关。先做冷、热和自由并发，再用带 salt 的原生旁路核对其余七条串行题。执行 `python3 -B audit_aligned.py "$B2" "$A1"`。旁路须经调度回执确认，不能冒充独立进程。
5. 运行 `python3 -B stage_cohort.py "$B2" "$NEW3"`，链接相同在机文件。A3 独立原生服务重算八次首块，按 B2 首次出现的行分组放行后缀。只导出 geometry.json 中的题号，A 不读取候选答案。执行 `python3 -B accept.py "$B2" "$A3"`。逐行核实相同的采样计算排布、全部 HTTP token 和结束方式，另对前五步的 logits 摘要及第 30 题的边界状态作额外检查。任何一项不匹配均非零退出。原始并发结果继续保留。
6. 运行 `python3 -B stage_release.py "$B2" "$NEW4"`，链接相同在机文件。用 dev3 对相同分组做回归，执行 `python3 -B accept.py "$B4" "$A3"`。该回归复用 A3，只含第 30 题冷、热和八路命中，串行样本数单列。所有阶段检查组锁、退出码、服务 PID 和文件清单。对未绑定的 wheel 需单独核对新源码和散列，禁止跳过校验。

## 证据范围

只有首次五步记录了实际采样 ID 与完整 logits 的摘要。长程以服务端 HTTP 生成 ID 序列和结束原因、四秩逐步调度为准。A 的内部行通过题目摘要及首次出现顺序关联，B 另外核对真实请求 ID。第 30 题额外采集四秩全部层的预填充结束状态。每次 B 命中逐秩回读所有恢复行并比对。原始内容和张量保留在授权机器。观察器不参与公开性能计时。
