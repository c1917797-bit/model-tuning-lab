# Qwen3.8-27B BF16 在 Ascend 910B4 上的 TP4 实验

这是 stable30 的实验源码和离线复核入口。适用范围是 vLLM 与 vLLM-Ascend 0.30.0、CANN 9.2.1、四卡 TP、稠密模型、确定性 SUM 和单批长输入。保留正式镜像。不要把本目录永久添加到服务的 PYTHONPATH。

## 从哪里读代码

|目录或入口|职责|
|---|---|
|[BUILD.md](BUILD.md)、[build.sh](build.sh)|以仓外新目录构建 Ascend C 对象、桥和隔离运行副本|
|[ascend](ascend/)、[fix](fix/)|L2Norm、GDN Gating、SSM Gather/Scatter、门控 RMSNorm、批量拷贝及 QKV。原生整批解码和较短尾段选择不同入口|
|[cross_tp_fast.py](cross_tp_fast.py)、[ahead23.py](ahead23.py)|按 O0、O1、Down0、O2、Down1、Down2 顺序提交三段异步 SUM。先等待前缀，再把下一层 QKV 或 QKVZ 投影写入最终张量。最多保留两层待完成尾段|
|[pipe_flow.py](pipe_flow.py)、[gdn30.py](gdn30.py)、[tail24](tail24/)|短段仅拆 O，保留完整 MLP。按真实宽度捕获 GDN 层图和全注意力尾段图，核对输入绑定、卷积及 SSM 状态|
|[norm30](norm30/)、[norm23](norm23/)、[n40](n40/)|5248 行选用新的双行 AddRMSNorm。1280、2560 行选用 40 个向量核的旧桥。其余形状保留已验证的舍入模式|
|[env_six](env_six/)、[six_dispatch.py](six_dispatch.py)、[six_hooks.py](six_hooks.py)|仅在实验子进程中按源码摘要拦截目标模块，记录四卡的真实调度和逐位检查|
|[bench](bench/)、[analysis](analysis/)|交错试验、逐轮审计、主机采样与 msprof 区间归因。数字后缀用于对应历史源码身份。check22、quadreceipt22 和 receipt23 保留为冻结校验契约中的源依赖|
|[history](history/)、[stage_norm](stage_norm/)、[v21tri.py](v21tri.py)|复用 v22 D 对照与逐层检查路径。禁止将失败候选改名后接回正式分支|

## 历史验收和重建的边界

历史包为 `qwen38-v30-evidence.zip`，SHA-256 为
`777accbd7968fdb392da75e273be29492b62d4b164460bc1279baa9d2cd0c124`。
原始包在 Git 外保存。历史数据是按固定种子生成的 token 序列，未使用问答质量集。
原包中 20 对计时的最低增幅为 32.808%，合并吞吐增幅为 37.602%，23,488 个输出 token 均与原生一致。
主对照已含 QKV 优化和原有整批图策略。以上衡量组合方案。独立任务质量、冷启动、服务卸载和重启均未在本实验中验收。

计算代码保留历史实现。q38fastdispatch.py 仅删除末尾一个空行，校验时单独比对原始字节。构建入口和运行封装改用显式路径。
控制代码未安装到共享镜像。移植后的脚本只做过离线检查。在新机器重建后必须重新证明源版本、设备对象、动态库加载、四卡覆盖和数值精度，不能继承历史结论。

## 隔离重放

1. 在 Linux aarch64 上按 [构建说明](BUILD.md) 准备仓外目录和精确版本的工具链。镜像运行包装器应由环境提供，并继承调用者的设备映射。准备绝对路径 `MODEL`，其中含配置、权重索引及完整权重。
2. 将已核对的历史包解压目录设为 `Q38_REFERENCE_ROOT`。它只提供工作负载、摘要和参考输出。不要执行包内代码。先核对 SHA-256。离线检查无需 NPU。
3. 单独准备与本次构建匹配的私有预检资料。运行目录下的 `results/probe14.json`、`results/fixprof/summary.json` 与 `results/r14/` 必须包含该桥的逐位探针、A/B 确认和独立 A/A 的日志、worker 收据及配置。公开提交和脱敏包都不包含它们。[gated.py](bench/gated.py) 会拒绝缺失或不匹配的资料。桥、模型路径或环境发生变化时重新生成预检，不要套用旧摘要。
4. 由共享调度器逐阶段申请四卡。每次准入只运行一项，完成或失败后核对工作进程及设备已释放，再轮转。以下为单次作业的命令。不要在未准入的登录终端直接启动。

```bash
cd "$Q38_BUILD_ROOT/runtime"
Q38_ENABLE=1 bash stable30.sh b4s
```

另外三项依次使用 b4b、b8s、b8b。脚本拒绝覆盖同名结果，失败后保留原目录。
四项完成后，在该运行目录中离线检查新结果。

```bash
python3 -B bench/check23.py --require-30 results/b4s results/b4b results/b8s results/b8b
```

新结果需要单独保留 seal、逐卡回执、激活证据和时延。前置探针和四卡原生检查缺一不可。
进程退出后移除本次临时 PYTHONPATH 和实验环境变量，以未注入实验模块的正式镜像启动原服务。回滚时复核新进程的模块来源、输出和设备占用。

## 来源与许可

[LICENSE](LICENSE) 随原 CANN 算子代码保留。[LICENSE-Apache-2.0](LICENSE-Apache-2.0) 对应显式标有 Apache-2.0 的源文件。
各文件保留其原有声明。重建需要官方 ops-transformer 源码或经校验的对象，具体提交与构建条件见 BUILD.md。
