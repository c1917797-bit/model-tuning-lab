# TokenWeave 在 Q64 的单插件诊断入口

复用[原生容量实验](../../../sparse-prefix-ascend/APC_HEADROOM_030.md)与[已验证的投影流水](PIPELINE.md)，按[本周目标](../../../../.agents/INFERENCE_GOAL.md)独立检查 65536 输入、512 输出、BS32 同时放行。只运行 B。此入口只做正确性或单轮诊断，不能作为三个正式 A/B 配对。

## 先核对可复用的证据

- 固定 yyp 的原生 `q64cap-A-natural02.yGux2Bo8`。离线检查原作业退出、控制清单、全文件清单、启动参数与模型标识，逐条重读两次预热和 32 个计量请求的 SSE、送达屏障、监控信息与完整图日志。A 台账所列 `.evidence`、`capacity_checked.json`、`stepcost64.json` 三个摘要都要一致。首轮因 SSE 首行长度失败的记录不作基线。
- [入口](q64_live.py)核对原机 `pressure02` 的 `capacity_q64.py`、`run_arm.py`、`audit_probe.py` 和原传输脚本。复用 Q64 的冻结输入、两条预热、SSE 首行 1 MiB 和总流 8 MiB 限制、并发屏障、压力采样。底层辅助器仍需检查旧 32K 模型启动模板的哈希，发送的每个请求均来自独立的 Q64 文件。两臂均为原生 MTP1、APC、FULL_DECODE_ONLY、同步调度、TP4、BF16、FP32 状态、上下文 66048、预算 8064。
- 只添加一个 `q38_weave` general plugin。用[通用入口](../mixed_q38_20261218/mp_run.py)的 stage 生成隔离目录，绑定当前代码与部署副本。verify 和 measure 对应本目录的 [verify.json](verify.json) 与 [measure.json](measure.json)。脚本支持从仓库直接运行，也支持在仅本次诊断使用的隔离目录下放入同版 `mp_run.py`、两个配置、三个插件源文件和 `q64_live.py`、`q64_audit.py`。这两个模式不得混用不同来源或版本的插件、验证器和启动脚本。
- [独立核验](q64_audit.py)从服务日志的两个预热边界识别 32 路计量阶段。原生 A 有 297 个混合步，按该次日志 272 步符合插件的行数条件。候选的混合步总数和命中形状由自己的连续日志决定，不复用这些计数。按 `7168 ≤ n ≤ 8064`、偶数行、同时有预填充与生成来筛选。预填充总行数大于预填充请求数的 256 倍可证明至少一条大于 256，否则入口拒绝无法证明的形状。允许队列等待，BS32 核对 HTTP 同时在途 32，分别报告实际在跑和排队峰值。独立重算计数器缺失保留空值。
- verify 模式逐一核对四秩日志、物理卡映射、不同工作进程、选中形状顺序、切点、每次 63 层与每层 `res2`、`norm2`、`q` 三项同输入逐位比较。第 64 层没有下一层可接续，保持原生。该模式有重复计算，报告仅列原始时间，不给加速结论。它不能替代其他中间量与状态的原始数值验收。
- measure 必须再次从已关闭的 Q64 verify 作业重算上述核验。measure 每秩只有首个接管事件，后续行数仅按日志推断资格。不能把合格步数当成实际全程接管数。报告单轮吞吐、TTFT、TPOT、E2E 的绝对差与改善百分比，以及预热和计量请求的逐 token 首差，不能据此签发整模无损。

## 校验专用时间预算

`q38tw-long03.kdcP1P7i` 在 96.53% 计量输入处触发客户端截止。32 个 HTTP 连接均建立，23 条完整，9 条超时。每秩 260 份接管记录无位差，不能替代完整通过。服务退出 0，整轮退出 1。旧版的 1710 秒从作业启动计算，传输层提前 180 秒收口，模型装载和图编译也计入这个时间。

tw44 只将校验作业的内部预算设为 2100 秒，MAIN 内的进程超时改为 2220 秒。原始客户端仍从服务就绪后至多运行 1500 秒，仍在内部截止前预留 180 秒，受真实租约约束。计时作业的超时配置不变。入口、数值判据和输出长度不变。tw44 的三个插件文件均与 32K 的 tw42 一致。

## 运行与核验

先在源码仓库执行 `python3 -B q64_tests.py`。合成夹具测试不访问设备。真实作业只在有权访问冻结输入和原始证据的 yyp 上运行。以下 `G` 为原机维护仓，`R` 为续跑目录，`D` 为其下保存原始证据的 `hypic-c16-v030.ij5eJbRr`，`S` 为本次独立的新证据目录。全部原始请求、响应与张量留在原机。确保远端入口文件为与仓库 Git 对象一致的 LF 字节。

```bash
set -euo pipefail
set -C
umask 077
cd "$G/projects/qwen36-paper-portfolio/tools/tokenweave_20261218"
mkdir -m 700 "$S"
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3
admit="$G/.agents/workstreams/qwen36-damp-ascend-20261006/yyp-device-admission/main_admit.py"
args=(--helpers "$D/pressure02" --frozen "$D/natural-q64.QArrOr70/private/frozen.json" --lists "$S")
verify=(--mode verify "${args[@]}")
python3 -B q64_live.py plan "${verify[@]}" > "$S/plan-verify.json"
```

plan 不注册设备任务。检查 `caller_env_matches_A`，实际启动时要求 MAIN 所传环境与 A 的基础环境哈希相同。先复核授权、截止、容量及卡况。每个阶段单独经 MAIN 和物理锁准入，按阶段释放。如下命令中的 `TAG` 每次必须唯一。连接中断后按该标签、启动标识与清理记录查终态，不能直接重投。

```bash
TAG="q64tw-v-$(date -u +%Y%m%dT%H%M%SZ)-$$"
python3 -B "$admit" --config "$R/YYP_LEASE_CONFIG.json" --wait-seconds 1200 tp4 "$TAG" -- \
    timeout -k 90s 2220s python3 -B "$PWD/q64_live.py" run "${verify[@]}"
owners=("$R/$TAG".*)
test "${#owners[@]}" = 1
V="${owners[0]}"
(cd "$V" && grep -qx 0 exit_code && sha256sum --quiet -c SHA256SUMS)
(cd "$V" && find . -type f -print0 | LC_ALL=C sort -z | xargs -0 sha256sum > "$S/$(basename "$V").evidence")
rc=0
python3 -B q64_live.py audit "${verify[@]}" --owner "$V" > "$S/verify.json" || rc=$?
test "$rc" = 0 || { test "$rc" = 2 && test -s "$S/verify.json"; }
```

退出 2 且输出完整 JSON 时，需查看 `first_differences` 并单列自由调度问题。预热也计入 34 条核查。与原生跨服务有差异时，即使逐层检查成功，也只能按已准许的同调度原生逐项比对条件做诊断。若出现位差、覆盖丢失、清理异常或缺件，则审计失败，不进入下一阶段。不得跳过原始长程与状态门槛。

```bash
measure=(--mode measure --verified "$V" "${args[@]}")
python3 -B q64_live.py plan "${measure[@]}" > "$S/plan-measure.json"
TAG="q64tw-m-$(date -u +%Y%m%dT%H%M%SZ)-$$"
python3 -B "$admit" --config "$R/YYP_LEASE_CONFIG.json" --wait-seconds 1200 tp4 "$TAG" -- \
    timeout -k 90s 1800s python3 -B "$PWD/q64_live.py" run "${measure[@]}"
owners=("$R/$TAG".*)
test "${#owners[@]}" = 1
B="${owners[0]}"
(cd "$B" && grep -qx 0 exit_code && sha256sum --quiet -c SHA256SUMS)
(cd "$B" && find . -type f -print0 | LC_ALL=C sort -z | xargs -0 sha256sum > "$S/$(basename "$B").evidence")
python3 -B q64_live.py audit "${measure[@]}" --owner "$B" > "$S/measure.json"
```

不要向已封口的阶段目录写入报告或文件清单。审核时用 `--lists` 指向原始清单目录，保留控制退出、独立报告、配置与脚本版本。再按本周协议判定是否具备正式配对条件。
