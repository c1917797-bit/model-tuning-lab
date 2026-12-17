# 已收尾的独立 GDN 图回放三轮配对

yyp · 2026-12-17 · [独立回放源码](../monkeypatch/) · [先前长程资格](GDN_DECODE_REPLAY.md)

**整模输出吞吐三轮配对中位改善 +10.43%，三轮平均改善 +10.76%。未达到 15% 的任务精度启动条件。** 这是先前已启动的原生 GDN 解码层命令回放实验。整个实验没有加载 hypic_ascend，没有跨位置文档复用、BOLE 或 DeltaLog。结果不能归入 HYPIC，也不能证明历史 +38.04% 在 0.30 重现。

## 三对实测

| 轮次与顺序 | 输出 tok/s | 平均 TTFT 秒 | 平均 TPOT 毫秒 | 平均 E2E 秒 |
|---|---|---|---|---|
| A1 → B1 | 109.94 → 121.41 (+10.43%) | 49.297 → 49.339 (+0.09%) | 178.99 → 148.35 (-17.12%) | 140.76 → 125.15 (-11.09%) |
| B2 → A2 | 109.33 → 121.84 (+11.45%) | 49.447 → 49.275 (-0.35%) | 178.21 → 148.77 (-16.52%) | 140.51 → 125.30 (-10.83%) |
| A3 → B3 | 111.18 → 122.73 (+10.40%) | 49.372 → 49.364 (-0.02%) | 176.93 → 147.89 (-16.42%) | 139.78 → 124.93 (-10.62%) |
| 算术均值 | 110.15 → 122.00 (+10.76%) | 49.372 → 49.326 (-0.09%) | 178.04 → 148.34 (-16.68%) | 140.35 → 125.13 (-10.85%) |

表内均为原生 A → 独立回放 B。每轮变化为 100 × (B/A − 1)，时延负值为好，末行变化先逐对计算再取平均。审计 JSON 的 improvement_pct 字段按正值代表改善，时延符号与表内相反。主指标按预先冻结的配对变化中位数判定。TTFT 中位变化 -0.016%，TPOT -16.52%，E2E -10.83%。首轮 TTFT 有轻微回退。样本量和原生自身波动不足以证明 TTFT 改善。

每次启动全新服务，先两条预热，每条 32768/512，再经原始 32 线程屏障一次放行 32 条。计量吞吐为 16384 除以最早提交到最后完成的墙钟秒数。时延逐请求再平均，按冻结客户端与验证程序从流式事件重算。无额外预热、无顺序干预、无采样钩子、无 profiler、无逐值双算。六个服务的两条预热加计量共 204 份原始响应全部核验。

## 哪部分时间发生了变化

| 轮次 | A → B 总墙钟秒 | 含预填充节约秒 | 满批解码节约秒 | 其他解码节约秒 | 未分配节约秒 | 第五个满批步 B 毫秒 | 到 +15% 尚需节省秒 | 到 +38.04% 尚需节省秒 |
|---|---|---|---|---|---|---|---|---|
| 1 | 149.03 → 134.95 | -0.104 | 15.622 | -1.359 | -0.079 | 3893.71 | 5.36 | 26.99 |
| 2 | 149.86 → 134.47 | 0.074 | 15.549 | -0.395 | 0.169 | 3987.73 | 4.15 | 25.90 |
| 3 | 147.37 → 133.49 | -0.140 | 15.108 | -1.062 | -0.028 | 4025.38 | 5.34 | 26.73 |

逐类节约为 A 减 B，负数表示该项耗时增加。最后两列是固定输出量下尚需缩短的总墙钟时间，不能用作已实现的收益。各轮 均有 185 个 32 请求 × 2 行的纯解码调度步。前 4 步原生，第 5 步包括首次图捕获与常规工作，其耗时完整计入。之后稳态满批步的中位毫秒分轮为 201.62 → 95.02、202.69 → 95.05、199.38 → 94.40。含预填充区间约 91 秒，插件没有接管。第一轮即使移除原生所有满批解码耗时，按其余阶段不变估算，吞吐上限增幅 +33.65%。该估算没有把其他成本变化计入。

## 资格边界与可比性

- 用户指定以同调度原生逐项对照为长程准入。在此前两份 329、337 步实际调度下各 34/34 流输出一致，合计 69,504 次回放核验层输出、残差、所选卷积与 FP32 状态。 [原始失败及后续对照](GDN_DECODE_REPLAY.md) 保留。计时阶段不再逐值比较状态。
- 自由并发到达下按相同请求键比较，A 与 B 完整输出相同的流数和最早分歧位置分别是 A1:B1 为 19/34，首差第 30 个。A2:B2 为 24/34，首差第 136 个。A3:B3 为 24/34，首差第 136 个。相同实现之间也有变化，A1:A2 为 18/34，A1:A3 为 19/34，A2:A3 为 25/34，B1:B2 为 23/34，B1:B3 为 19/34，B2:B3 为 26/34。没有按 A/A 波动扣除错误，没有声称自由调度跨进程逐 token 一致。
- 同一 yyp 物理 2–5，TP4，Qwen3.8-27B BF16 快照 6e218df9，vLLM 0.30.0+empty 和 vLLM-Ascend 0.30.0，原生 MTP1，FP32 SSM，eager，同步调度，APC 对齐 896、实际计量前缀命中 16128，步预算 8064，显存比例 0.94。六次入口命令仅服务端口变化，运行栈与请求体逐条相同。
- 额外抽查 A2、A3、B1、B2、B3 的运行中服务进程，白名单内环境剔除插件自身路径和开关后哈希相同。A1 在增加该抽查前已退出，只有启动参数、栈、插件列表和服务收据，未补造进程观测。原始框架文件比对见下。
- 按本地 OCI 清单中 16 层顺序处理，两个安装包目录与解包镜像源文件一致，排除 Python 缓存。包目录合并指纹为 `20e330be504ab853ae7e6256e3f7a8fb69ff37b59a4d57f29dafa12223b23488`。

## 原机证据

运行目录为下节的 R，控制目录为 D。以下目录不可覆盖。

- A1 用 `hypic-t61-A1.y9Rzz2MK`
- B1 用 `hypic-t61-B1.l2n5PWat`
- B2 用 `hypic-t61-B2.R6pjpKjT`
- A2 用 `hypic-t61-A2.oqXya8l4`
- A3 用 `hypic-t61-A3.cSsTOJUz`
- B3 用 `hypic-t61-B3.HPCP064H`

- stages.json 的 SHA-256 为 `8fbb3ef7ae24072ae8e9d73071283511ba1f187c3f5c7c2b614fecc620dad594`
- manifest.json 的 SHA-256 为 `22448e37644be701cb9348fbcd9a92c3684d337a2480aef45be3558b15e98be6`
- design.json 的 SHA-256 为 `382a3db4c37b47ea17b4ffb1b352612544f76e72f219b9144f1a941daf62eb28`
- result.json 的 SHA-256 为 `09f7826e2bffba305c7b5ba1af2745f111b90ba55ef02e31c0c6477de06cb46a`
- framework.json 的 SHA-256 为 `61c56235696e703aa97fcb37eb8d1996278f3f83cb4839fcb9f40252d0cc4c63`
- parity.json 的 SHA-256 为 `b09f9cd680a048353cd1201a69770855e89109ab7cc9970d98f77c92683d388d`

## 在 yyp 重算和复跑

本插件仅依赖原生服务与其已安装的运行时。下列验证命令使用历史实验共用的测试目录，验证代码不进入 wheel。

### 同一服务栈

基准来自目标机现有 `ascend/vllm-ascend` 镜像解包环境。A、B 使用同一 Python 启动器和 vLLM console 入口。A 不把本项目代码放入推理 Python 搜索路径。B 只为本插件增加独立目录、`vllm.general_plugins` 入口、启用标记和命中日志路径。原生的 `ascend_service_profiling` 是服务自带的注册项，两边均有，未启动 profiler。

[Frozen plugin source](../monkeypatch/gdn_layer_replay.py) 的 SHA-256 为 `1b3db6e3d8a6f526aa246c1f92deba65a6203d8824b3ec9ac1600ed635599a1f`。框架不打入 wheel，测试脚本和报告独立存放。仓库安装示例只适用于已验证的版本和配置，禁用时移除启用标记并重新启动服务。该插件按模型结构读写缓存，其他模型、缓存、图模式或并行配置均须单独验证。

```bash
P=/home/chicaihong/ascend/qwen36-resume.61jWrLqC
E=$P/execution-20261202T131927Z
R=$E/continuation-7d-20261217T090302Z
N=/home/chicaihong/ascend/vllm-ascend030-runtime.ZmIQP1Jk
M=$P/model-tuning-lab/projects/hypic-paper-ascend-20261209
V=$M/validation
F=$E/qwen38-c32-frozen-tokens.json
U=$E/qwen38-v030-c32-admission.a2UKXhD5
D=$R/hypic-pairs61-v1
```

下面展示插件的打包方式。实际计时直接把相同源码和入口元数据放进独立 site 目录。运行代码不替换任何 vLLM 包文件。在有 setuptools、wheel 的兼容 Python 环境构建。

```bash
TMP=$(mktemp -d)
python3 -m pip wheel --no-build-isolation --no-deps --wheel-dir "$TMP" "$P/model-tuning-lab/projects/gdn-layer-replay-ascend-20261217/monkeypatch"
python3 -m pip install --no-deps --no-index --target "$TMP/site" "$TMP"/gdn_layer_replay-*.whl
sha256sum "$TMP/site/gdn_layer_replay.py"
```

目标服务的 vLLM 插件白名单和 B 组差异如下。只对 B 的服务子进程设置这些环境变量。不可在不同镜像上假定插件白名单相同，也不要删除原有平台入口。

```bash
BASE=ascend,ascend_kv_connector,ascend_model_loader,ascend_service_profiling,ascend_model
# A 服务使用 VLLM_PLUGINS="$BASE" 并保留原始 Python 路径
# B 服务子进程额外设置
export PYTHONPATH="$TMP/site${PYTHONPATH:+:$PYTHONPATH}"
export VLLM_PLUGINS="$BASE,gdn_layer_replay" GDN_REPLAY=1
export GDN_REPLAY_RECEIPTS="$TMP/workers"
```

### 只读复判

在不含上面服务变量的新 shell 中设置前面的路径。下列操作只读取已归档的服务文件和指标，无需重新启动模型。对应数据与大量中间张量不随仓库发布。

```bash
cd "$V"
python3 -B test_replay_pairs.py
python3 -B audit_replay_pairs.py "$D/manifest.json" "$F" "$U" | sha256sum
python3 -B audit_replay_stages.py "$D/manifest.json" "$F" "$U"
python3 -B audit_replay_parity.py "$D"
python3 -B audit_oci_frameworks.py "$N"
```

入口会从 6 臂 × 34 条请求的 HTTP/SSE 原件重算指标，按请求核验哈希、缓存命中、长度、结束状态与真实并发，并检查进程清理、调度及插件命中。隔离安装目录中仍保留最初的 `design.json`、逐臂命中、控制器事件与最终 `manifest.json`。审计通过只说明结果可复核，是否达标由报告中的性能字段另行判定。

### 用新证据目录重新运行

只限原机、原工作区和仍有授权的相同卡及运行窗口。原始请求、两份长程归档、启动器、现有运行栈和 MAIN 均为本机依赖。迁移到其他环境需重新绑定并验证。新运行使用唯一前缀，不覆盖原始数据。重连前先检查原有 MAIN、`events.jsonl` 和阶段退出码。

```bash
set -euo pipefail
cd "$V"
NEW=$(python3 -B paired_replay/prepare.py "$R")
TAG="hypic-$(basename "$NEW" | tr . -)"
for label in A1 B1; do
    O=$(mktemp -d "$R"/pair-plan.XXXXXXXX)
    QWEN_RUN_EVIDENCE="$O" ASCEND_RT_VISIBLE_DEVICES=0,1,2,3 \
        python3 -B "$NEW/run_arm.py" "$label" --plan-only
done
python3 -B observe_pair_server.py "$NEW" "$TAG" &
WATCH=$!
PYTHONPATH="$V" python3 -B "$NEW/run_pairs.py" "$TAG" "$F" "$U"
wait "$WATCH"
python3 -B audit_replay_pairs.py "$NEW/manifest.json" "$F" "$U"
python3 -B audit_replay_parity.py "$NEW"
```

`run_pairs.py` 逐臂获取 MAIN 设备锁，按已绑定的服务条件检查前一臂收据。任何异常停止后续调度。单个阶段超时后先定位已有作业，不能换一个目录重复上卡。
