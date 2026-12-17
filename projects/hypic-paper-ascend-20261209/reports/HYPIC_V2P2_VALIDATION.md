# HYPIC v2p2 在昇腾上的验证与复现

2026-12-17 复核 · [独立运行代码](../monkeypatch/v2p2/) · [历史归档和复核工具](../archive/v2p2/) · [原实验记录](../GRAPH_CAMPAIGN_REPORT_20261216.md)

## 1　结论与适用负载

**历史主结果为异步调度下 118.63 → 163.75 输出 token/s，三轮平均提升 38.04%。逐 token 无损不成立。** 选择异步是为了对齐参考服务的调度方式。同步组是关闭异步的对照。两个启动器只有 `--no-async-scheduling` 一项差异，使用同一份 HYPIC 实现。每组都与本组原生路径比较，两组不合并。异步组 API 进程与 EngineCore 均记录了 `Asynchronous scheduling is enabled`。

2026 年 12 月 15 至 16 日，yyp 的四张 910B4 上，同一份 16,384 token 文档在不同位置被复用。每个计时请求跳过 16,376 行预填充。开启原生前缀缓存后，同步调度每轮吞吐增加 35.00% 至 35.21%，异步增加 37.85% 至 38.33%。12 月 17 日按 480 条原始请求、两份资格回读和四个 rank 的执行记录重算。以下旧栈数据来自留存实测，本次未重新跑六轮。

| 调度 | 输出 tok/s | 平均 TTFT 秒 | 平均 TPOT 毫秒 | 平均 E2E 秒 | 各轮 P95 E2E 的均值，秒 | 40 请求墙钟秒 |
|---|---|---|---|---|---|---|
| **异步（主结果）** | 118.63 → 163.75（+38.04%） | 29.59 → 15.27（-48.38%） | 97.35 → 74.44（-23.52%） | 129.17 → 91.42（-29.22%） | 184.25 → 120.87（-34.39%） | 345.29 → 250.14（-27.55%） |
| 同步（对照） | 111.41 → 150.55（+35.13%） | 27.80 → 14.59（-47.44%） | 106.76 → 82.38（-22.83%） | 137.01 → 98.86（-27.85%） | 196.82 → 129.98（-33.96%） | 367.65 → 272.06（-26.00%） |

- 适用场景是多次用到同一份公开文档，文档前面有不同的请求内容。只有公共前缀时应先量化原生缓存已消除的工作。
- 240 对请求首 token 全部相同，完整输出完全相同的为 **0/240**。从 1 开始计数，最早第 11 个 token 分歧，各轮中位数均为 45。存在分歧时不能称为精确等价。缺少同协议原生对原生的逐 token 重跑，尚不能把所有差异归给某一算子。
- 同步版另有 1,319 道真实命中 GSM8K 的任务分数，命中片段最长仅 188 token。异步版和 16K 正文的任务精度仍待覆盖。零命中重测单列。
- **Qwen3.8-27B、0.30、原生 MTP1、32K/512、BS32 尚无 HYPIC 配对增益。** 本报告中的 +38.04% 只对应上表异步协议。

## 2　与用户提供的历史样例对照

按仓库保存的 [Hypic v0.8.5 手工穿刺样例摘要](../historical_protocol/hypic-previous-practice-reference.json) 对照。样例原件 SHA-256 为 `c07f0c5b5193377a6ad11d4519a3caf5390d3b3acece9e6e5c50a9ba3ee84504`。以摘要中的实际客户端并发为准。

| 项目 | 参考样例 | 本次 v2p2 | 目标部署 |
|---|---|---|---|
| 模型、卡和栈 | Qwen3.5-27B，910C TP2，0.23.0rc1 | Qwen3.6-27B BF16，910B4 TP4，0.23.0 | Qwen3.8-27B BF16，910B4 TP4，0.30.0 |
| 基线与候选 | 关闭前缀缓存对 HYPIC-only | 两臂均开 APC，无 MTP，B 加 HYPIC | 两臂均保留原生 MTP1 和通用优化 |
| 输入 / 输出 / 并发 | 32768 / 1024 / 16 | 32768 / 1024 / 16 | 32768 / 512 / 32 |
| 输出吞吐 | 102.27 → 141.63 tok/s，样例报 +38.5% | 两种调度分别三轮，见上表 | 单独验收 |
| TTFT / TPOT / 批耗时 | -46.6% / -18.4% / -27.8% | 异步 -48.38% / -23.52% / -27.55% | 另报 E2E |
| 质量 | NIAH+ 持平、LongBench v2 +1.05 pp、GSM8K -0.17 pp | GSM8K 的两种协议见第 5 节 | GSM8K、HumanEval、MMLU |

早期文档还引用了 +36.07%，来源口径与上述样例摘要不同。本报告按可定位的样例两臂原数列示，不以两种历史百分比计算跨环境胜负。关闭 APC 的对齐尝试在 30,000 与 34,816 两种步预算下仅 20/40、32/40 命中，均缺少部分请求的回执，资格失败，未进入三轮。不能据此推算无 APC 的收益。

## 3　测量方法与机制

A 为同一服务内的原生计算路径，B 为带命中参数的 HYPIC 路径。服务进程已注册插件，所以该比较能衡量激活路径增量，无法扣出安装插件对整个服务的常驻开销。独立无插件服务的开销需另作控制。每个调度版本单独做资格轮，正式计时在同一服务交替 A→B、B→A、A→B。每臂重置 APC 并预热同一前缀。B 另计一次正文构建。资格轮开启回读，计时轮关闭重回读并保留实际命中与图回放证据。

1. 生成器固定 3,072 token 相同前缀、变化的引导文本、16,384 token 共用正文和问答后缀。清单含 41 个放置位置。计时用索引 1 至 40，起点 3,264 至 5,760，每次加 64。每臂 40 请求、并发上限 16，温度与 seed 为 0，忽略 EOS，固定输出 1,024，合计 40,960 个输出 token。清单中的额外 warmup 不能加进计时分母。
2. 原生 APC 每条命中 3,072，余 29,696。B 预先在四个 rank 建立正文缓存，重算 8 个边界 token，跳过 16,376 行，相当于原生剩余预填充的 55.15%。仍需处理其余上下文、提交状态并原生解码。单请求节省行数不直接等于墙钟收益。
3. HYPIC 复用全注意力的 K/V 与 GDN 摘要，在新位置处理边界与后续状态。原生图只覆盖 decode。此前 padding 导致真实请求行与补齐行混淆，v2p2 分开验证真实行与物理形状。减少混合批中的预填充可缩短解码等待。现有记录不能证明单个 decode 算子快了同样比例。
4. 每轮输出吞吐取输出 token 总数除以末请求结束减首请求发出。TTFT 从发出到首 token。TPOT 取末 token 与首 token 间隔除以 1,023。E2E 从发出到响应结束。延迟先逐请求算再平均，P95 取排序后第 38 条。变化率为 100 × (B/A − 1)，各轮等权，先计算变化率再平均。吞吐正值、时延负值为改善。三轮反映重复性，不宜据此给出生产流量置信区间。

## 4　逐轮数据

每个箭头均为 A → B。冷构建单列，单位为秒。其余时间以表头为准。

| 轮次 | 先后 | 输出 tok/s | TTFT 秒 | TPOT 毫秒 | E2E 秒 | P95 E2E 秒 | 批墙钟秒 | 构建秒 |
|---|---|---|---|---|---|---|---|---|
| 异步 1 | A→B | 118.58 → 163.56 | 31.07 → 15.78 | 95.68 → 74.05 | 128.95 → 91.53 | 181.02 → 119.40 | 345.41 → 250.43 | 3.875 |
| 异步 2 | B→A | 118.65 → 164.12 | 28.84 → 15.09 | 98.18 → 74.39 | 129.28 → 91.19 | 185.88 → 121.35 | 345.23 → 249.57 | 3.827 |
| 异步 3 | A→B | 118.65 → 163.55 | 28.85 → 14.93 | 98.17 → 74.89 | 129.28 → 91.54 | 185.85 → 121.88 | 345.22 → 250.44 | 3.849 |
| 同步 1 | A→B | 111.39 → 150.58 | 26.97 → 13.91 | 107.65 → 83.13 | 137.09 → 98.95 | 198.39 → 131.99 | 367.72 → 272.01 | 3.907 |
| 同步 2 | B→A | 111.34 → 150.54 | 26.99 → 15.14 | 107.76 → 81.76 | 137.23 → 98.78 | 198.60 → 129.08 | 367.88 → 272.08 | 3.803 |
| 同步 3 | A→B | 111.50 → 150.53 | 29.43 → 14.71 | 104.87 → 82.25 | 136.72 → 98.85 | 193.48 → 128.86 | 367.34 → 272.10 | 3.810 |

| 轮次 | 吞吐 | TTFT | TPOT | E2E | P95 E2E | 批墙钟 |
|---|---|---|---|---|---|---|
| 异步 1 | +37.93% | -49.21% | -22.61% | -29.02% | -34.04% | -27.50% |
| 异步 2 | +38.33% | -47.67% | -24.23% | -29.46% | -34.72% | -27.71% |
| 异步 3 | +37.85% | -48.25% | -23.72% | -29.19% | -34.42% | -27.46% |
| **异步均值** | +38.04% | -48.38% | -23.52% | -29.22% | -34.39% | -27.55% |
| 同步 1 | +35.18% | -48.41% | -22.78% | -27.82% | -33.47% | -26.03% |
| 同步 2 | +35.21% | -43.91% | -24.13% | -28.02% | -35.01% | -26.04% |
| 同步 3 | +35.00% | -50.02% | -21.57% | -27.70% | -33.40% | -25.93% |
| **同步均值** | +35.13% | -47.44% | -22.83% | -27.85% | -33.96% | -26.00% |

按每 40 条额外计入一次隔离构建，用 A 墙钟除以 B 墙钟加构建耗时之和重新计算，同步约 **+33.25%**，异步约 **+35.94%**。这是摊销估算，未计模型启动、首次图捕获、并发建缓存和驱逐。未测命中率变化曲线。不能按命中率线性外推。

## 5　质量、正确性与反例

| 协议 | 原生 | 候选 | 候选减原生，百分点 | 相对变化 | 可判定范围 |
|---|---:|---:|---:|---:|---|
| 普通 GSM8K，C16，零命中 | 1271/1319 | 1266/1319 | -0.3791 | -0.3934% | 95% 区间下界 -1.00397 pp，低于 -1.0 pp，保留失败 |
| 同一普通协议，C1，零命中 | 1268/1319 | 1268/1319 | 0 | 0% | 1319 条响应哈希相同，验证确定性 |
| v012，C16，同服务逐题配对，实际命中 | 1243/1319 | 1249/1319 | +0.4549 | +0.4827% | 95% 区间约 [-0.313, +1.223] pp，p≈0.34 |

普通协议按历史评分器取答案。C16 原生重跑得 1264，较 1271 低 0.531 pp，表明批组成噪声值得追查。C1 无热路径计算，不能用它覆盖 C16 结果。命中协议用 v012 提示、`####` 评分、每题先构建再命中，关闭思考，正常 EOS，最多 1,024 token。1,319 题中 17 题由错转对，11 题由对转错，264 条文本相同。命中片段最短、中位、最长为 23、57、188，扣掉接缝后跳过 15、49、180 行。尚无 16K 正文的同协议任务结论。两种 GSM8K 提示和评分器不同，只能在同一行配对。

图回放、每层状态回读、首个原生解码交接、任务得分和逐 token 一致性是五个不同问题。本次资格回读每组 40 × 4 × 64 = 10,240 行，计时每轮 40 × 4 = 160 条命中，覆盖 48 层 GDN 与 16 层全注意力。它们能证明确实走到候选并交接，不能单独推出模型输出无损。

## 6　运行环境和交付边界

| 项目 | 复现配置 |
|---|---|
| 设备 | Linux arm64，4 × Ascend 910B4，32 GiB/卡，物理 2–5 映射进程可见 0–3，TP4，PP1 |
| Qwen3.6-27B | BF16，修订 `c53c4820996523bb6413f1002e24c5dfb0bad548`，15 个权重分片。配置、tokenizer、索引摘要见 [复现入口](../archive/v2p2/reproduce.py) |
| 运行栈 | Python 3.12.13，CANN 9.1.0，torch 2.10.0+cpu，torch_npu 2.10.0.post4，Transformers 5.5.4，vLLM 0.23.0+empty，vLLM-Ascend 0.23.0。torch 的版本标签来自镜像，实际 NPU 由 torch_npu 执行 |
| 服务 | 无投机解码。max_model_len 34816，max_num_batched_tokens 30000，max_num_seqs 16，显存比例 0.9，Mamba 状态 FP32，align，块 1536，分块预填充 |
| 图 | 预填充 eager，FULL_DECODE_ONLY，mode 0，捕获大小 1、2、4、8、16，enable_sp=false，profiling 关闭 |
| 缓存 | 性能 1 个正文，最大 16,384 token，缓存上限 1,536 MiB。任务验证 16 个正文，并发 16 |
| 软件来源 | `quay.io/ascend/vllm-ascend@sha256:471744200c5d0c768c1f6c6a6816dcae0fd551de2487d4d129b6fb750024ce6a`，使用 arm64 子镜像。配置摘要 `660ce23a83574fdcd28ba126b07615829c06770c06fbdf6533f03cc4d90acdb1` |

运行目录只有 9 个 Python 模块与 `pyproject.toml`。打包版本号 2.2.0 对应实验名 v2p2。服务通过 `vllm.general_plugins` 注册 `hypic_paper_ascend = vllm_hypic_plugin:register`。未指定 `HYPIC_WORKER_CONFIG` 时直接返回。启动器按输出目录生成配置和临时注册信息，归档中临时分发名的 0.1 只是注册元数据。

**仅安装 wheel 不会自动识别所有普通请求。** 旧实现要先用 `hypic_mode=warm` 发布正文，再通过 `vllm_xargs` 提供 `hypic_case_id`、`hypic_probe_id`、`hypic_segment_start`、`hypic_segment_length`。每次 warm 要核对四个 rank 的正文摘要。参考 [客户端](../archive/v2p2/worker/benchmark_http.py) 和 [启动器](../archive/v2p2/worker/run_vllm_hypic_activation.py)。单独安装时必须隔离环境，避免全局同名模块遮蔽。复现入口直接使用交付的九个文件，不需全局安装。

## 7　从干净检出开始复现

下面命令在 Linux Bash 中执行。运行脚本、资格判定、数据生成和只读审计均在归档中，不会打入 wheel。模型、镜像、评测数据和原始输出需有本地使用权限。不要将个人凭据、私有权重、原始张量或历史调度授权复制进仓库。

### 7.1　检出与软件检查

```bash
set -euo pipefail
git clone --single-branch --branch work/qwen36-yyp-maintainer-resume-20261202 \
  https://github.com/c1917797-bit/model-tuning-lab.git
cd model-tuning-lab
git rev-parse HEAD
git merge-base --is-ancestor 84c82e85993417da6a450e9d3220255da7667849 HEAD
bash scripts/validate-mst.sh
P="$PWD/projects/hypic-paper-ascend-20261209"
AR="$P/archive/v2p2"
CODE="$P/monkeypatch/v2p2"
TMP=$(mktemp -d)
export PYTHONDONTWRITEBYTECODE=1
(cd "$AR" && sha256sum -c SHA256SUMS)
for test in "$AR"/worker/check_*.py; do python3 "$test"; done
```

这一步只验证源文件、缓存管理、图回执约束和质量分组。要单独检查 wheel，在带有 setuptools 与 wheel 的隔离 Python 中执行以下命令。装到临时目录避免干扰服务。

```bash
cp -R "$CODE" "$TMP/code"
python3 -m pip wheel --no-deps --no-index --no-build-isolation "$TMP/code" -w "$TMP/wheels"
python3 -m pip install --no-deps --no-index --target "$TMP/site" "$TMP"/wheels/*.whl
env -u HYPIC_WORKER_CONFIG PYTHONPATH="$TMP/site" python3 - <<'PY'
from importlib.metadata import entry_points
from vllm_hypic_plugin import source_hash
ep, = [e for e in entry_points(group="vllm.general_plugins") if e.name == "hypic_paper_ascend"]
assert ep.load()() is None
assert source_hash() == "dae86ca2485975d029d5adf62c30f03a638386ec00b9abc78a0352b2f2521ae8"
print(ep, source_hash())
PY
```

### 7.2　准备运行时与数据

原机可直接使用下列路径。异机需在可写的独立副本中准备相同布局，再替换变量。驱动来自宿主机。先核对 `npu-smi info`、可见设备映射、驱动与镜像兼容性及磁盘余量。不得沿用旧锁、旧窗口或其他进程的 PID。

```bash
ROOT=/home/chicaihong/ascend
RT="$ROOT/qwen36-runtime.q0sIxomo"
MODEL="$RT/model"
EXEC="$ROOT/qwen36-resume.61jWrLqC/execution-20261202T131927Z"
ASSETS="$EXEC/public-qwen36-task-assets.963iEu1t/assets"
PY="$RT/exact-image-python-canonical-v1"
VA="$RT/rootfs/vllm-workspace/vllm-ascend/vllm_ascend"
export TORCH_DEVICE_BACKEND_AUTOLOAD=0
```

异机从第 6 节镜像提取 arm64 文件系统为 `$RT/rootfs`，保存对应原始 OCI config blob 为 `$RT/image-config.json`，不要重排 JSON。用核验过的模型快照准备 `$MODEL`，复核权重清单。将归档里的 `exact-image-python-canonical-v1` 以可执行方式复制到新运行时根目录，确保 `image-extracted.txt` 记录了解包完成状态、`native-bin/npu-smi` 指向本机工具、`native-libs/libbz2.so.1.0` 指向镜像的同名库。该启动器以解包目录为基础解析镜像依赖。其他布局需先适配路径。仓库不包含完整 OCI 或驱动。

历史运行时有一处本地修复，去掉 `_use_aclgraph` 中必须启用 VLLM_COMPILE 的额外条件。**只在独立的 0.23 副本** 且旧哈希完全吻合时才应用下列差异。已修复环境只读核对。0.30 不适用。

```bash
runner="$VA/worker/model_runner_v1.py"
case "$(sha256sum "$runner" | cut -d' ' -f1)" in
  68c227842c63eda95108358f6fe50fb09585cab7275d8eae0ebb381753dc5405) ;;
  94d75dbeb5d23ab5b383cdc69114167392b967994bb21342cf748b733ba9a968)
    (cd "$VA" && git apply --check "$AR/runner-023.diff" && git apply "$AR/runner-023.diff") ;;
  *) echo "unexpected runner" >&2; exit 1 ;;
esac
"$PY" "$AR/make_tp4_fixture.py" --tokenizer "$MODEL" --output "$TMP/screen.json"
COMMON=(--runtime "$RT" --model "$MODEL" --manifest "$TMP/screen.json")
python3 "$AR/reproduce.py" check "${COMMON[@]}"
```

预期重新生成的 41 条清单 SHA-256 为 `82b82a0bf20f1838735983bd5f43216daeb203f72f5288e6c9c0dba481182932`。本次已按原 tokenizer 重建并逐字节对比。check 检查镜像配置、模型元数据、源码、两份 launcher 和算子依赖，不能替代分片全量校验及设备测试。

### 7.3　独占四卡后先资格、再计时

`MAIN` 指向当前环境已授权的四卡调度入口。其接口为接收一个阶段名和命令，检查主机、时限、锁与外部进程，创建唯一输出目录并向子进程设置 `QWEN_RUN_EVIDENCE`，打印 `evidence_dir=绝对路径`，退出后写 `exit_code`。以下命令适配原机该接口。换机时必须接入当地调度器，先确认物理 2–5 对应逻辑 0–3。服务仅监听回环地址，使用开发接口重置前缀缓存，禁止暴露公网。

```bash
: "${MAIN:?set MAIN to the active TP4 owner script}"
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3
unset HYPIC_WORKER_CONFIG VLLM_PLUGINS
schedule=async
bash "$MAIN" "hypic-$schedule-qual" python3 "$AR/reproduce.py" qualify \
  "${COMMON[@]}" --schedule "$schedule" | tee "$TMP/$schedule-qual.log"
Q=$(sed -n 's/^evidence_dir=//p' "$TMP/$schedule-qual.log")
test "$(cat "$Q/exit_code")" = 0
bash "$MAIN" "hypic-$schedule-pairs" python3 "$AR/reproduce.py" pairs \
  "${COMMON[@]}" --schedule "$schedule" --proof "$Q" | tee "$TMP/$schedule-pairs.log"
T=$(sed -n 's/^evidence_dir=//p' "$TMP/$schedule-pairs.log")
python3 "$AR/audit_pairs.py" "$Q" "$T" "$MODEL"
```

复核同步对照时另设 `schedule=sync` 并从资格轮重做，禁止复用异步证明。末行需为 `verified_timing=true`。检查源码、同调度启动器、清单、资格回读、时序、三对交替与两臂 APC，按请求重算吞吐和时延。首差字段为从 1 起算的位置，空值表示整串相同。超时先查 owner、服务进程启动标识和退出回执，不要重提相同作业。

### 7.4　重建历史命中质量实验

仅复现旧版 GSM8K 时执行。原资产目录需有 `PUBLIC_ASSETS.json`、`frozen-qwen36/GSM8K.original-prompts.json`、`frozen-qwen36/GSM8K.rows.json` 和 `official/gsm8k/test.jsonl`。缺少原始提示时不可换模板冒充同一协议。

```bash
python3 "$AR/worker/make_hypic_task_manifest.py" --asset-root "$ASSETS" \
  --model-root "$MODEL" --max-tokens 1024 --output "$TMP/gsm.json"
bash "$MAIN" hypic-sync-quality python3 "$AR/reproduce.py" quality \
  --runtime "$RT" --model "$MODEL" --manifest "$TMP/gsm.json" --schedule sync
```

本次重建的 GSM8K 清单与历史 SHA-256 `1cfa08f53107fb39d3e2016cb8784de36235169f42851f2853cf9b04d6de21ac` 一致。核对 `task-protocol.json`、`scored-task-rows.jsonl`、`task-receipts.jsonl`、`task-comparison.json` 与 exit。普通零命中对照另用 [历史评测器](../historical_protocol/hypic_quality_eval.py)，两臂分别重启服务，普通请求不携带 HYPIC 参数。将 `C` 设为 16 或 1，服务端上限保持 16。原生关闭插件，候选按资格轮配置加载，确保每臂使用独立输出目录。

```bash
python3 "$P/historical_protocol/hypic_quality_eval.py" --dataset gsm8k \
  --data "$ASSETS/official/gsm8k/test.jsonl" --base-url "http://127.0.0.1:$PORT" \
  --model qwen36-27b --output-dir "$OUT" --run-id "$RUN" --concurrency "$C" \
  --max-out-len 1024 --seed 0 --timeout 600 --retries 2
```

这里的 PORT、OUT、RUN 来自各自已启动的服务和新作业。普通协议的停止词含 Question，不能与热路径评分合并。新栈精度测试仍受第 9 节的性能门槛约束。

## 8　历史证据与失败排查

原机保留目录为 `$EXEC/continuation-48h-20261215T074500Z`。下列摘要均为 SHA-256。原始请求、日志和逐层张量没有提交 Git。异机能用相同源码与授权数据重新生成新证据，计时新文件含时间戳和 PID，不能要求新摘要与历史摘要一致。

| 判断 | 原机相对路径 | 核验对象与摘要 |
|---|---|---|
| 主结果资格 | `hypic-graph-async-qual-v1.CyvJOW8w` | screen-receipts.jsonl · `8616e53ce5d2b1d2338e2609515945a386fc19dcab2d3eea508f1563a91a9256` |
| 主结果三轮 | `hypic-graph-async-three-pairs-v1.orDrlR2X` | screen-repeated-summary.json · `9d736221c8267919f1aca7d55cb28b1cc179b326b93db3077cad6407f972ed2a` |
| 同步资格 | `hypic-native-decode-graph-qual-v1.es9VQdrV` | screen-receipts.jsonl · `308be6d984709bc443da2a69f6d7b3a157b3a27c6ede8887cc7fe36c9968974e` |
| 同步三轮 | `hypic-native-decode-graph-three-pairs-g1.Xc1q7Qi4` | screen-repeated-summary.json · `69bde773816ee8de4b829115c4ccb1781ecb823ed12173139895c668c0206ed6` |
| 热路径质量 | `task_quality_graph_result.json` | `dbf48232da5e7c29634ad30ad598d9a23435068797b9c7c85160e288b2b64c66` |
| 普通 C16 | `quality_gate_graph_result.json` | `b27b29ce8088dde546a5084a18a255d1415c2cb95d4b8cfa5ef3294b764fa228` |
| 普通 C1 | `quality_gate_graph_c1_result.json` | `368614a5dd5bef30a6901cef42d8290b3ad395ecc6703ed6fcfec84a868caa8d` |

原机只读复算主结果，无需占卡。

```bash
D="$EXEC/continuation-48h-20261215T074500Z"
python3 "$AR/audit_pairs.py" "$D/hypic-graph-async-qual-v1.CyvJOW8w" \
  "$D/hypic-graph-async-three-pairs-v1.orDrlR2X" "$MODEL"
```

| 现象 | 处理与停止条件 |
|---|---|
| 发现入口但没有命中 | 核对四份 worker 注册与 warm 回执。确认请求正文逐 token 一致、位置参数正确、同一步容纳正文和边界。无命中只记回退 |
| runner 哈希不符 | 比对实际加载文件与第 7 节的补丁前后哈希。不要删除防护或改成接受任意文件 |
| 异步与同步资格混用 | 单独生成资格轮。启动器摘要分别为 `823834bf…` 与 `3d16eb74…`，详见 SHA256SUMS |
| 调度步被拆开或图回放证据不足 | 保留失败请求，核对每个 rank 的真实行、补齐行和块边界。缺一条应有回执就停止计时验收 |
| 需要回滚 | 结束本轮所有者管理的服务，清除 HYPIC_WORKER_CONFIG 和候选入口，恢复原 PYTHONPATH 与 VLLM_PLUGINS，使用未改动的原生镜像重启。不要终止其他作业 |

## 9　Qwen3.8 目标部署的独立结论

目标为 BF16、物理 2–5、TP4、vLLM 0.30.0+empty、vLLM-Ascend 0.30.0、torch_npu 2.10.0.post7、Transformers 5.14.1、原生 qwen3_5_mtp 一枚草稿。模型修订 `6e218df9`。保持 eager、无异步调度、分块预填充、APC、Mamba align、FP32 状态、每步 8,064、最大序列数 32、最大长度 33,280、显存比例 0.94。以下只有原生诊断，不能拿历史异步候选与本节相除。

### 9.1　2026-12-17 原生实测

| 指标 | 原生 MTP1 本轮 | HYPIC + MTP1 | 增量 |
|---|---:|---|---|
| 输出吞吐 | 107.44 tok/s | 未取得资格 | 未测 |
| 平均 TTFT | 49.327 秒 | 未测 | 未测 |
| 平均 TPOT | 187.562 毫秒 | 未测 | 未测 |
| 平均 E2E | 145.172 秒 | 未测 | 未测 |
| P95 E2E | 152.119 秒 | 未测 | 未测 |
| 32 条总墙钟 | 152.492 秒 | 未测 | 未测 |

运行时间为 13:06:34 至 13:13:03 UTC。2 条串行预热、32 条计时，全部 HTTP 完整结束，固定输出 512，计时共 16,384 token。实测最大在途为 32，原生日志中有 185 个纯解码步含 32 条请求、64 个生成行。TPOT 用首尾含 token 的 SSE 事件间隔除以 511。E2E 从提交到收到结束事件。服务退出码和调度退出码均为 0，进程组无残留，物理 2–5 均显示无运行进程。退出时 Python 资源跟踪器报告 4 个信号量与 6 个共享内存对象待清理，未把这一警告当作推理错误。

若以本轮作规模估算，吞吐增加 15% 需要达到 123.56 tok/s，整批耗时不超过 132.60 秒，净节省约 19.89 秒。正式验收必须使用每轮同期基线。单次诊断不能代替三轮。

### 9.2　原机复核与复跑

```bash
R="$EXEC/continuation-7d-20261217T090302Z"
J="$R/hypic-v030-native-c32.nRyY1PyH"
python3 -B "$P/validation/audit_native_mtp1.py" "$J" \
  "$EXEC/qwen38-c32-frozen-tokens.json" "$EXEC/qwen38-c32-tools.aMh6RApJ"
```

[复算程序](../validation/audit_native_mtp1.py) 校验独立判定器、输入和传输代码摘要，再核对 34 条请求的原始 SSE、时间戳、状态、token 数、并发与计时结果。原始请求和判定器留在授权机器。以下摘要便于跨会话核查。

- `native/NATIVE_RAW_ARM_RESULT.json` 为 `ab2699ec5da1c5f37dd8dfa8b27a6186da1a2fc312f31c09cad55c21fc6f78de`。
- `native/client/CLIENT_RESULT.json` 为 `7e8406ba90c84d93f3a716c906d1875ba88fb241e0caa25ad07c7e4308af09b7`。
- `native/client/NATIVE_ITERATION_GEOMETRY.json` 为 `8b1235257890d50e309896666ee419d0cb16419a54b6315e39b57e8f453d83d2`。

首次预检发现历史客户端改过诊断模式。保留该文件，改用摘要与原绑定完全一致的副本，重新绑定当前窗口和唯一输出目录。原机包装器 `$R/hypic-v030-native-window-v2.py` 的 SHA-256 为 `6f492dc1eb654054beb1deb432eca07f00550ad4a98696bf19b65f30dc4264b5`。它只运行原生控制组。下列原机命令仅在有效授权、设备空闲、窗口检查通过时使用，过期后需用新窗口重新绑定。

```bash
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3
unset HYPIC_WORKER_CONFIG
QWEN_RUN_EVIDENCE=$(mktemp -d "$R/hypic-plan.XXXXXXXX") \
  python3 -B "$R/hypic-v030-native-window-v2.py" --plan-only
bash "$R/main-device-stage.sh" hypic-v030-native-c32 \
  python3 -B "$R/hypic-v030-native-window-v2.py"
```

### 9.3　候选可行性

**实际输入先决定有没有可复用的正文。** [检查程序](../validation/check_qwen38_reuse.py) 对冻结文件逐个偏移比较跨请求连续 token，排除同一请求内部重复。34 条输入含 2 条预热、32 条计时，实际公共前缀 16,390，原生前缀探针复用 16,128。去掉标称 16,384 后，跨请求没有相同的连续 64 token。若只去掉实际 16,128，则尾部仍有公共内容，但没有相同的连续 512 token。对这批请求，无法靠复用彼此的 16K 后缀重现历史热负载。此检查不排除请求内重复或外部预置文档。

```bash
python3 "$P/validation/check_qwen38_reuse.py" "$EXEC/qwen38-c32-frozen-tokens.json"
```

Qwen3.8 冻结输入 SHA-256 为 `d822f49d6d28fd33dc73e0217e925518044a928a898277006b63a4ea68b3ab99`。原版 v2p2 限制无投机、最多 16 并发，且完整正文与接缝须落在同一预填充步。0.30 MTP1 的卷积状态从 3 行变为 4 行，还要区分草稿和已接受状态，保留逐层缓存复制同步、原生状态提交和混批回退。直接变更版本声明或删掉断言会破坏这些前提。

**下一次可验收的变化**应在独立的 0.30 插件中先做四 rank 命中与状态交接证明。保留现有 34 路原始输入作为主协议。额外构造有长正文复用的请求时另列场景，禁止代替主协议。原数值门槛和 34 路长程通过后，再做三轮交错配对。吞吐增幅中位数达到 15% 后才跑 GSM8K、HumanEval、MMLU 的 smoke 和 full，关思考、正常 EOS、上限 2,048。报告各任务百分点及相对损失，逐任务按冻结的相对损失 ≤1% 判定。另报 TTFT、TPOT 是否各降 10% 和 E2E。未通过前不使用“无损加速”标签。
