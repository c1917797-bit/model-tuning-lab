# HYPIC-Ascend 0.3.0.dev1 运行与验证报告

2026-12-17 · yyp · [仅运行时代码](../monkeypatch/hypic-ascend/) · [验收程序](../validation/) · [历史 v2p2 三轮结果](HYPIC_V2P2_VALIDATION.md)

**可安装、自动命中并交还原生 MTP1，未通过无损验收。** 这是用于隔离实验的开发版，默认关闭。不建议在生产或不可信多租户服务启用。没有本版在目标 BS32 上的吞吐、TTFT、TPOT 或 E2E 配对结论。以下诊断均开启逐层校验，不能当作性能结果。

## 实测结果

- 物理 2–5，四张 Ascend 910B4，容器逻辑 0–3。真实 HTTP 服务，TP4、BF16，vLLM 与 vLLM-Ascend 0.30.0、torch 2.10.0+cpu、torch_npu 2.10.0.post7。保留原生 MTP1、禁用异步、eager、APC align。模型快照用目录内配置和 tokenizer 指纹守卫。启动时另校验设备映射。权重本身不打包，配置摘要不等于完整权重哈希。
- 0.30 采用同一服务内的请求级关闭对照。原生对照经过加载插件的 worker，但不执行 HYPIC 复用。长请求之间调用本地 APC 清空接口。采样固定温度 0、seed 0、忽略 EOS。短程 8 个 token，长程 512 个 token。服务的最大序列数为 32，诊断实际并发为 1。
- 以 HTTP 返回的输出 ID 比较，位置从 1 起算。表中差异是固定位置的 ID 不同，包含前面分歧引起的后续错位，不能换算成任务准确率损失。

| 环境与输入 | 实际跳过的行数 | 首个不同位置 | 不同位置数 |
|---|---:|---:|---:|
| 0.23，Qwen3.6，无 MTP，640/8 与 688/8 | 每次 504 | 无 | 各 0/8 |
| 0.30，Qwen3.8，640/8 与 688/8 | 每次 504 | 2 | 各 7/8 |
| 两环境，各改正文末尾一个 ID，640/8 | 0 | 无 | 各 0/8 |
| 0.30，Qwen3.8，32768/512，正文取 512 | 504 | 22 | 454/512 |
| 0.30，Qwen3.8，32768/512，16K 组原生重复 | 0 | 无 | 0/512 |
| 0.30，Qwen3.8，32768/512，完整 16K 文档 | 16376 | 22 | 459/512 |

**两组长请求的配置不同**。第一组保留目标调度预算 8064 和显存利用率 0.94，首段命中后经过 8064、8064、8064、512 行原生预填充，再由原生 MTP1 接收。第二组只为让完整正文落在一次预填充内，将同组原生和候选均调至 21504 和 0.82。32K 输入相同，正文开始于位置 3264。两次原生输出逐位相同，完整文档候选第 22 个 token 开始分歧。这个对照只覆盖一条固定输入。

**独立审计**。0.23 短程核对 512 条逐层交接，0.30 每组各核对 768 条，均有四个独立 worker 进程，每个命中请求各 48 个 GDN 层和 16 个全注意力层。核对了请求 ID、层集合、读回摘要和到首次原生解码的状态链。对应服务均正常退出。进程关闭时有 Python 共享内存回收警告，作业结束后另用 npu-smi 确认设备进程。0.30 的混合批次回退只做了离线路由检查，本轮未实跑 BS32 混合调度。

**可复用的定位点**。分别比较两种预算的长请求，原生的 512 个输出 ID 全部一致。两种复用长度的候选前 119 个 ID 一致，候选之间在第 120 个位置才分开。两组原生和候选的第 22 个 ID 均为 11451 与 10661。下一次逐层定位可固定这条请求和前 21 个相同 token，在产生第 22 个 token 之前对齐原生状态、候选状态及采样 logits。

## 为什么同一包能加载，增益仍有条件

[代码提交 ae7267e8](https://github.com/c1917797-bit/model-tuning-lab/commit/ae7267e821be1cbba5caca7652b7d7c7e6a89370) 只改插件目录。[验证提交 86039030](https://github.com/c1917797-bit/model-tuning-lab/commit/8603903045582da5b90251971bed2b899f911308) 单独提供启动、原始记录审计和自动化测试。

| 部分 | 工程边界 |
|---|---|
| 安装与激活 | `pyproject.toml` 注册 `vllm.general_plugins`。默认关闭，关闭时注册函数不加载 torch。启用后只安装一次 worker 钩子，拒绝旧钩子冲突。 |
| 共用部分 | `core` 管理公开文档摘要、缓存、位置、批内压缩、GDN 状态变换、注意力 KV 写入、TP 一致决策和回读。预热文档在隔离上下文中计算，复用时重算 8 个衔接 token。 |
| 0.23 | 复用已审阅的原生 decode graph 路径和普通状态布局，不支持 MTP。未重新测历史异步 40 个请求。 |
| 0.30 | 原生调度器保留控制，只有纯文本预填充且所有请求均有合格片段时才压缩。混合调度、草稿验证与解码走原生。适配原生卷积权重打包、非零槽、MTP1 额外状态行、缓存同步和完整隐藏状态形状。 |
| 适用范围 | 只验证指定的本地 BF16 快照和两个版本的具体源码指纹。显式拒绝未审查的版本组合、量化、LoRA、跨节点传输和不同拓扑。未验证的设备和调度组合不能从版本号外推。 |

**状态交接正确与原生数值等价需要分开判定。** 位置修正和状态变换不会重建不同前文下每层的全部隐藏状态。复用片段的 K/V 及传给 MTP 的部分隐藏行来自独立预热。因此即使提交与回读一致，仍可能影响后续生成。要继续做无损优化，应在相同 token 和位置上逐层比较原生与候选的第一处分歧，分别检查 GDN、全注意力和 MTP 提议输入。现有结果不足以单独归因某个算子。

**命中也有容量条件。** 每条请求在单次预填充调用中最多复用一段完整正文，末尾需留查询行。默认校验模式会跟踪首段直至进入原生解码。8064 个调度 token 放不下一次连续复用的 16384 行。历史 38.04% 来自不同版本、模型、输出长度、异步调度和重复文档占比。此前对目标 BS32 固定输入做过独立检查，去掉实测原生前缀 16128 行后，请求间没有相同的连续 512 token。不能把合成文档替换成正式验收输入，或把 16376 行的节省直接换算成整模速度。

**未启动的验收**。原门槛保持，先做真实数值和 34 路长程逐 token 对照，再做 32K/512、BS32、相同原生 MTP1 与软件栈的三轮配对，报告每轮吞吐、TTFT、TPOT 与 E2E。达到整模吞吐提升 15% 后再做 GSM8K、HumanEval、MMLU。当前不接受为无损优化，不用历史任务分数替代本版精度。

## 留证与故障定位

- `hypic-port01.LqbJu0KR` 在 0.30 第 2 个 GDN 层发现非有限值。新包将私有卷积临时区改成非零槽，按原生 MTP1 宽度申请并只交接 Conv4 的 3 行历史。加入分段有限值检查后通过真实回读。两处一并调整，没有单独归因其中一处。
- `hypic-port02doc.8H65BjSU` 的 16K 预热成功后，原生长程对照在 0.94 下还需要 668 MiB，逻辑 0 仅余 355 MiB。缩减该诊断的 KV 预算，给两组留出相同峰值空间。每 rank 的短、长两份缓存合计 602046464 字节。
- 运行时及独立验证程序分开发布，原始输入、权重、服务日志、逐层字节记录和输出仅在 yyp 留存。目录相对于下文的 `$R`。运行目录带随机后缀，重试不覆盖原证据。[摘要清单](HYPIC_ASCEND_PLUGIN_EVIDENCE.json) 的 `evidence_sha256` 以独立判定器实际读取的一组文件为准，按路径排序，逐个追加相对路径、零字节和文件 SHA-256 原始字节再散列。
- 运行时 17 份 Python 文件逐字节比对安装版与提交版。源码合成指纹 `8ea3c0cc1f3f764ba7ce4a83ff8b1eb62b637566b421e37644f4c7d18c0631bf`。本次 wheel SHA-256 为 `7b7ed708b7983aa16b751a035ca222f72c250c3a1fede8c8ba3d8de33c48eda8`。重建 wheel 时 ZIP 时间戳可能变化，源码指纹可单独核对。
- 10 项离线测试覆盖版本冲突、关闭、重复安装、预热请求格式、公开摘要路由、精确匹配和投机边界等。另在内存中分别篡改写回摘要、解码摘要、层号、设备、请求号，独立审计均拒绝。维护者技能树校验只验证结构。

## 安装和加载

独立安装包只包含运行时代码。下列示例适用于已经配置好昇腾驱动、CANN、torch_npu、vLLM 和 vLLM-Ascend 的 Linux 推理环境。不要在 Windows 控制端启动 NPU 服务。不要把已有 v2p2 启动器叠加在插件上。

### 使用 wheel 或检出源码

```bash
# 在目标镜像的 Python 环境中执行。将 wheel 放在当前目录。
echo '7b7ed708b7983aa16b751a035ca222f72c250c3a1fede8c8ba3d8de33c48eda8  hypic_ascend-0.3.0.dev1-py3-none-any.whl' | sha256sum -c -
python -m pip install --no-deps --no-index ./hypic_ascend-0.3.0.dev1-py3-none-any.whl
HYPIC_ENABLE=0 hypic-ascend check
```

也可以从 Git 仓库根目录安装。保持已有推理栈和 setuptools>=65 环境，离线构建时还需要 wheel 构建后端。

```bash
python -m pip install --no-build-isolation --no-index --no-deps ./projects/hypic-paper-ascend-20261209/monkeypatch/hypic-ascend
HYPIC_ENABLE=0 python -m hypic_ascend.cli check
```

`check` 检查版本组合、关键源码文件指纹和入口。它不加载模型，也不能替代四卡验证。收到未审查版本、模型或源码指纹的提示时保留错误，不删保护条件。相同版本号下二次开发过的镜像可能无法通过。wheel 为纯 Python，真正执行仍依赖目标机原生算子。

### 没有原机器文件时生成公开样本

在项目目录 `projects/hypic-paper-ascend-20261209` 中执行。清单生成器沿用旧工作负载名，实际生成使用 Qwen3.8-27B 的 tokenizer。yyp 已校验结果与原始 41 条输入逐字节一致。测试选索引 1，在位置 3264 开始取 512 个 ID。

```bash
export MODEL=/path/to/Qwen3.8-27B
python archive/v2p2/make_tp4_fixture.py --tokenizer "$MODEL" --output manifest.json
echo '82b82a0bf20f1838735983bd5f43216daeb203f72f5288e6c9c0dba481182932  manifest.json' | sha256sum -c -
python - <<'PY'
import json
from pathlib import Path
case = json.loads(Path("manifest.json").read_bytes())["cases"][1]
ids, offset = case["prompt_token_ids"], case["segment_start"]
body = ids[offset:offset+512]
with open("public-ids.json", "x") as f:
    json.dump(body, f)
for name, prefix, suffix in (("auto", ids[:80], ids[-48:]), ("shift", ids[120:232], ids[-64:])):
    payload = dict(model="qwen38-27b", prompt=prefix + body + suffix,
                   return_token_ids=True, ignore_eos=True, min_tokens=8, max_tokens=8,
                   temperature=0, seed=0, stream=False)
    with open(name+".json", "x") as f:
        json.dump(payload, f)
PY
hypic-ascend digest --tokens public-ids.json
```

预期摘要为 `fefd12b75a8ada89fcc75dff39b9470aa68df06cd613b334f7a92d02c3da9b56`。启动并完成预热后，从同一目录发送两条不含 HYPIC 参数的普通请求。

```bash
for name in auto shift; do
  curl -fsS -H 'Content-Type: application/json' --data-binary "@$name.json" \
    http://127.0.0.1:8000/v1/completions
done
```

### 用自己的公开文档启用

先用服务所用 tokenizer 生成一份 JSON 整数数组，保存为 `public-ids.json`。文档只包含公开正文，不含系统指令、聊天模板和用户问题。禁止使用私有上下文做跨请求共享。把下列环境变量放在**启动进程之前**，在全新的隔离服务上操作。对应 yyp 的物理顺序为 2、3、4、5，容器内逻辑顺序为 0、1、2、3。其他获准机器按实际映射填写。

```bash
export HYPIC_PUBLIC_SHA256="$(hypic-ascend digest --tokens public-ids.json)"
test "${#HYPIC_PUBLIC_SHA256}" -eq 64
export HYPIC_ENABLE=1 HYPIC_VERIFY=1 HYPIC_PHYSICAL_NPUS=2,3,4,5
export HYPIC_RECEIPTS="$(mktemp -d)"
export VLLM_USE_V2_MODEL_RUNNER=0 VLLM_WORKER_MULTIPROC_METHOD=spawn
# 未设置 VLLM_PLUGINS 时框架自动发现入口。已有白名单时追加插件名，保留平台插件。
if [ -n "${VLLM_PLUGINS:-}" ]; then export VLLM_PLUGINS="$VLLM_PLUGINS,hypic_ascend"; fi
printf 'receipt directory %s\n' "$HYPIC_RECEIPTS"
: "${MODEL:?point MODEL at the reviewed local Qwen3.8-27B BF16 directory}"
vllm serve "$MODEL" --host 127.0.0.1 --port 8000 --served-model-name qwen38-27b \
  --dtype bfloat16 --tensor-parallel-size 4 --seed 0 --max-model-len 33280 \
  --max-num-batched-tokens 8064 --max-num-seqs 32 --gpu-memory-utilization 0.94 \
  --enforce-eager --no-async-scheduling --enable-chunked-prefill \
  --enable-prefix-caching --mamba-cache-mode align --enable-prompt-tokens-details \
  --enable-logging-iteration-details --mamba-ssm-cache-dtype float32 \
  --kv-cache-dtype auto --language-model-only --additional-config '{"enable_cpu_binding":false}' \
  --speculative-config '{"method":"qwen3_5_mtp","num_speculative_tokens":1}'
```

服务就绪后在同一主机另一个终端执行。只接受回环 HTTP 地址。预热期间只发这一条请求。

```bash
hypic-ascend warm --url http://127.0.0.1:8000 --model qwen38-27b --tokens public-ids.json
```

随后按普通 `/v1/completions` 发送 token ID 序列。先用短前缀拼接公开文档再接非空问题，保证文档能放入同一次预填充。服务端自动扫描，业务请求无需传起始位置。文本重新分词可能改变拼接处的 ID。多个公开文档可把各自摘要用逗号分隔，逐一预热。默认每个 rank 最多 4 个文档、合计 1536 MiB，上限由 `HYPIC_CACHE_ENTRIES` 和 `HYPIC_CACHE_MIB` 控制。实际还需给预热临时张量留出 HBM。未配置公开摘要时，单独启用插件不会自动选择用户数据。

- **确认加载**。新目录内 `worker-0.json` 至 `worker-3.json` 的进程、设备、版本、模型配置和源码摘要均应匹配。仅看到 HTTP 200 或平台插件 ascend 已加载还不够。
- **确认预热**。每个 `warm-*.jsonl` 对应本次摘要和请求，且 `admitted=true`。CLI 打印发送编号不代表实际写入。
- **确认执行**。`hit-*.jsonl` 必须有相同请求、位置和跳过行数。验证模式下 `rank-*.jsonl` 要包含每次命中每个 rank 各 64 层的写后回读、后续预填充和解码接收。只有生产端与消费端字节相同仍不足以证明与原生数值等价。
- **回退**。单个请求可设置 `"vllm_xargs":{"hypic_mode":"off"}` 阻止本次主动复用，已有前缀缓存可能仍然生效。完整回退和独立基线应停掉本次隔离服务，以 `HYPIC_ENABLE=0` 启动新进程并重新建立空缓存。直接撤掉临时安装目录的 PYTHONPATH 即可切回原始环境。启用过程中不要热改运行中的 worker。

## 在 yyp 重跑留证

本次安装使用了隔离目录。原始推理环境、已归档的 [v2p2](../monkeypatch/v2p2/) 和原生 worker 文件保持不变。以下是本轮路径。后续窗口只复用制品和只读计划，重新绑定当前 MAIN 目录及授权，禁止复用到期窗口、签名和 PID。

```bash
A=/home/chicaihong/ascend
P=$A/qwen36-resume.61jWrLqC
R=$P/execution-20261202T131927Z/continuation-7d-20261217T090302Z
N=$A/vllm-ascend030-runtime.ZmIQP1Jk
cd "$P/model-tuning-lab/projects/hypic-paper-ascend-20261209"
export HYPIC_SITE=$R/hypic-plugin-engineering/port02/site
export HYPIC_PLAN=$R/hypic-v030-native-c32.nRyY1PyH/native/ENTRY_PLAN.json
PYTHONPATH="$HYPIC_SITE" HYPIC_ENABLE=0 "$N/exact-image-python" -m hypic_ascend.cli check
# MAIN_ROOT 指向当前有效窗口，只有本轮窗口有效时才可用下面这行。
export MAIN_ROOT=$R
bash validation/run_yyp_plugin.sh long
# 把入口打印的 evidence_dir 绝对路径赋给 EVIDENCE，再独立复核。
python3 -B validation/audit_plugin.py "$EVIDENCE"
```

`short` 只做短程，`long` 保持原生 8064 调度预算，并跑 32K/512 诊断，`document` 将 0.30 预算提高到 21504 并将显存利用率改为 0.82 以放下完整 16K 正文，`legacy` 另起 0.23 短程。依次独占，沿用 MAIN 的锁、启动前进程检查、截止和清理。长程仅在回环诊断服务开启开发接口，用于清空 APC。独立判定器从 HTTP 输出和逐层记录重算，退出码 0 表示这些样本逐位一致，2 表示证据齐备但输出不一致，其他异常须排查。服务进程退出码 0 不等于数值通过。
