# Qwen3.8-27B BF16 · vLLM-Ascend 0.30.0 独立插件候选包

[当前验收条件](../../../../.agents/INFERENCE_GOAL.md) · [本轮记录](../../../../.agents/experiments/exp-20261223-tokenweave-wheel-smoke.yaml)

包只包含五个原始 Python 模块和 wheel 元数据。各有一个 vllm.general_plugins 入口 q38_weave，目标为 tw_live:register。Q32 取自 [S26](PAPER26.md)，Q64 取自 [S53](PAPER53.md)。两个构建的发行名和模块名相同，tw_live.py 和 vtc22.py 的内容不同。分别安装在独立路径，不能同时加入同一个进程。只在 yyp 保留插件和输入，Git 中保留构建与验证代码。尚未通过双档终验。

| 构建 | 服务上限 | wheel 文件 | SHA-256 |
| --- | ---: | --- | --- |
| Q32 | 33,280 | q38_weave-0.1-32-py3-none-any.whl | `116e451275a13d428d432ca9e2c525fcfaf3251c969cc64efb4655f58d0c89e1` |
| Q64 | 66,048 | q38_weave-0.1-64-py3-none-any.whl | `6cd56206429ec025efa5e0bdcf72b7a0f867e283ed11c15d8e6a015ac1874cd9` |

## 检查安装与加载

在 yyp 使用以下命令。已安装的 site32 和 site64 可直接使用。下列验证从 wheel 离线安装到全新目录，只检查文件和入口，不会启动推理服务。构建脚本 [wheel150.py](wheel150.py) 读取历史启动清单绑定的文件，以确定的顺序、时间和权限打包。重建时将第一个参数设为 D，第二个参数设为新的空输出目录。

```bash
set -euo pipefail
umask 077
D=/home/chicaihong/ascend/qwen36-resume.61jWrLqC/execution-20261202T131927Z/continuation-7d-20261217T090302Z/hypic-c16-v030.ij5eJbRr
P="$D/tw150-plugins.Aw2IJh4X"
cd "$P"
sha256sum --quiet -c SHA256SUMS
PY=/home/chicaihong/ascend/vllm-ascend030-runtime.ZmIQP1Jk/exact-image-python
for k in 32 64; do
    site=$(mktemp -d "$P/test$k.XXXXXXXX")
    /usr/bin/python3.11 -B -m pip --disable-pip-version-check --no-cache-dir install \
        --no-index --no-deps --no-compile --target "$site" "$P/wheels/q38_weave-0.1-$k-py3-none-any.whl"
    ASCEND_RT_VISIBLE_DEVICES="" TORCH_DEVICE_BACKEND_AUTOLOAD=0 "$PY" -B \
        "$P/probe150.py" "$site" "$P/packages.json" "$k"
done
```

两种构建均在上述镜像内成功解析入口并核对 5 个模块。pip 在主机上提示已有 cannsim 元数据无效，未改动该环境。安装检查不能证明 NPU 命中。

## 在原生服务上启用

仅在有效授权和 MAIN 准入的 2–5 卡 TP4 作业内使用。原组使用原安装的 vLLM 与 vLLM-Ascend 0.30.0，原有 VLLM_PLUGINS 保持原值。两组共同固定 MTP1、APC、FULL_DECODE_ONLY、8064 行预算、最多 32 条序列和对应档位的服务上限。B 只加插件。当前构建内含物理卡映射和版本检查，不承诺其它机器可直接使用。以下是对原生启动命令的环境增量，保留原始参数和原有依赖。在新的 B 进程中传入 k 为 32 或 64、P 为上文目录、RUN 为本次 MAIN 分配的私有空目录。不要在 A 环境执行。

```bash
case "$k" in 32|64) ;; *) exit 2 ;; esac
umask 077
mkdir -m 700 "$RUN/q38_weave"
export PYTHONPATH="$P/site$k"
export Q38_WEAVE_DIR="$RUN/q38_weave"
export Q38_WEAVE_MODE=measure
export VLLM_PLUGINS=ascend,ascend_kv_connector,ascend_model_loader,ascend_service_profiling,ascend_model,q38_weave
```

每次都使用独立输出目录，Q64 的常驻记录在同级的 q38_resident38。原机实际启动参数和插件环境分别保存在两档各自的 ENTRY_PLAN.json。隔离安装不会污染原生环境。退出 B 后重新用原生环境启动 A 即可回退。若出现版本、形状或设备检查失败，保留回执，不能通过删除保护放行。


## 32K 部署的 BS32 任务小样本

2026-12-23 UTC，原生 14:12:56–14:16:52，插件 14:43:28–14:47:20。两组均在 MAIN 下自然退出，返回码 0。使用 [S26](PAPER26.md) 的部署参数，导入 [S57](PAPER57.md) 的同一组 32 个请求，含 6 道计分题和 26 道背景题。使用实际题长，关闭思考，贪心，正常 EOS，最多生成 2,048 个 token。与固定 32K 输入、512 输出的性能测试分开。A 使用原安装，B 从 site32 将已核对的 5 个模块和 2 个入口元数据文件复制到本次隔离目录。原生共输出 10,902 个 token，插件共输出 11,181 个。

| 任务 | 原生 | 插件 | 损失百分点 | 相对损失 | 原对变错 | 输出 ID 全等 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| GSM8K | 2/2 | 2/2 | 0 | 0% | 0 | 1/2 |
| HumanEval 隔离执行 | 2/2 | 2/2 | 0 | 0% | 0 | 2/2 |
| MMLU | 0/2 | 0/2 | 0 | 基线为零，未定义 | 0 | 0/2 |

GSM8K 目录编号 0 和 MMLU 1483、1484 的输出不同。两组的两条 MMLU 回复均未匹配首行规则，保留错误，不可用零分持平证明无损。计分题有 3/6 输出逐 token 一致，含背景共 15/32 一致。四个 worker 首次投影行数均为 7,514，均有 3 步混合事件，跨四卡合计 576 次直接调用。能确认插件在该批生效，不能逐题归因或确定每个差异的成因。

[运行和核验](smoke150.py) · [逐题比对](launch150.py) · [测试](test150.py)。以下命令使用原机已关闭的回执复核，不占卡，不重复提交。

```bash
cd "$D/tw150-q32.EerJ5POh"
echo "21080dd8d7c9f09687e35cd14589b36cc4f2eff3dd312e9c3d899161823e383b  launch.sha256" | sha256sum --quiet -c -
sha256sum --quiet -c launch.sha256
echo "7467b95ab08a17929d18966c9314ebe054fd4814a9f4aec5e8d9a6c8ea23774c  compare.json" | sha256sum --quiet -c -
/usr/bin/python3.11 -B - <<'PY'
from launch150 import pair
import json
from pathlib import Path
def read(n):
    return json.loads(Path(n + ".json").read_bytes())
result = pair(read("A"), read("B"))
assert result == read("compare")
print(result)
PY
```

## 64K 部署的全量精度进度

截至 2026-12-23 14:38:32 UTC，[原队列](PAPER142.md)的前 6 片已完成逐题配对。GSM8K 总计 1,319 道，已配对 768 道，尚余 551 道。两组各答对 727 道（94.6615%），33 道解析后答错，8 道截断且未解析。原对变错 0，错误转对 0，差值 0 个百分点，相对变化 0%。两组的 278,901 个输出 token 完全一致。第 7 片原生答对 120/128，暂未计入配对结果。以上是同一 64K 服务配置下的单并发任务，实际题长没有填充到 64K，不能验证混合批。HumanEval 和 MMLU 的全量结果尚未取得。

## 剩余验收条件

[两档单轮](PAPER149.md)分别提升 10.55% 和 15.60%，足以进入任务精度验证。按 10% 计算分别还有 0.558 和 19.087 秒余量。既有自由调度长程结果只有 22/32、5/32 逐 token 一致。保留原数值门槛和所有分歧。还需完成两档任务无损、原生同调度独立重算与长程状态核验，列明自由调度结果并解决不一致。两档三轮正式配对均为 0/3。仅正式三轮增益中位数各自 ≥10% 且无损才可验收。无需继续追逐旧的 30%。
