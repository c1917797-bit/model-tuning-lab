# 离线生成 Ascend 换模审核草案

[生成器](../scripts/switch_ascend_review.py)把原始工单、镜像清单和独立报价整理成 [派发协议](SWITCH_LARGE_DISPATCH.md)要求的 `switch-large-dispatch/v1`。可在没有设备和推理框架的主机上运行。它只生成草案，不签发审批、租约或上卡指令。

## 先准备审核材料

从两个本地模型目录开始时，按[双端接入](SWITCH_ASCEND_ONBOARD.md)准备未计价的 `case`、`old` 和候选配置。旧模型最优配置另按[同模型历史回放](SWITCH_ASCEND_INCUMBENT.md)确认。

首次接入尚无完整性能历史时，按[独立四档校准](SWITCH_ASCEND_CALIBRATION.md)单独冻结、授权和计量每一臂。已有同一组合的正式四段原件时，可按[已结算历史报价](SWITCH_ASCEND_QUOTE.md)重算。两条路径都要求独立审核旧最优依据，均不签发正式派发许可。

| 输入 | 来源与约束 |
|---|---|
| `--case`、`--catalog` | [新旧模型接入](SWITCH_LARGE_PAIR.md)的目标工单和实现目录。两端权重、分词器、版本须已绑定。工单不带报价册、画像或租约摘要。 |
| `--old`、`--old-best-evidence-sha256` | 同硬件的旧模型工单和独立留存的旧最优实测原件摘要。审核人需确认原件支持旧工单的 baseline、软件栈和负载。 |
| `--hardware-sha256` | 资源方独立提供的实际硬件绑定摘要，后续需与签发的硬件记录一致。不要从工单中的容量假设推算。 |
| `--image` | [镜像盘点程序](../scripts/switch_ascend_inventory.py)对解包镜像生成的完整 JSON。须包含方法签名和 worker 源码摘要。生成器核对已登记版本与源码，运行器启动前会重新盘点。 |
| `--archive-sha256` | [观察插件](../scripts/switch_ascend_delivery.py)的独立归档摘要。草案校验本地确定性重建结果。运行器还会校验实际压缩包和安装目录。 |
| `--quotes` | 旧最优、新原生和每个候选的独立四档报价及候选完整配置。保留各报价的实际来源和适用条件。 |
| 可选 `--patch-sha256` | 仅优化臂启用的同一份已评审补丁摘要。纯配置寻优时省略。运行器另行核验交付绑定、激活和回退。 |

报价对象只含下列三项。下例使用审核方已有的数组，不生成示例费率。

```python
quotes = dict(
    old_best=incumbent_rates,
    new_native=native_rates,
    candidates=[
        dict(config=config, batches=rates)
        for config, rates in independently_priced_candidates
    ],
)
```

各数组按 Batch 1、5、8、16 顺序填写。每行必须有整数 `batch`、`prefill_tps`、`decode_tps`、`draft_tps`、`startup_ns`、`release_ns`、`group_ns`。复用[原报价规则](SWITCH_REWRITE_COST.md)，开启 MTP 时草稿速率必须为正。不会根据控制臂推算候选速率。

## 生成并预检

在仓库根目录执行以下命令。文件放在私有目录内，摘要环境变量由独立材料提供。

```bash
python -B -X utf8 scripts/switch_ascend_review.py \
  --case "$PRIVATE/case.json" --catalog "$PRIVATE/catalog.json" \
  --old "$PRIVATE/old.json" --image "$PRIVATE/image.json" \
  --archive-sha256 "$ARCHIVE_SHA256" --hardware-sha256 "$HARDWARE_SHA256" \
  --old-best-evidence-sha256 "$OLD_BEST_EVIDENCE_SHA256" \
  --quotes "$PRIVATE/quotes.json" --out "$PRIVATE/review-draft.json" \
  --source "$OLD_MODEL" --target "$NEW_MODEL"
```

- 同时提供两个本地模型目录时，调用 `switch_large_dispatch.prepare`。它读取模型清单与分词器，校验准入和容量，使用原始 [357 条 query_rewrite](../benchmarks/query_rewrite/README.md) 建立四档主测与补测报价册。需要框架接入材料时另加 `--integration`。预检失败不会写草案。
- 暂无权重时，省略 `--source`、`--target` 和 `--integration`。此时 `prepriced=false`，没有验证实际权重、分词器、模型容量或总卡时。
- 文件只写入派发审核对象，拒绝覆盖已有文件。标准输出另列 `draft_sha256` 和候选数。预检成功后还会列出报价册摘要及每个候选预计消耗的卡纳秒。摘要按 `switch_trial.digest` 计算，不能代替审核人对原件的核验。

Python 调用方式如下。

```python
from switch_ascend_review import draft

review = draft(
    case, catalog, old=old, image=image, archive_sha256=archive_sha256,
    hardware_sha256=hardware_sha256, old_best_evidence_sha256=old_best_evidence_sha256,
    quotes=quotes,
)
```

控制臂共用 `switch_ascend_host.identity`。候选按 `candidate_identity` 绑定有效配置、分块预填充开关和可选补丁。控制臂的开关放在工单顶层，候选可在 `config` 覆盖。固定批关闭前缀缓存，三臂总卡数一致。协议支持 1 至 129 个候选，拒绝与原生臂相同的配置。报价册以去掉分块开关的配置为键，相同键不能重复报价。

提交审核前独立核对原件、镜像、源码、候选适用范围及报价。旧最优证据的真实性和费率适用性须由审核方确认。通过预检仍不代表已测性能、质量达标或获准执行。

专项测试使用临时小权重、隔离镜像夹具和测试费率，执行 `python -B -X utf8 tests/switch_extras/switch_ascend_review_cases.py -v`。
