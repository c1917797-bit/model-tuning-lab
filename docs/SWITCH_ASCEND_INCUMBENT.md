# 从同模型历史对照恢复旧基线

[旧基线选择器](../scripts/switch_ascend_incumbent.py)给换模 Agent 提供旧端配置建议。假设上一轮从 A 切到 B，本轮从 B 切到 C。程序读取上一轮 **B 原生与 B 配置候选** 的同模型试验，为本轮 B 恢复基线。上一轮 B 对 A 的胜负无法说明 B 的两个配置哪个更好。

旧实现接受任意非空且摘要相符的文件。一个标注其他模型、没有测量记录的 JSON 也能进入报价程序。现在[短测组装](SWITCH_ASCEND_CALIBRATION.md)和[历史报价](SWITCH_ASCEND_QUOTE.md)都会重新读取独立审核的文件、重放原件并验证本轮旧端实际设置。生成的仍是未批准草案，不能据此申请设备或证明精度。

## 在首次短测前生成旧端配置

在仓外私有目录保存上次 `switch_large_cycle.run` 返回的 `plan` 和 `evidence`，保留完整内容。旧基线文件只含这两个顶层字段。若已有独立留存的同结构文件就直接复用，不重写。新建时使用下例。

~~~python
import json
import os

with os.fdopen(os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600), "w",
               encoding="utf-8") as out:
    json.dump({k: previous[k] for k in ("plan", "evidence")}, out, allow_nan=False)
~~~

审核方从可信归档独立核对原件和试验范围，留存该文件字节的 SHA-256。不得用收到的待验文件自行产生批准凭据。用本轮旧模型的工单作为模板，保留新旧检查点、硬件、已登记的镜像清单和观察包身份。将 `scripts` 放入导入路径后调用以下代码。

~~~python
from switch_ascend_incumbent import select

proposal = select(
    path, expected_sha256=approved_old_file_sha256,
    case=case, old=old_template, image=image,
    archive_sha256=archive_pin, hardware_sha256=hardware_pin,
)
old_profile = proposal["old"]
~~~

保留返回的原件、观测和选择器摘要及 `selected_arm`。将胜出臂的 `baseline` 和工单级 `chunked_prefill` 应用于本轮旧模型模板。对于 `qwen3_5`，还会保留非默认的最大输出长度。在冻结短测或报价前核对新工单的硬件容量、业务约束、适用范围、独立精度与已知失败记录。未获审核不得执行。历史采用的计算补丁不能直接装入当前旧端原生运行器，遇到这种历史记录会拒绝复用。

## 什么情况下会弃权

- 必须是通过权重及布局检查的 `offline_engine`。之前的目标检查点和本轮来源检查点、模型描述、硬件、部署包、运行时、并行卡数、最大输出和生成协议须匹配。测试夹具及 CPU 诊断不能作为依据。
- 对 `qwen3_5` 27B，选择时同步[大模型搜索](../scripts/switch_large_search.py)的禁用项。Graph、MTP、GDN、前缀缓存必须关闭且搜索域允许关闭。按历史 357 行分词结果和本轮旧端限制，复查并行策略锁、四档固定批的主测与补测、长度、每步 token 预算和显存。旧模板已指定的最大输出长度不能漂移。该步骤无须读权重，仍须在派发前用实际文件检查完整布局、分片和额外复制权重的显存余量。
- 读取成对主测与补测两份原件。如果历史执行了跨代比较，四份原件及其账本都要保留。使用[历史重放](SWITCH_REWRITE_HISTORY.md)检查 357 行、每档预热一次及计时三次、Rank 步、输出一致性、独立样本和已结清资源。补测 37 行只检查覆盖与输出。
- 对 320 行主测各计算每轮请求吞吐的中位数和合并请求总数除以合并计时时长。两种口径都要在四档严格胜出，使用整数计数和分数比较。令牌吞吐、TTFT、TPOT 和端到端延迟按原协议检查中位数与合并指标。并列、各档胜负不一、任一指标退化、输出不一致或波动越限均不自动选择。
- 结论范围仅为 `historical_pair_only`。两臂之一胜出无法证明它在所有历史配置中最优。审核方仍需确认历史选择没有遗漏更好的可比配置，排除精度未过关或已被否决的方案。缺历史依据时保留旧基线待验，继续做无卡接入和候选分析。使用[手工草案](SWITCH_ASCEND_REVIEW.md)不会生成这份依据。

首次换模缺少历史原件时，按[旧端独立配对](SWITCH_ASCEND_CONTROL.md)单独准备、计价和审核。该流程只比较旧模型的两种配置，复验两个已结清阶段后交给同一选择器。旧版本的预检绑定原脚本摘要，在原提交复核，不能把改写后的摘要当成原件。

## 离线复验

~~~sh
python -B -X utf8 -m unittest discover -s tests/switch_extras -p 'switch_ascend_incumbent_cases.py' -v
python -B -X utf8 -m unittest discover -s tests/switch_extras -p 'switch_ascend_quote_cases.py' -v
python -B -X utf8 -m unittest discover -s tests/switch_extras -p 'switch_ascend_calibration_review_cases.py' -v
~~~

上述用例覆盖错误模型、无测量原件、复用错误配置、硬件及运行时漂移、吞吐并列、尾延迟退化与测试夹具隔离。无设备实测结论。回退时弃用建议，恢复原先独立审核的旧配置并重新检查工单，禁止沿用失配的报价和合同摘要。
