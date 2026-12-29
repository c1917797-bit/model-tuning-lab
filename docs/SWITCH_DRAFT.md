# CPU 多步预测与目标验证

[CPU 基准](../scripts/switch_cpu.py)的 mtp 取 0 时使用纯贪心目标。取 1 到 4 时启用相应数量的[预测头](../scripts/switch_draft.py)。控制组和实验组沿用同一批输入、同一组目标权重、相同输出长度。模型是仓库内的 8 维小型递推单元，词表长度 32，数据由固定随机种子生成。它不包含 Qwen 权重。

## 在仓库根目录验证

~~~sh
python -B -m unittest discover -s tests/switch_extras -p switch_draft_cases.py -v
~~~

以下片段可单独检查两步预测。校准与图编译在稳态计时前完成。预填充、草稿、候选状态推演、目标验证与回退都计入请求总耗时。

~~~python
import sys, torch
sys.path.insert(0, "scripts")
from switch_cpu import Cell

torch.set_num_threads(1)
cell = Cell(batch=16, inputs=32, seed=19)
control = dict(prefill_chunk=4, gdn=0, graph=0, mtp=0)
gold, final_state, _ = cell.generate(control, 8)
tokens, state, report = cell.generate(dict(control, mtp=2), 8)
assert gold == tokens and torch.equal(final_state, state)
print(report)
~~~

## 算法与证据

1. 用独立随机流生成 128 组长度 12 的校准输入。冻结目标网络，记录校准状态及随后四个位置的目标 logits。岭回归为每个位置拟合独立的仿射预测头。校准不读取正式评测的提示和参考输出。
2. 目标网络从预填充结果生成第一个 token。随后每个窗口使用当前隐藏态一次预测多个位置，并按草稿 token 暂存递推状态。末窗口按剩余长度截断。
3. 目标网络在已经确认的状态上逐步计算贪心答案。某行匹配时才提交该行草稿状态。遇到差异时，从该行最后确认状态按目标 token 重新计算，丢弃该行剩余草稿。其他行可以继续接受。即使失败行稍后碰巧再次命中，也不接受过期状态。最后一个输出后不再推进状态，与基线一致。
4. 每条记录保存窗口数和逐头接受计数。提出总数等于接受、首次不匹配和被丢弃后缀三者之和。一次本地示例在 Batch 16、输入 32、输出 8、两步预测下有 4 个窗口，112 个提议中接受 84 个（两个头各 62、22），拒绝 27 个，丢弃 1 个。可用上方脚本复核。该比例只适用于当前 CPU 样例。

第三方可通过 `Cell(batch, inputs, drafter=fn)` 注入可信预测器。fn 接收当前隐藏态副本和本轮步数，返回有限浮点 CPU 张量，维度依次为批量、步数、词表长度。独立复用 DraftWindow 时，advance 必须为无原地修改的纯递推函数，verify 的输入必须是来自目标网络的贪心结果。正式报告需要记录自定义预测器版本和权重身份。

本实现逐步调用目标网络，每个输出位置都执行一次已选门控算子。它验证多头提议、逐行提交与回退的正确性，尚未实现一次目标前向并行验证整个窗口。接受率不能代替吞吐对照，也不能用来推断昇腾或正式模型性能。项目策略禁止 MTP 时，保留 allow_mtp=false 并从候选集合移除相关配置。
