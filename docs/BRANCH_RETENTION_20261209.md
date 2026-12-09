# 远端分支进一步收敛 · 2026-12-09

## 最终范围

用户要求进一步减少远端分支，随后明确要求 HYPIC 继续保留以便迭代。
因此只归档一个 DRRQR 分支，常驻远端分支从 **11 个降为 10 个**。
最初考虑过的两个 HYPIC 分支已从处置清单移除；本轮不会创建它们的归档标签
或删除它们的远端引用，也不将“保留迭代”解释为新的设备运行指令。

## DRRQR 精确保留映射

| 项目 | 值 |
| --- | --- |
| 原分支 | `paper-to-ascend/drrqr-qwen38-result-not-met` |
| 精确提交 | `9eed2e0e996994874ef987ee98c8cfe1127e768a` |
| 归档标签 | `archive/retired-20261209/paper-to-ascend/drrqr-qwen38-result-not-met` |
| 处置 | 先核验远端 annotated tag 指向精确提交，再按旧 tip 保护删除分支名 |
| 代码与历史 | 全部保留在上述提交及其祖先，不整体合入 main |
| 主机工作树 | 保持原样；本轮不回收、不切换、不重置 |

依据为该 tip 中 `.agents/evals/practice-iterations/drrqr-no-training-scope-decision-v1.yaml`：
`current_no_training_program_closed_joint_target_not_met`。
该提交的交接及 DRRQR 结论也明确关闭当前 Qwen3.8、同栈、无训练范围；重新开启
需明确授权训练恢复或真正新的模型/算法范围。这不是 DRRQR 普遍不可行的结论。
早期导入任务仍记载未完成项，归档不会将其改成已完成或已验证。

此次用户要求下，远端活跃名称由归档标签替代；不是把实验源码当作合格产品合并。
该具体保留决定更新第一轮“暂保留所有 10 个实验分支”的决定，其他分支不变。

## 明确保留的 HYPIC 分支

- `work/hypic-independent-20261013`：快照 `aef65a06677d34eabeeb7701b2283de39d993434`。
- `work/hypic-npu03-cpu-binding-fix-20261007`：快照 `ac44722b6d4c18af564728981eaed7629948dcea`。

旧窗口结束或设备测试结束不等于用户不再需要分支。两条引用应在本轮操作前后
保留且不由本任务改动；如其他线程推进，保留其新提交，不能回退至上述快照。

## 执行与核验

1. 刷新远端 refs，固定待归档 tip 和原始终态证据的 Git blob / SHA256。
2. 将本轮范围、恢复映射和 HYPIC 例外集成到 main，验证结构、链接与修改范围。
3. 推送 DRRQR annotated archive tag，核验远端 peeled commit 等于原 tip。
4. 按精确旧 tip 作为比较条件，删除 DRRQR head；若 tip 已推进则停止删除。
5. 本轮治理分支合入 main 后一并移除；核对留下的 10 个分支及 HYPIC 两个引用。

本轮不重新测试 DRRQR/HYPIC 算法，不改变任何性能、质量或 Skill 验收结论。
机器可读映射见
[retention.json](../.agents/workstreams/branch-retention-20261209/retention.json)。

## 恢复方式

只读查看：

```sh
git fetch origin --tags
git show archive/retired-20261209/paper-to-ascend/drrqr-qwen38-result-not-met:.agents/HANDOFF.md
```

确需恢复原分支时，先确认同名分支未被他人新建，再执行：

```sh
git branch paper-to-ascend/drrqr-qwen38-result-not-met archive/retired-20261209/paper-to-ascend/drrqr-qwen38-result-not-met
git push -u origin paper-to-ascend/drrqr-qwen38-result-not-met
```

恢复分支名不恢复旧资源租约，不授权重新运行已关闭的实验。
