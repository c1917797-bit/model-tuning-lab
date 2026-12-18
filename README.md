# 研究历史标签恢复指南

这份归档属于 `c1917797-bit/model-tuning-lab`。它将 5 个历史归档和 3 个 DASC 检查点集中到一个标签中。没有更新任何分支，也没有更改论文验收结论。Git 以外的设备数据、模型和原始输出不在备份范围内。

## 如何恢复

请在未截断历史的仓库中运行。第一条命令只获取此归档。验证和列出旧名不会创建旧标签。恢复脚本使用 Python 3 标准库和 Git，脚本内容为 ASCII，可在 Git Bash 或 PowerShell 中使用。

```sh
git fetch --no-tags origin tag archive/research-history-20261218
git show refs/tags/archive/research-history-20261218:restore_tags.py | python -B - --verify
git show refs/tags/archive/research-history-20261218:restore_tags.py | python -B - --list
```

需要继续一项历史研究时，可以只在本地恢复对应标签。下面以 DASC 调度器检查点为例。

```sh
git show refs/tags/archive/research-history-20261218:restore_tags.py | python -B - --restore refs/tags/checkpoint/dasc-qwen36-scheduler-awareness-validated-20260916
```

如果要一次恢复所有八个标签，在尚无这些旧名的仓库里使用下面的命令。只选一种恢复方式。任一目标已存在会导致整组取消，不覆盖现有引用，不会推送到远端。

```sh
git show refs/tags/archive/research-history-20261218:restore_tags.py | python -B - --restore-all
```

## 原始标签与归档父提交

`refs.json` 以原始引用名为键，保留原始标签对象 ID、完整提交 ID 和原始带注释对象的 Base64 数据。父提交次序对应下表。通过父提交可以只读查看旧版本，如 `git show 'archive/research-history-20261218^8'`。重建带注释标签请使用脚本，直接给提交重新打标签无法恢复原始注释和对象 ID。

| 序号 | 标签 | 目标提交 | 保留原因 |
| --- | --- | --- | --- |
| 1 | `archive/consolidated-20260912/hypic-qwen36-paper-to-ascend` | `fcaed3caf4` | HYPIC 的早期 TP4 复现，与论文结果标签指向同一提交 |
| 2 | `archive/retired-20261021/work/hypic-npu03-comm-root-20261007` | `87647aca24` | NPU0–3 的 Decode 同步与 CPU 绑核诊断 |
| 3 | `archive/retired-20261021/work/hypic-qwen36-e2e-2048-20261006` | `a8f1123117` | HYPIC 的 2048 轮次与服务门槛复盘，保留当时的拒绝结论 |
| 4 | `archive/retired-20261209/paper-to-ascend/drrqr-qwen38-result-not-met` | `9eed2e0e99` | DRRQR 未达到联合目标，保留关闭时的注释与来源 |
| 5 | `archive/retired-20261209/work/lesson-records-20261013` | `816bcb1b80` | 已集成经验的原始版本、Git 恢复与 CA 诊断记录 |
| 6 | `checkpoint/dasc-qwen36-property-only-v12r18-20260917` | `a36a432933` | DASC v12r18 属性修改与混合 Mamba 状态保护 |
| 7 | `checkpoint/dasc-qwen36-scheduler-awareness-20260916` | `8b055a6168` | DASC 调度器感知修复和补丁导入时机 |
| 8 | `checkpoint/dasc-qwen36-scheduler-awareness-validated-20260916` | `9948096fe7` | DASC 可移植配置验证，通过范围仅限配置链，尚不能证明 NPU 收益 |

## 其他归档

此前 53 个历史标签仍使用 `archive/index-20261218` 与 main 的 `scripts/restore_archive.py`。HYPIC 十月研究和 Qwen 三个历史分支仍从 `archive/hypic-20261218` 和 `archive/qwen-20261218` 各自恢复。本归档不替换上述三个入口。六个 `paper-result/*` 标签继续作为论文结果入口。
