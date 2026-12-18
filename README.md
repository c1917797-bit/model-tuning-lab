# 历史归档

`archive/history-20261218` 集中了 4 个归档入口及其历史记录。完整克隆后，在仓库顶层使用 [main 的恢复脚本](https://github.com/c1917797-bit/model-tuning-lab/blob/main/scripts/restore_archive.py)。无需切换分支。若克隆时跳过了标签，先执行 `git fetch --no-tags origin tag archive/history-20261218`。浅克隆需先补全历史。

```sh
python -B scripts/restore_archive.py --verify
python -B scripts/restore_archive.py --list
python -B scripts/restore_archive.py --resolve refs/tags/archive/qwen-20261218
```

`refs.json` 保存 65 个旧标签名和 8 个历史分支名。61 个带注释标签保留原始对象字节。按需恢复到本地的示例为 `python -B scripts/restore_archive.py --restore refs/tags/checkpoint/dasc-qwen36-scheduler-awareness-validated-20260916`。脚本遇到已有引用会取消整批创建，不推送、不切换工作树。

| 父提交 | 原始入口 | 可追溯内容 |
| --- | --- | --- |
| ^1 | `archive/hypic-20261218` | 2 条 HYPIC 历史分支 |
| ^2 | `archive/index-20261218` | 53 个标签和 3 条历史分支 |
| ^3 | `archive/qwen-20261218` | 3 条 Qwen 历史分支 |
| ^4 | `archive/research-history-20261218` | 5 个历史归档和 3 个 DASC 检查点 |

只需查看旧内容时可以使用 `git show 'archive/history-20261218^3:branches.json'`。历史结论以各自的实验记录为准。归档只覆盖 Git 对象，不包含未纳入版本控制的模型权重或主机数据。
