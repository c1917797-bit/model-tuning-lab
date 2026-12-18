# 分支与工作区入口

用 `git ls-remote --heads origin` 查询实时分支。Git 分支、主机工作树和任务执行状态应分别核实。分支存在或提交较旧均不能证明任务正在运行，也不能单凭年龄删除工作树。

## 四个常驻分支 · 2026-12-18

这里列出长期接续入口。其他任务可能临时创建工作分支，实时清单以远端查询为准。

| 分支 | 接续范围 |
| --- | --- |
| `main` | 已集成的维护者 Skill、验收用例、案例和归档索引 |
| `work/qwen36-yyp-maintainer-resume-20261202` | Qwen3.8 无损吞吐、HYPIC、Sparse Prefix 等当前任务。先读该分支的任务台账 |
| `paper-to-ascend/sliminfer-qwen36-result-no-npu-pivoted` | SlimInfer 已做 NPU 影子选择验证，尚需真实恢复路径和性能验证 |
| `work/tail-replay-qwen36-ascend-piercing-20260914` | Tail-Replay 仍需真实缓存命中、TTFT 和端到端 GSM8K 配对验证 |

## 论文结论

下表按论文标签冻结时的证据整理。点击论文名可查看对应提交中的原始记录。后续实验请查所属分支，避免把不同模型、卡组和输出上限的结果合并计算。

| 论文与证据 | 结果范围 | 标签后缀，统一加 `paper-result/` |
| --- | --- | --- |
| [HYPIC](https://github.com/c1917797-bit/model-tuning-lab/blob/fcaed3caf4a61a79bc191d7d074bb031b5206e9a/.agents/workstreams/WS-20260904-qwen38-dense-paper-to-ascend/COMPLETION_AUDIT.md) | TP4 历史配置通过，未观察到实质质量回退。十月复测与后续 HYPIC 实验按各自合同判定。 | `hypic-qwen36-tp4-adopted` |
| [DRRQR](https://github.com/c1917797-bit/model-tuning-lab/blob/9eed2e0e996994874ef987ee98c8cfe1127e768a/projects/drror_vllm_ascend/docs/experiments/qwen38-drrqr-correctness-20260908/DRRQR_ASCEND_BOUNDED_CONCLUSION_20260913.md) | 无训练方案的可比吞吐提升 4.75%，未达 10% 联合目标。 | `drrqr-qwen38-joint-target-not-met` |
| [Dynamic MoE](https://github.com/c1917797-bit/model-tuning-lab/blob/55cc0a23a549d5bb36d2e2684d873272cb79d565/.agents/workstreams/exp-20260904-dynamic-moe-paper-to-ascend/HANDOFF.md) | 当时的 Dense 目标不适用，保留被拒实现供审计。 | `dynamic-moe-qwen38-implementation-rejected` |
| [ShortGPT](https://github.com/c1917797-bit/model-tuning-lab/blob/17f0a98e759246512d8844120da51e670ede6902/.agents/workstreams/exp-20260905-qwen35-shortgpt/HANDOFF.md) | 移除 8 层后语义质量回退，停止进一步裁剪。 | `shortgpt-qwen35-semantic-rejected` |
| [SlimInfer](https://github.com/c1917797-bit/model-tuning-lab/blob/822231451916206dcc60f12341871619f2a4472c/docs/SLIMINFER_RUNTIME_METADATA_CANARY_20260914.md) | 在设备上核对元数据后转向 Tail-Replay。该标签没有剪枝收益证据。 | `sliminfer-qwen36-no-npu-pivoted` |
| [Sparse Prefix Caching](https://github.com/c1917797-bit/model-tuning-lab/blob/97a374e95eef267d0c03f896fae37aa1ee2508c5/.agents/workstreams/qwen35-sparse-prefix-reproduction/HANDOFF.md) | 受控问答 12/12 配对一致，混合负载收益和全量精度未确证。 | `sparse-prefix-caching-qwen38-mixed-not-promoted` |

## 当前的 7 个标签

保留 6 个 `paper-result/*` 论文结论标签和 1 个 [总归档](https://github.com/c1917797-bit/model-tuning-lab/tree/9adfb9e36dc3cb4ea391601f794e841cc50afc87) `archive/history-20261218`。用 `git ls-remote --refs --tags origin` 查询远端。旧克隆中的本地标签可以保留。

在完整克隆的仓库根目录执行以下只读命令。第一条验证总归档，第二条列出全部 73 个旧名和提交，第三条返回一个旧名对应的原始对象 ID、提交和类型。无需先恢复旧标签。

```sh
python -B scripts/restore_archive.py --verify
python -B scripts/restore_archive.py --list
python -B scripts/restore_archive.py --resolve refs/tags/archive/qwen-20261218
```

若克隆时跳过了标签，执行 `git fetch --no-tags origin tag archive/history-20261218`。浅克隆需先补全历史。脚本固定了带注释标签的对象 ID 和索引摘要，校验失败时请先核查仓库和标签来源。

| 旧入口 | 总归档父提交 | 可直接查询和恢复的历史 |
| --- | --- | --- |
| `archive/hypic-20261218` | `^1` | 2 个 HYPIC 分支 |
| `archive/index-20261218` | `^2` | 53 个历史标签和 3 个分支 |
| `archive/qwen-20261218` | `^3` | 3 个 Qwen 分支 |
| `archive/research-history-20261218` | `^4` | 5 个历史归档和 3 个 DASC 检查点 |

表中的 4 个旧入口本身也在索引中。共 65 个标签和 8 个分支。需要恢复某个旧名时使用 `--restore` 和列表中的完整引用。以下示例只创建本地标签。指定多个旧名时，如有任一同名引用，整批取消。脚本不会推送或切换分支。

```sh
python -B scripts/restore_archive.py --restore refs/tags/checkpoint/dasc-qwen36-scheduler-awareness-validated-20260916
```

总归档只保留 Git 历史，不包含未纳入仓库的主机文件或模型权重。旧名中的实验状态对应当时的证据，后续结论请查项目记录。

## Qwen 历史分支归档

使用 [Qwen 成功与失败案例](../.agents/skills/ascend-benchmark-evidence/references/qwen-delivery-and-switch.md)和[回放测试](../.agents/workstreams/qwen-retention-20261218/test_qwen_lessons.py)。本轮只将可复用的维护经验合入 main。历史实现、拒绝结果和未完成验证保存在总归档的第三个父提交，不改动任何设备或主机工作树。

| 原分支 | 归档父提交 | 后续处理 |
| --- | --- | --- |
| `work/qwen35-experience-ingestion-20260909` | `^3^1` · `620983e2` | 按归档版本回放历史验收器。其只读交付证据依赖用下行的精确提交定位，保留历史报告引用的更早版本 |
| `work/qwen35-performance-delivery` | `^3^2` · `d54e0123` | 保留 T32 首字收益、T36 未过逐字门槛和 T37 拒绝，未晋级整套交付 |
| `work/qwen38-nvfp4-ascend-910b4-20260910` | `^3^3` · `dc2bfdf7` | 保留 BF16 单模型 GSM8K。规范化切换评估的终态需先查原始证据，不能按分支名推断模型或宣布完成 |

第一行列出旧分支提交，第二行直接从总归档复核历史结论，不访问设备。

```sh
git show 'archive/history-20261218^3:branches.json'
python -B -m unittest discover -s .agents/workstreams/qwen-retention-20261218 -p test_qwen_lessons.py
```

需要接续历史工作时，只选对应的一行创建本地分支。命令不会覆盖现有同名分支或切换当前工作树。

```sh
python -B scripts/restore_archive.py --restore refs/heads/work/qwen35-experience-ingestion-20260909
python -B scripts/restore_archive.py --restore refs/heads/work/qwen35-performance-delivery
python -B scripts/restore_archive.py --restore refs/heads/work/qwen38-nvfp4-ascend-910b4-20260910
```

## HYPIC 当前入口与十月历史恢复 · 2026-12-18

继续迭代请用 [yyp 接续分支](https://github.com/c1917797-bit/model-tuning-lab/tree/work/qwen36-yyp-maintainer-resume-20261202/projects/hypic-paper-ascend-20261209)，先读该分支的 `.agents/TASKS.md` 和项目报告。后续实验以实际分支进度为准。

总归档第一个父提交保留两条十月历史。两个旧分支均有独立提交，未将实验代码合入 main。原论文结果标签保持不变。

| 证据 | 已确认的范围 |
| --- | --- |
| [自动前缀三轮性能](https://github.com/c1917797-bit/model-tuning-lab/blob/d8a01a96657f3274568d025fe524efc2fc4bb3b4/projects/hypic-paper-ascend-20261209/reports/HYPIC_AUTOMATIC_PREFIX_030.md) | Qwen3.8-27B BF16，vLLM-Ascend 0.30.0，TP4，关闭 MTP 和原生 APC。32K 输入含同位置共享 16K，固定输出 1024，并发上限 16。三轮平均吞吐 118.81 → 164.04 token/s，提升 38.06%。 |
| [精度复核](https://github.com/c1917797-bit/model-tuning-lab/blob/d8a01a96657f3274568d025fe524efc2fc4bb3b4/projects/hypic-paper-ascend-20261209/reports/HYPIC_AUTOMATIC_QUALITY_030.md) | 127 题三轮总分 165/381 → 172/381。只有两次请求实际恢复前缀，分数不能证明命中路径普遍无损。 |
| [受控长答](https://github.com/c1917797-bit/model-tuning-lab/blob/d8a01a96657f3274568d025fe524efc2fc4bb3b4/projects/hypic-paper-ascend-20261209/reports/HYPIC_LONG_DIAG_030.md) | 后续 dev3 复验单题 1024/1024、相同调度八路 8037/8037 输出 token 一致。保留 dev2 自由调度的差异。dev3 复验不用于计时。 |

同位置共享热前缀已有工程收益。论文中的跨位置非连续片段、边界修复以及原生 MTP1 与 APC 共存的部署收益仍需分别验证。

| 原分支 | 归档父提交 | 历史结论 |
| --- | --- | --- |
| `work/hypic-independent-20261013` | `^1^1` · `aef65a06` | 独立研究窗口结束，完整目标未完成 |
| `work/hypic-npu03-cpu-binding-fix-20261007` | `^1^2` · `ac44722b` | 六阶段性能完成，保留质量拒绝及部分 Skill 验收结论。十二月项目仍可按提交号查询历史评测器 |

第一行可核对完整提交号。只在需要恢复旧线时选择对应的 `--restore` 命令。创建本地分支不会切换工作树或推送到远端。

```sh
git show 'archive/history-20261218^1:branches.json'
python -B scripts/restore_archive.py --restore refs/heads/work/hypic-independent-20261013
python -B scripts/restore_archive.py --restore refs/heads/work/hypic-npu03-cpu-binding-fix-20261007
```

<details>
<summary>历次分支治理记录与主机历史快照（仅供追溯）</summary>

## 历史快照 · 2026-12-18 首轮集中归档与恢复

核对实时数量用 `git ls-remote --refs --heads --tags origin`。本次治理前为 13 个分支、67 个标签。按以下清单清理后应剩 10 个分支、15 个标签。其他任务新增的引用不在本次范围内。

**首轮治理时保留的分支**

- `main` 存放已集成的维护规则和复用经验。
- 首轮保留的两个 HYPIC 分支，后续已由本页开头的专项归档规则接管。
- `work/qwen36-yyp-maintainer-resume-20261202` 接续 DAMP 和后续实验。`22ef44bb` 包含已记录的主机快照 `d8c3ffd1`。先核对主机最新工作树。
- `work/310p3-msprof-feedback-20261217` 的 `aa7e8192` 已进入 `main`。[310P3 算子案例](../.agents/skills/ascend-operator-optimization/references/standalone-310p3.md) 记录了计分失败、采集缺失和切块方案的实测对比。
- `work/qwen35-experience-ingestion-20260909`、`work/qwen35-performance-delivery` 分别保留经验与性能交付记录。
- `paper-to-ascend/sliminfer-qwen36-result-no-npu-pivoted`、`work/qwen38-nvfp4-ascend-910b4-20260910`、`work/tail-replay-qwen36-ascend-piercing-20260914` 保留各自的独立工作。

**按精确提交归档的三个分支**

| 原分支 | 提交 | 另有保留位置 |
| --- | --- | --- |
| `work/cannbot-operator-evidence-20261217` | `dc7730de` | 已合入 main |
| `paper-to-ascend/sparse-prefix-caching-qwen38-result-mixed-not-promoted` | `97a374e9` | 同提交的 `paper-result/sparse-prefix-caching-qwen38-mixed-not-promoted`，保留未完成验证 |
| `work/qwen36-damp-ascend-20261006` | `3938ee43` | 是 yyp 接续分支 `22ef44bb` 的祖先，未整体合入 main |

首轮曾将 53 个旧标签和 3 个分支集中保存到 `archive/index-20261218`，其中 49 个带注释的标签保留了原始对象。当前统一使用页首的总归档命令查询或恢复。

旧文档中已移除的归档名可从列表查询。只读查看时用列表中的提交号执行 `git show`。若脚本依赖原名，用列表第一列的完整引用恢复到本地。

```sh
python -B scripts/restore_archive.py --restore refs/tags/archive/renamed-20260914/qwen35-sparse-prefix-reproduction
python -B scripts/restore_archive.py --restore refs/heads/work/qwen36-damp-ascend-20261006
```

[恢复脚本](../scripts/restore_archive.py)不会覆盖同名引用、切换工作树或推送到远端。已有本地旧标签可以继续使用。请勿批量清除本机标签。首轮索引对象及演练结果见[历史验收记录](../.agents/workstreams/ref-retention-20261218/integration-evidence.json)。

## 历史快照 · 2026-12-09 治理后保留的 10 个分支

当时按用户指示保留两个 HYPIC 分支。最新处置与恢复方式见本页开头。
本轮只将已关闭的 DRRQR 无训练研究范围转为精确提交归档标签。
具体来源、恢复命令和执行条件见 [后续收敛记录](BRANCH_RETENTION_20261209.md)。

- `main`
- `paper-to-ascend/sliminfer-qwen36-result-no-npu-pivoted`
- `paper-to-ascend/sparse-prefix-caching-qwen38-result-mixed-not-promoted`
- `work/hypic-independent-20261013` — 用户明确保留，继续迭代。
- `work/hypic-npu03-cpu-binding-fix-20261007` — 用户明确保留，继续迭代。
- `work/qwen35-experience-ingestion-20260909`
- `work/qwen35-performance-delivery`
- `work/qwen36-damp-ascend-20261006`
- `work/qwen38-nvfp4-ascend-910b4-20260910`
- `work/tail-replay-qwen36-ascend-piercing-20260914`

保留分支不代表本轮启动实验或延长旧设备授权。SlimInfer 的最新分支记录已包含
selection-shadow NPU 验证；其旧名称不能作为“完全没有上卡”的结论。
当时 Sparse Prefix 和 Tail-Replay 均保留分支。12 月 18 日起，Sparse Prefix 的验证义务随精确提交归档。

DRRQR 的旧归档可从总索引中按以下名称查询或恢复。
`archive/retired-20261209/paper-to-ascend/drrqr-qwen38-result-not-met`。

## 历史快照：第一轮治理开始时

治理开始时 GitHub 有 12 个分支。下面的“未进入 main”按治理前
`23ec33d7` 的提交可达性计算，不代表有相同数量的待验收功能。
第一轮单独合入并归档经验记录分支，当时其余 10 个实验分支保留；
后续 DRRQR 收敛及 HYPIC 保留决定以上面的当前清单为准。
精确 SHA、合并关系和处置依据见
[治理记录](REPOSITORY_GOVERNANCE_20261209.md) 与
[机器可读清单](../.agents/workstreams/repository-governance-20261209/inventory.json)。

| 分支 | 快照提交 | 未进入 main 的提交数 | 用途 / 已记录结论 |
| --- | --- | ---: | --- |
| `main` | `23ec33d7` | 0 | 已集成的维护规则、模板和复用经验 |
| `paper-to-ascend/drrqr-qwen38-result-not-met` | `9eed2e0e` | 138 | DRRQR 论文适配；记录未达标结果 |
| `paper-to-ascend/sliminfer-qwen36-result-no-npu-pivoted` | `ab3a283a` | 34 | SlimInfer；记录未取得 NPU 结果及转向 |
| `paper-to-ascend/sparse-prefix-caching-qwen38-result-mixed-not-promoted` | `97a374e9` | 36 | Sparse Prefix Caching；混合结果，未提升为交付结论 |
| `work/hypic-independent-20261013` | `aef65a06` | 596 | HYPIC 独立研究；任务记录为授权窗口结束、完整目标未完成 |
| `work/hypic-npu03-cpu-binding-fix-20261007` | `ac44722b` | 422 | HYPIC 复现、CPU 绑定诊断及 Skill 验收证据 |
| `work/lesson-records-20261013` | `816bcb1b` | 5 | 已合入修复的经验元数据补全；本轮重新验证后收敛 |
| `work/qwen35-experience-ingestion-20260909` | `620983e2` | 16 | Qwen3.x 成功失败经验；任务标记 needs-revalidation |
| `work/qwen35-performance-delivery` | `d54e0123` | 317 | Qwen3.5 服务性能交付；以分支任务合同为准 |
| `work/qwen36-damp-ascend-20261006` | `6124711b` | 495 | DAMP / Qwen 论文适配和后续迁移历史 |
| `work/qwen38-nvfp4-ascend-910b4-20260910` | `dc2bfdf7` | 73 | 模型切换评估；名称含 NVFP4 不等于当前量化任务 |
| `work/tail-replay-qwen36-ascend-piercing-20260914` | `43bd4a8a` | 18 | Tail-Replay 适配与 CPU 测试环境经验 |

不再把历史“两项业务任务”“七个分支/工作树”当作当前总数。
DRRQR、Sparse Prefix Caching、SlimInfer 的旧 `work/*` 名称已有对应的
`paper-to-ascend/*` 名称；按上表定位，再读取该分支自己的 task.json 和 HANDOFF。
任务合同、质量阈值及资源授权只在所属任务范围内适用。

## 2026-12-09 实查的 yyp 工作区

- 用户指定的入口：`yyp/ma`；`mb`、`mc` 也返回相同主机名及系统特征。
- 该节点为容器视图，主机名 `chicaihong`，约 1 TiB 内存；旧 `/cache` 和
  `/opt/host/vnf/austinov/model-tuning-lab` 不存在。尚未证明它与旧物理主机相同。
- 找到仓库：`/home/chicaihong/ascend/qwen36-resume.61jWrLqC/model-tuning-lab`。
- 该仓库登记 **1 个工作树**，工作区干净；分支
  `work/qwen36-yyp-maintainer-resume-20261202`，快照 `d8c3ffd1`。
- 当时此分支没有 upstream，比已发布 DAMP 提交 `6124711b` 多 330 个提交。
  12 月 18 日已核实远端包含该快照，主机当前的跟踪配置和未提交改动仍需现场核对。
- 这里的最新交接包含 Qwen3.8 / BOLE / DeltaLog 等分支实验，不能算作
  `main` 已集成成果，也不授权本轮启动或终止任何实验。

上述数量只覆盖已定位的这个仓库，不宣称整个物理主机仅有一个工作区。
旧 chicaihong01 主机工作树及其是否仍被任务使用，尚未重新核实。

</details>

## 接续与归档规则

1. 重新发现连接节点，验证路由、主机身份及仓库实际路径；不缓存 peer ID。
2. 获取远端引用，检查工作区修改、领先提交、任务合同和资源占用。
3. 把已验证的小范围复用改动单独集成；不整体合并未经验收的实验分支。
4. 删除远端分支前，必须验证 exact tip 已合入 main 或已有明确的保留决定及
   不可变远端归档标签；不要把归档操作当成任务成功判定。
5. 本地工作树只有在干净、已发布、无进程/挂载/租约/依赖使用且任务可回收时
   才移除。主机未连接不构成可回收证明。

历史治理记录继续保留：
[2026-09-12](BRANCH_CONSOLIDATION_20260912.md)、
[2026-09-14](BRANCH_GOVERNANCE_20260914.md)。
