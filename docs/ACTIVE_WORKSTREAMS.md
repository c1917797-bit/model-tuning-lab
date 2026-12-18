# 分支与工作区入口

用 `git ls-remote --heads origin` 查询实时分支。Git 分支、主机工作树和任务执行状态应分别核实。分支存在或提交较旧均不能证明任务正在运行，也不能单凭年龄删除工作树。

## 2026-12-18 远端核对

治理开始时有 13 个远端分支。下方 12 月 9 日的 10 个分支仍在，另有以下三个。

- `work/qwen36-yyp-maintainer-resume-20261202` 的 `22ef44bb` 包含已记录的主机快照 `d8c3ffd1`。恢复时先核对主机当前 HEAD。
- `work/cannbot-operator-evidence-20261217` 的 `dc7730de` 已进入 `main`。
- `work/310p3-msprof-feedback-20261217` 的 `aa7e8192` 已进入 `main`。[310P3 算子案例](../.agents/skills/ascend-operator-optimization/references/standalone-310p3.md) 记录了计分失败、采集缺失和切块方案的实测对比。

## 2026-12-09 治理后保留的 10 个分支

按用户追加指示，**两个 HYPIC 分支继续保留用于迭代，均不归档、不删除**。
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
Sparse Prefix 和 Tail-Replay 仍记录后续验证义务，继续保留。

DRRQR 的全部历史保留于
`archive/retired-20261209/paper-to-ascend/drrqr-qwen38-result-not-met`；
它仍可用于查阅和恢复，不进入当前分支清单。此举不是删除主机上的工作树。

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
