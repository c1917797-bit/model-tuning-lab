# 维护者如何从新报告中学习

[经验接收](../.agents/skills/mst-experience-ingestion/SKILL.md)负责检查证据来源，[Paper-to-Ascend](../.agents/skills/paper-to-ascend/SKILL.md)保留每个版本的正式结论。[指标图](../.agents/metric-graph.json)决定哪些观察值得复核。它可以增加和组合指标，不能代替论文验收、触发设备任务或发放部署许可。

## 在完整克隆中复用

需要 Python 3.11 或 3.12、Git 和 PyYAML 6。使用完整历史和归档标签。在根目录执行以下命令。

```sh
python -B scripts/maintainer_evolution.py --check
python -B scripts/maintainer_evolution.py --input /path/to/reports --scope checkout
```

第一条重建规则并核对已发布版本。第二条接受一个文件或仅含报告的目录。它用当前规则对新材料分流，另列从本批材料拟合的 preview。两者分开，避免将拟合成绩当泛化效果。外部报告不会写回仓库或发给外部模型。报告、文件名和命令输出可能包含业务信息，请留在获准环境中。

要参与后续自动学习，只提交经过脱敏、授权、来源可追溯的摘要到 `.agents/observations/<scope>/<run>.md`，也支持 .log 和 .txt。同一 scope 表示指标语义、协议和负载可比较，run 对应一个独立实验。标识使用小写字母、数字、短横线或下划线，以字母或数字开头，最长 63 个字符。历史对照占用 hypic 域的 oct07、oct13、r19、canary 和 dev5。不要上传原始数据、私有日志、提示、密钥或模型输出。

## 识别新指标

举例，两个不同区域的结算流程按同一协议统计。第一份报告用自然语言。

```text
Conversion improved from 10% to 11%.
Queue time (lower is better) fell from 2 s to 1 s.
```

第二份报告用表格。指标可以使用中文，例如“转化率（越高越好）从10%升至15%”。不同语言的名字需要明确对齐。

| Metric | Baseline | Candidate |
|---|---:|---:|
| Conversion (higher is better) (%) | 12 | 8 |
| Queue time (lower is better) (ms) | 800 | 500 |

[解析器](../scripts/pg/observations.py)识别成对数值、单位、已知目标、显式偏好、明确的 improved 或 regressed 反馈、分母一致的正确数和特定的 Canary 答案对。独立的 rose 或 fell 只表示数值变化。记录规范化换行后的全文 SHA-256 和行号。代码块、引用、未支持的语句不用于推断。解析范围有限，必须核对抽取的指标、上下文和行号。未知方向、新单位和无法比较的记录保留待核查。只靠摘要无法证明实验独立、排除伪造或找回所有否定语义。

[学习器](../scripts/pg/metric_learning.py)按域生成单指标和两两组合的表达式。单项收益是有方向的相对变化，越低越好时反转符号。组合取两者较小值，任一项退步都保留风险。例如转化率提高 150% 而排队耗时增加 100%，组合收益为 −100%。每项需两份不同来源且各自数值对不重复的记录。逐来源比较大小关系，再注入单项退步、全部改善和缺项检查。零基线不计算相对变化。正确率不与性能合算，计数走[原有质量图](PG_AUTONOMY.md)。已发布的目标、单位、历史证据摘要或负例路由发生冲突时停止发布。

每份材料最多 1 MiB、每行最多 4096 字符，最多 64 条观察和 16 个可组合指标。仓库最多 120 份增量报告和 256 条规则。超过上限须明确拆分或评审。新领域无需改写五个质量谓词，但仍受上述表达式语言限制。当前不自动生成任意 Python、业务价值取舍或统计显著性阈值。

## 如何读回放

- review_gain 提示复核收益，qualify 提示限定范围，risk 保留退步，stop_scale 阻止扩大测试，reconcile 要求补证。局部标签与整份报告的处理意见分开。缺项和未知指标不会自动获准。
- 10 月两份性能材料的英文段落和汇总表共同支持 TPOT、TTFT P95、输出吞吐量及三个组合。分别使用各自的配对值，不混合版本计算收益。TPOT P95 和批次时长只有单份支持，因此第二份报告仍提示补证。
- 10 月 LongBench 227/381 降到 219/381，保留 REJECT_OR_QUALIFY。GSM8K 不能覆盖此结果。Canary 答 A、参考 D，阻止扩大验证。12 月 C1 持平、C16 退步、显式热路径提升分别复核。五份材料共 14 条观察，属于回放和规则一致性检查，未重跑推理。

## 定时运行与恢复

[GitHub Actions](../.github/workflows/maintainer-evolution.yml)在 main 的证据或学习器变更时、手动触发时和每日 UTC 02:43（北京时间 10:43）执行。GitHub 调度可能延迟。原有每周只读审阅独立运行。新任务不依赖本机常驻服务或推理模型。它不运行原有按需启用的本地 GGUF 优化器。

无变更时只做离线重建、对照检查和摘要。若规则改变，先运行全量检查，再用独立工作区重建同一文件、比对 Git 对象、复核 main 基线并仅快进推送指标图。远端拒绝写入、工作区漂移或校验失败都保留原版本。手动等价检查如下，--update 只更新本地指标图。

```sh
python -B scripts/maintainer_evolution.py --update
python -B scripts/maintainer_evolution.py --check
python -B scripts/verify_main.py
```

设置仓库 Actions 变量 METRIC_READ_ONLY=1 可暂停自动写回，也可禁用本工作流。需要回滚时先暂停，保留原始材料和失败记录，在评审分支中成对恢复规则和相应输入版本或修复解析器，再运行上述检查。不要通过删除负例让校验通过。
