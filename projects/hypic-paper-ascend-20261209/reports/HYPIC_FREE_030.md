# HYPIC 自由到达的长程逐 token 复核

2026-12-18，yyp/ma，物理 2–5 映射逻辑 0–3。Qwen3.8-27B BF16，TP4，vLLM 与 vLLM-Ascend 0.30.0，FP32 SSM，FULL_DECODE_ONLY，异步调度。**专门诊断长程差异**。沿用[上轮](HYPIC_LONG_DIAG_030.md)的 8 道 32768 输入题，温度 0，正常 EOS，最多 1024 输出。关闭 MTP 和 APC，保留四秩观测，不能计入 [Q32 或 Q64](../../../.agents/INFERENCE_GOAL.md) 的性能或任务精度。

## 判定方法

每波 8 个线程独立发送真实 HTTP 请求。第一波全部结束后再开第二波。不根据题号排序或回放，不读取另一臂的输出，不用单发代替并发。首个不同 token 按 1 起算，结束原因也要一致。完整的 HTTP 输出逐题对比。四秩执行记录检查提示、所有解码位置和批组成，前 5 步另绑定 rank 0 采样和 logits 摘要。仅第 30 题额外记录前填充末尾的 4 × 128 项状态和 0、1、2、4 层的定点摘要。后者覆盖每段内完整落入的 64 行窗口，跨切分边界的窗口不作相同处理。两臂分别检查观测是否存在，再比较共同窗口。

A 完全不加载 HYPIC。B 的热命中必须有调度记录和四秩各 128 项恢复读回。先独立核对第 30 题 A 分块、B 冷建档和 B 命中，检查冷建档的 16K 边界及各自的 32K 状态。再要求 A/A、B/B 和两对 A/B 均 8/8，前五步摘要相同，第 30 题最终状态零差异。单臂或旁路只能签出诊断报告。观测未覆盖的内部状态不声称相同。

## 05 · 同服务内区分旁路和命中

dev3 在 40960 批预算、16384 长提示阈值及 HCCL_DETERMINISTIC=true 下，先冷后热单发，再按命中、旁路、命中、旁路顺序运行四波。旁路用独立盐禁止接管，并核对实际路由。旁路与独立原生服务分列。

| 比较 | 完全一致 | 两次总输出 | 第 30 题首差 |
|---|---:|---:|---:|
| 命中重复 | 6/8 | 8037 / 8037 | 一致 |
| 旁路重复 | 2/8 | 8030 / 8057 | 317 |
| 旁路与命中第 1 对 | 0/8 | 8030 / 8037 | 3 |
| 旁路与命中第 2 对 | 0/8 | 8057 / 8037 | 3 |

命中重复时第 55、118 题分别在第 41、236 个 token 分歧。总长度相同无法证明输出相同。旁路重复时，第 30 题的分块为 8191+16384+8193 与 16384+16384。第 2 对在共同的末 16384 行上仍有不同。该段的行偏移和批宽分别为 2/40960 与 16386/32770。第 0 层 24 个共同秩窗口中，QKV、a 均无差异，b 有 1 处差异（起点 24512），GDN 核输出有 9 处差异。末态 508/512 项不同。这能把排查提前到预填充投影和递推，不能以抽样证明唯一根因。

## 06 · 固定块长与严格通信

两臂都使用 `--no-enable-chunked-prefill --long-prefill-token-threshold 16384` 和 `HCCL_DETERMINISTIC=strict`。当前版本在等待请求上先限制长提示长度，再检查剩余额度是否够用。该诊断组合有引擎支持边界，未用作部署默认。dev4 保留用户显式指定的对齐组合。B 只多一个独立 wheel 和 `--enable-hypic-aligned` 开关。对 05 同时改了多个因素，不能归因于某个单开关。

A/A 0/8，输出 7974 / 8016。第 30 题前两次均为 16384+16384。最后一段的行偏移和批宽为 3/32771、1/32769。第 3 个 token 分歧，末态 500/512 项不同。第 0 层 b 有 4/48 个不同秩窗口，最早采到的位置是 4096，该层核输出采样相同。在这个测试中，固定切点仍不足以固定批内位置和计算形状。

B/B 0/8，输出 7866 / 7843。两对 A/B 均 0/8，第 30 题分别在第 290、3 个 token 分歧。单发冷建档、热恢复与 A 的输出、前五步摘要、可比状态通过，未放宽并发判据。独立复判返回非零，报告逐字节相同。

## 07 · 每步分离预填充与解码

参考 [CoRun](https://arxiv.org/abs/2608.14376) 对执行形状的处理思路，自行使用 vLLM 公开调度器入口构造共同诊断条件。将计算预算限制为 16384，保留大批容量与 chunked prefill。已有预填充，或空位能接纳等待请求时，让解码让出当前步。连续让出上限 16 步，遇到空步下轮回到原生逻辑。调度器不读题号、参考结果或预知的波次。这是原理实验，未实现该文的全部方法。

A 的前填充实测 34 个单请求 16384 行步骤。两波都进入八路纯解码，第一批行顺序分别为 101/55/118/107/30/13/83/88 和 88/118/107/30/55/83/13/101。8 题的首步 logits 相同，第 2 步摘要全部不同。第 30 题的 16K 与 32K 状态分别 0/512 项不同，首个输出分歧仍在第 3 步。该步 1092、279 的分数由 30.5、30.375 变为 30.375、30.375。首轮和复测分别输出 8021、8160，完整一致 0/8。这个结果将下一处排查范围缩到恢复之后的纯解码，包括行位置和跨步输入。

## 08 · 检查纯解码物理行位置

受 [BlockLock](https://arxiv.org/abs/2611.06977) 固定执行形状研究启发，本次单独检验位置因素。保留 07 的在线预填充策略，在 V1 执行器已有的批内重排接口中，仅对本步已经放行的纯解码单 token 行按提示内容摘要确定物理位置。使用 vLLM 自有 swap_states 保持请求与状态的对应。不读题号、参考结果或历史到达表，不改变调度器的请求集合或顺序。相同内容维持原有相对位置。四秩分别记录重排前后映射，要求保留成员并核对实际采样槽位。不同批成员、不同错峰到达下尚无跨形状保证，诊断扩展没有装入交付 wheel。

## 原机证据

每一项均在 R 的独立目录，D 下的审计目录保存对应的全文件 SHA-256 清单。05、06 使用 natural01，07 使用 isolate01，08 使用 layout01。单个阶段服务退出为 0 仅表示执行完成，须以跨臂复判结果验收。

| 文件 | SHA-256 |
|---|---|
| hauto-B-long05.lpq5Qchs.evidence | 26133478e1735402c49f6616ff026a6928eba8a69b062c738471b55cf8f0a815 |
| free05.json | 279411619daf089e2315881588f1266cb9645034db752b620af3e08eaab37d08 |
| hauto-A-long06.mes48UeS.evidence | 90011291bbc982ed7d737c7e9144aeae3b5835635c17462a130543a5b4324b30 |
| hauto-B-long06.jZPXJh4a.evidence | dff2b29936e41fcfb082430feb5bb9937f517fa201b7b28a0a4d8878e0f2ef0f |
| pair06.json | 616db993a78b728cd569c65c8f0d0b47429620eeb35f2374ca5e9df976890b45 |
| hauto-A-long07.SuVZGZ7E.evidence | 90c93412b00eb6684fe3dc493e169458a4cb4c1a400c527da16a4a7cc0487700 |
| native07.json | 8160dc40b03d8d37fc0b32b69d017149433235b7e3f153708529978461437687 |

## 复核步骤

原机执行树为 `/home/chicaihong/ascend/qwen36-resume.61jWrLqC/execution-20261202T131927Z/continuation-7d-20261217T090302Z`，下记 R，D 为其下的 `hypic-c16-v030.ij5eJbRr`。原始请求、输出与观测文件不入 Git。仓库使用 [prefix_long](../validation/prefix_long/) 中的脚本。将目录复制到新位置，链接 D/qaauto/active.json，然后在副本执行。报告只输出摘要，不输出原始回答。严格对照出现差异时先输出 JSON，再非零退出。使用全新输出文件并保留退出码。

```bash
set -Cu
umask 077
D="$R/hypic-c16-v030.ij5eJbRr"
ln -s "$D/qaauto/active.json" active.json
python3 -B audit_free.py free "$R/hauto-B-long05.lpq5Qchs" --diagnostic-only > b05.json
python3 -B audit_free.py strict "$R/hauto-A-long06.mes48UeS" "$R/hauto-B-long06.jZPXJh4a" > pair06.json
python3 -B audit_free.py online "$R"/hauto-A-long07.* "$R"/hauto-B-long07.* > pair07.json
python3 -B audit_free.py layout "$R"/hauto-A-long08.* "$R"/hauto-B-long08.* > pair08.json
```

如需在原机新跑，先核实当前 MAIN 租约、物理卡及卡号映射、驱动与镜像、权重和输入，不复用旧锁和窗口。例子使用实验 08。06、07 分别改用 stage_blocks.py、stage_online.py。dev4 在两组间同一镜像下单独解包到 site，只给 B 指定路径。复核还需原机已有的 wheel 和启动计划，不能用重新构建得到的另一份二进制通过既有哈希检查。

```bash
set -euC
umask 077
tag=$(date -u +%Y%m%dT%H%M%SZ)-$$
dest="$D/new-$tag"
python3 -B stage_layout.py "$dest"
cd "$dest"
for f in active.json model manifest.json; do ln -s "$D/qaauto/$f" .; done
python3 -B compare_long.py
export YYP_MAIN_ADMIT="$REPO/.agents/workstreams/qwen36-damp-ascend-20261006/yyp-device-admission/main_admit.py"
bash run_long.sh A "hauto-A-$tag"
# 在审计目录先以 layout --diagnostic-only 检查 A 重复结果。A 可重复后再开独立 B。
bash run_long.sh B "hauto-B-$tag" --site "$D/auto/u04/site"
```
