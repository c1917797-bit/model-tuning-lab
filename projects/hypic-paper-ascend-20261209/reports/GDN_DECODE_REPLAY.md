# Qwen3.8-27B · 满批 MTP1 原生 GDN 层图回放验证

## 实验目的与范围

[五条首差归因和四卡分析](HYPIC_BS32_ORDER_AND_BUDGET.md) 表明，原生前缀缓存已经覆盖 16128 个共享 token，HYPIC dev5 只在一条请求复用首层归一化的 256 行。保留独立插件架构，另测满批解码的图回放。它减少重复下发，未跨请求复用计算结果。这项实验与原 HYPIC 整层跳过、BOLE、DeltaLog 分开计量。

- yyp 同一已核验节点，物理 2–5，TP4。Qwen3.8-27B BF16，vLLM 0.30.0+empty，vLLM-Ascend 0.30.0，原生 MTP1，FP32 SSM，eager 同步调度，预算 8064，APC 896。两次 32768/512 预热，32 个并发计量请求各 32768/512。关闭 profiler。模型和框架文件均未改写。
- [独立验证插件](../validation/gdn_layer_replay.py) 通过 `vllm.general_plugins` 显式挂接。仅在每条请求各有一个草稿且全批恰为 32×2 行时启用。前四个满批步保留原生，之后捕获 48 个线性注意力解码层，每层各用一个 NPU 图，保留原投影、递推、MLP 和归约。全注意力、预填充、非满批和 MTP 草稿模型继续走原有路径。
- 每步更新状态索引、查询起点、接受数、有效长度及输入，校验缓存地址。验证时先在同一模型、同一组状态槽执行原生层，保存原生结果，恢复入口，再回放。按字节核对隐藏输出、残差、所选卷积和 FP32 SSM 状态。首次捕获后再恢复入口以免重复递推。限定于该诊断服务，无生产默认启用，未保证其他形状、并行策略或缓存连接器安全。
- 原始状态仅在原机瞬时使用。每个 rank 记录进程身份、层、步数、成功比对数与失败信息。审计器另从 HTTP、SSE、运行身份、服务日志、worker 和清理回执复核。对照必须保留全部 34 条完整输出。相同请求计划不能替代相同的服务端执行记录。

## 首次诊断保留失败

对照为原生 B 排列 `hypic-tr51c.VCPwURlo`。首次验证 `hypic-gdn52.xu0LP6BG` 同样按诊断排列发起，使用独立原型 SHA-256 `d4253a570a55896552a62251bb37003d9199a1cc4a65365a79adff81d17fb09e`，未加采样器观察。每秩 185 个满批步中回放 181 步，合计每秩 8688 个层次调用。第 5、6、7、16、64、128、180 个满批步做了整层抽检，每秩 336 次通过。

**仅 33/34 输出完全相同。** 请求 24 在第 352 个位置由 271 变为 21，共 161 处不同。客户端提交次序符合计划，首 token 到达次序中 24 与 01 对调。24 的全部输出与另一原生 A 排列下的结果一致。首次原型没有记录服务端实际次序，无法据此排除层内错误。原机判定 `hypic-gdn52-verdict.IgODUmSl/result.json` SHA-256 为 `712f520498b52496d036154157d785a0c868358d644fd86ffb253ba0b58aa953`，退出码 2。

以下为失败诊断的原始观测。原生侧启用了采样观察器，候选侧包含状态抽检，两臂的观测成本不同。严禁将数值用于性能验收。

| 观测 | 原生 B 排列 | 回放抽检 |
|---|---:|---:|
| 满批解码步中位 ms | 224.33 | 94.34 |
| 满批 185 步合计 s | 41.739 | 27.689 |
| 输出吞吐 tok/s | 106.425 | 118.352 |
| 平均 TTFT s | 48.913 | 48.876 |
| 平均 TPOT ms | 188.805 | 159.628 |
| 平均 E2E s | 145.393 | 130.446 |

满批步中位耗时下降约 57.95%。首次捕获与校验的单步花费 4.898 秒。含捕获和抽检时，满批总耗时减少 14.050 秒。混合阶段仍消耗约 91 秒，71 个非满批解码步仍花 16.73 秒。即使拿两份原始吞吐相除得到约 +11.21%，也不能作为无损净收益、三轮结果或 HYPIC 论文复现。

## 全量复查

后续插件在所有接管步做相同的双算检查，同时打开原生对照所用的采样观察器。全量版的 SHA-256 为 `a75dd748bdc4e8d07ad2dff0e00d02a60f0d33206174280b5bbb8ce325042134`。原机通过独立目录加载 `gdn53`，仓库按功能命名为 `gdn_layer_replay`，代码字节一致。测试工具不进入 HYPIC dev5 wheel。原始工作目录 `hypic-chain54.3OLNGQWU` 保留两阶段独立回执。先受控长程，再使用没有额外预热、无顺序干预的原始客户端。保留所有失败。

## 在目标机复判和复跑

先按[环境及输入路径](HYPIC_BS32_ORDER_AND_BUDGET.md)设置 P、R、F、U、J、B 和 N2。J 是冻结同时放行的原生 A1，N2 是诊断的原生 B 排列。两者不可互换。所有证据都保留在授权主机。验证器不加载模型。

```bash
cd "$P/model-tuning-lab/projects/hypic-paper-ascend-20261209/validation"
python3 -B test_decode_replay.py
python3 -B audit_decode_replay.py "$N2" "$R/hypic-gdn52.xu0LP6BG" "$F" "$U"
# 上一条为历史拒绝样本，应退出 2
python3 -B audit_decode_replay.py "$N2" "$R/hypic-gdn53.WIOZCDbs" "$F" "$U"
```

插件源码与验证器分开。准备工具在独立目录注册通用入口。捕获失败、状态差异和未覆盖 48 层均使该次验证失败，不允许吞掉异常并将原生结果计作插件。以下仅在该目标机重新核验授权、时间、模型、环境、绑定和四卡空闲后使用。入口会重新取得 MAIN 锁，并创建唯一证据目录。受控组保留诊断预热，原同时放行组不加额外的 256 行预热，也不替换客户端放行逻辑。

```bash
D=$(mktemp -d "$R"/replay-verify.XXXXXXXX)/sites
python3 -B prepare_trace.py "$D"
python3 -B map_trace.py "$F" "$J/native" "$B/candidate" "$D/observer/maps.json"
(
    set -e
    export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3
    for arm in control replay; do
        bash "$R/main-device-stage.sh" "gdn-$arm" timeout -k 90s 3000s \
            python3 -B "$D/launch_trace.py" "$arm" oldB
    done
)
```

用新创建的原生和回放目录替换下方的 CONTROL 和 CANDIDATE。受控复判退出码 0 要求输出、实际调度和目标采样一致。退出码 2 为输出分歧，3 为证明不完整，其他异常须检查原始证据。

```bash
python3 -B audit_decode_replay.py "$CONTROL" "$CANDIDATE" "$F" "$U" &&
    ASCEND_RT_VISIBLE_DEVICES=0,1,2,3 bash "$R/main-device-stage.sh" gdn-simultaneous \
        timeout -k 90s 3000s python3 -B "$D/launch_trace.py" replay simultaneous
# 用该次打印的证据目录设定 SIMULTANEOUS
python3 -B audit_decode_replay.py "$J" "$SIMULTANEOUS" "$F" "$U"
```

正式性能必须保留同样的原生 MTP1、APC、输入与调度条件。对两臂关掉采样观察、性能分析与逐层双算，另行核对命中与版本。禁止用验证路径的吞吐替代正式结果。
