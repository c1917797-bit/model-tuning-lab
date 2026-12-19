# HYPIC 设备记录复核

在 cch910 上只读回放。原始记录保留在主机，仓库只带[汇总与文件摘要](../.agents/workstreams/device-evidence-20261219/receipt.json)。未申请设备、启动服务或重新穿刺。以下为不同版本的独立证据。

## v2p2 · 0.23

| GSM8K 场景 | 原生答对 | 插件答对 | 复核 |
| --- | ---: | ---: | --- |
| 普通 C1 | 1268/1319 | 1268/1319 | 1319 条同文，未证明热路径 |
| 普通 C16 | 1271/1319 | 1266/1319 | 900 条同文，保留质量失败 |
| 显式热路径 | 1243/1319 | 1249/1319 | 17 条转对，11 条转错，净增 0.455 个百分点 |

ascend-model-quality-evaluation 使用归档评分逻辑重算。普通组 sample_id 只有一个取值，须用 index 和 sample_id 联合配对并核对参考答案。热组按清单 ID 和候选请求关联 1319 × 4 rank × 64 层，共 337664 条命中、写入回读与解码交接记录。另有 1024 条控制记录不计分。净增不能证明无损，也不能用零命中场景解释缓存效果。

ascend-benchmark-evidence 按每臂每轮 40 条、每条 1024 个输出 token，以总输出除以首请求开始到末请求结束的时间。两种调度各三对，共 480 条。先算每一对的吞吐相对变化再取均值。同步提高 35.13%，异步提高 38.04%。完整 audit_pairs.py 调用超时。这里独立复核了逐条计时、输出长度、请求唯一性和汇总吞吐，性能组的全部激活与模型绑定检查尚未确认。不能据此推断单请求延迟或其他版本收益。

## 0.30 · 插件 dev5

runtime-monkeypatch-delivery 的原生 A 与插件 B 服务记录、SSE、进程身份、四 rank 命中与退出清理已由归档审计程序核对。两条 512 token 请求每 rank 各命中两次，分别有 419 和 488 个位置不同。缺状态回读，保留 diagnostic_only。没有 B 卸载后恢复原生 A 的完整证明。10 月 4429e35 的 LongBench 仍为 REJECT_OR_QUALIFY，禁止部署。没有据此晋级全部 Skill。

## 复核命令

新克隆运行 `python -B scripts/verify_device_evidence.py` 仅检查汇总一致性。主机使用[归档工程](https://github.com/c1917797-bit/model-tuning-lab/tree/6c549836bb778e0d3c8370632d13bd8f3cfa7588/projects/hypic-paper-ascend-20261209)，将 P 指向该工程，D 指向 continuation-48h-20261215T074500Z，Z 指向 continuation-7d-20261217T090302Z，F 指向与收据 fixture_sha256 一致的 hypic_32k_tp4_manifest.json。使用受信的只读目录，在 main 根目录执行。

```sh
python3 -B -I scripts/verify_device_evidence.py --archive "$D" --project "$P"
python3 -B -s "$P/validation/audit_hypic_v2p2_reload.py" "$Z/hypic-reload62-A.1IXhBODj" "$Z/hypic-reload62-B.ucTnJx7f" "$F" > "$NEW/reload.json"
python3 -B scripts/verify_device_evidence.py --reload-json "$NEW/reload.json"
```

NEW 应为新建的独立输出目录。审计只读取历史数据。当前拓扑、进程与卡号需另行核验。
