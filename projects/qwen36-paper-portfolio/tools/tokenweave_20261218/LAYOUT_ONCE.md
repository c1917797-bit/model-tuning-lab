# 纯解码同成员单次排位诊断

参照 [HYPIC 08](../../../hypic-paper-ascend-20261209/reports/HYPIC_FREE_030.md) 的物理位置干预。本实验保留 [原始自由放行、观察及复判程序](OBSERVE.md)。原生 MTP1 与 APC 始终启用。两臂都加载相同观察器与排位插件，Bobs 额外加载原有 TokenWeave measure。两臂均不计入原生计时或正式验收。

## 明确的干预

只在同步 V1 原生 `_may_reorder_batch` 返回后、`refresh_metadata` 前介入。对首次已放行同一批 32 个解码请求，每路均有一个草稿且调度 2 个 token，共 64 行，按本机 prompt 的小端 uint32 摘要稳定排序。使用原生 `swap_states` 更新请求物理行，不等候缺席请求、不重试、不丢弃、不读取任何参考输出或历史顺序。预填充、混合批、部分批、少草稿与减员都不做新干预。后续只检查完整批是否自然保持排位。

vLLM/Ascend 0.30 的同步调度仍有非阻塞接受计数回传，排位前等待原生 event。同步模式下按当前请求顺序从 input_batch 发布该计数，不自行二次变换。交换前后逐请求检查活跃 token 和掩码、已生成序列、草稿、进度、接受计数与全部组的 KV/SSM 块表行，保留前一步映射、采样缓冲与本步调度计划。记录只含本地摘要、位置和检查结果。核对块表不能代替 GDN/SSM 内部张量逐项数值验证。

## 运行和复判

沿用 OBSERVE.md 中的授权、MAIN 锁、绝对路径、冻结请求、两次预热、同时放行、超时、清单、证据保留、独立新 S 和不同阶段唯一标签。原来所有文件保留原始 LF 哈希，附加 `layout_entry.py`、`tw_layout.py` 和 `audit_layout.py`。离线测试需要 numpy，实际入口不额外安装依赖。不要复用此前未排位的 Aobs 或 Bobs 目录。下面的 run 只作为 MAIN 载荷，每个作业单独获取并释放 TP4。

```bash
python3 -B test_layout_once.py
args=(32768 --helpers "$D/pressure02")
python3 -B layout_entry.py plan Aobs "${args[@]}"
python3 -B layout_entry.py plan Bobs "${args[@]}"
python3 -B "$admit" --config "$R/YYP_LEASE_CONFIG.json" --wait-seconds 1200 tp4 "$TAG_A" -- \
    timeout -k 90s 2220s python3 -B "$PWD/layout_entry.py" run Aobs "${args[@]}"
python3 -B audit_layout.py "${args[@]}" --aobs "$AA" > "$S/placement-A.json"
python3 -B "$admit" --config "$R/YYP_LEASE_CONFIG.json" --wait-seconds 1200 tp4 "$TAG_B" -- \
    timeout -k 90s 2220s python3 -B "$PWD/layout_entry.py" run Bobs "${args[@]}"
python3 -B audit_layout.py "${args[@]}" --aobs "$AA" --bobs "$BB" --detail > "$S/placement-pair.json"
```

AA 和 BB 是对应唯一标签的已关闭 MAIN 根目录。Q64 将参数组改成 `args=(65536 --helpers "$D/pressure02" --frozen "$D/natural-q64.QArrOr70/private/frozen.json")`。若驻留不足 32、任一槽缺少草稿、无实际交换、两臂成员不一致或后续完整批次失去稳定位置，均不签发排位成功。无可用完整批次时，不为制造命中而更改驻留、长度或放行协议。

审计核对四秩源文件与 PID、成员及首次真实采样位置、前一个已交付 token 摘要、当前实际草稿摘要、完整 HTTP 及 token 位置。首差分为两组排位前、只有一组完成排位、两组已排位的完整批、后续减员。明确区分介入前已经产生的首差。即使后续同槽仍然存在不同的输入分块、此前状态、相邻成员与时间步，不据此宣称同调度或唯一因果。退出 0 仅表示诊断证据可读且检查项完整。
