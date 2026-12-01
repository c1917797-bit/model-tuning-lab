# DeltaLog 输出精度下界与 BOLE 四卡交接

## DeltaLog · 现行 N16 判据

B1 第 0 步 decode 的真实返回为 BF16，形状为 `[1, 12, 128]`。按原 oracle 从留存的初态和输入重建 1,536 个 FP64 参考值，再为每个值选取相邻 BF16 可表示值中误差最小者。生产输出在 **1,536/1,536** 个位置均已达到最小误差。

原 `consume.py` 将每步 prefill 与 decode 纳入同一组逐项检查，每项必须同时满足输出、状态和相应逐位条件。输出指标为最大绝对误差除以 FP64 参考的最大绝对值，分母下限为 10⁻³⁰。

| 同一帧、同一 FP64 参照 | 实测或计算值 |
|---|---:|
| FP64 参考的最大绝对值 | 0.0011669891394831728 |
| 任何 BF16 输出可达到的最小最大绝对误差 | 0.0000035877578183321664 |
| BF16 最优输出误差比（生产输出也达到此值） | 0.0030743712147322 |
| 原输出误差比上限 | 0.00303 |

最优值仍比上限高 **1.4644%**，这一个输出已经足以使原 N16 判定失败。在这组返回 dtype、参考、指标和上限下，改内核或换卡都无法消除该差距。先保留原 FAIL，再核对产品是否必须返回 BF16。若另行批准新返回 ABI 或按指定 dtype 舍入后的参考进行比较，新比较应独立记账，并与原判定并列。这一证明只覆盖该 decode 的 BF16 输出。FP32 末态的误差定位见[前次交接](HANDOFF_DUAL_32FRAME_AND_WORKER_FRONTEND_20261201.md)。

原始证据保存在本窗口的 `DELTA_FROZEN_B1_DECODE_BF16_OUTPUT_FLOOR_20261201.json`，SHA-256 为 `9f5e00230dd07dae2a547df7da71a47568b010c7bdc32b2b0f3f2452e07dec81`。无需为证明该下界再跑同一帧。

| 主机原件 | SHA-256 |
|---|---|
| B1 第 0 步帧 | `4616ebcf051ab7f013781e9ce9a45a7b2930cc6a0170ff5c15af7f566687a534` |
| 关联 decode 侧车 | `fe056642ad5f7434c4f2fd32f73e261a2f8a319b655385c66e8ed33294e9dfe7` |
| 原 FP64 参考 `oracle.py` | `cd395a05dbfcb21f1104d617afb1fab6f80374016585e9096ca24d85c2cae97a` |
| 原数值判据 `consume.py` | `4c2c290181cee3d8c41dcac11fcc1d5dfd5d939c90d171fcf028950494e8a2c4` |
| 原 N16 独立资格回执 | `6da170be8f077382ea184eff03f077ddfbbcef8a182ffbe375000e19aed89556` |

## BOLE · 物理 0–3

人工修订将本轮设备池改为物理 0–3，并保护 4–7。原 4–7 调度者尚在等待，12:13:32 UTC 经原 operation、PID 和启动时间三项核对后退出。pidfd 已确认进程终态，当时没有自建模型子进程或输出。

新的 worker 入口复核了 477 个源码文件、99 个 helper、7 个父级引用。与已签 4–7 入口相比，10 个设备角色均精确复现原 0–3 范围变换。权重与索引、32K 配置、数值判据及 worker 身份采集保持一致。短验证配置为并发 1、32,768 输入、8 输出、两代；阶段上限 5,400 秒，清理上限 180 秒。

原生源码绑定在原 MA 以退出码 0 完成，实耗 88.542 秒。2026-12-01 12:34:03 UTC，MAIN 通过现场准入并取得物理 0–3 的四卡锁，启动原模型入口。operation 为 `exec-0000000000012448`，主进程 PID 为 804815，启动时钟值为 52666465。此时已确认入口启动。四个 rank 的实际模型加载、短 8 数值及独立消费结果须由这个原 operation 的后续回执确认。

| 窗口内主机回执 | SHA-256 |
|---|---|
| `SCOPE_PHYSICAL_0_3_20261201.json` | `dd89157b3462242a451d81b3ce690ce4e9f061d356710a85326361a626abfb70` |
| `RETIRE_SUPERSEDED_TP4_WAIT_4_7_20261201.json` | `123e2400646328055875a5006656cb0578adf30ac8a27781490d299ec11e3437` |
| `bole_prepare_20261201/native_worker03/NATIVE_WORKER_IDENTITY_PHYSICAL03_BOUND_HANDOFF_20261201.json` | `ad2f4063d690c9059de342519f64e12b63b0b91627945898795f2e4706eb717e` |
| `bole_prepare_20261201/tp4_main_dispatch03/MAIN_TP4_WORKER03_ADMISSION_20261201.json` | `e5789bac43031918dd703e500674a1d209427eae7acae1361c4a68e2960c5662` |
| `bole_prepare_20261201/tp4_main_dispatch03/MAIN_TP4_WORKER03_MODEL_STARTED_V1_20261201.json` | `a74e4558f26f5f3843dad3d7bd62eacff644ea7bc714ebd49f4ac4eba2e331c1` |
