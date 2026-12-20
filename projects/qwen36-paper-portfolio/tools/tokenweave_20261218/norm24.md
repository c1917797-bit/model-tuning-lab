# 混合预填充中把布局恢复推迟到 GDN 的小投影之后

依据 [ALT §4.2，图 5](https://wanhaoran.github.io/assets/papers/alt_eurosys.pdf#page=6) 的消费者布局传播，用 [TokenWeave 三片](tri21.md) 和 [ALT 残差直传](alt22.md) 已有的行置换。上次 [TASO 投影合并](paper21_TASO.md) 改动了 Q 的 GEMM 行数，本次保留每片原来的 Q 投影、两流栅栏和归约，只改下一层对 AddNorm2 结果的消费。保留 [VTC 直写](PAPER22.md) 所需的逻辑行序，但四帧到达其上游投影即止，未执行卷积、GDN 递推或 VTC 写回。

设 P 为打包行置换，X 为逻辑行序的 AddNorm2 输出，W 为本秩的 BA 权重。A 先把 PX 恢复成 X，接着求 XWᵀ。B 先求 (PX)Wᵀ，再对 24 列结果施加 P 的逆置换。实数等价仍需核对 BF16 位型。下一层是普通注意力时，QKV 已由三片计算完成，B 在计时中省去 X 的拼接和重排。所有路径都保留主流读完 AddNorm2 后对分配流的通知，检查用的额外读操作单独加栅栏。

| 原机步骤 | 下一层 | B 保留的操作 | 每秩每段减少的逻辑读写量 |
|---|---|---|---:|
| 17，7184 行 | 4，GDN | BA 后恢复 24 列 | 139.655 MiB |
| 35，7200 行 | 3，普通注意力 | QKV 恢复 | 281.250 MiB |
| 48，7722 行 | 20，GDN | BA 后恢复 24 列 | 150.113 MiB |
| 55，7218 行 | 15，普通注意力 | QKV 恢复 | 281.953 MiB |

按 BF16 每元素一次读和一次写共 4 字节估算。未计索引、缓存、临时内存、重叠或算子选择，不能换算成实测带宽和吞吐。

按[上轮单次诊断](PAPER23.md) Q32 112.841 秒、Q64 390.085 秒和[此前的估算](PAPER22.md) 68、272 个合格步，假定每步 63 段且节省全落到墙钟。将两类实测配对节省按 47 个 GDN、16 个普通注意力加权，每段平均净省约 0.261、0.225 ms 才有再增 1% 吞吐的空间。单靠本项填满相对原生 30% 的缺口分别需 4.101、3.316 ms。该估算用来选择后续实验。重放未覆盖首尾残差边界，两档也不能共用一组计时结论。

## 证据和准入

- [原始四帧](tw_inputs.py) 来自 Q32，覆盖四秩。原生服务保留了 res2、norm2、q，没有保留 BA 输出。独立 BA 参考用留存的逻辑 norm2 和原模型相应层权重做一次完整 linear。按 Qwen 非交错布局将 b、a 两个 [48,5120] 权重各切 12 行，再按 b、a 顺序拼成本秩 [24,5120]。核对索引、四份 BF16 张量及分片摘要，设备回读须与分片字节相同。对照实际服务中两层的四秩权重摘要和格式，未核实前只作检查点重建诊断。
- 两臂采用 [XY23](xy23.py) 的 A 切分、同一组真实张量、相同权重格式、相同两流和最多两次排队。每次连续提交 6 个段。每帧每臂先检查一次全留存，再交替 AB、BA，2 对预热、12 对计量。每组计时后检查末次。所有输出须 BF16 有限且逐位相同，任一秩失败即阻断。成功应覆盖 672 项留存、1568 项末次，共 2240 项，其中 320 项为重建 BA。
- 逐帧取四秩最慢时间再除以 6，设备和墙钟分别比较。两种计时各需至少 7/12 胜，配对节省总体中位数、AB 顺序和 BA 顺序的中位数均为正，常规峰值不得升高。达标只能进入独立留出复测。不得外推到其他形状或 64K。
- 上线前还需核实实际 FX 消费者。当前 [tw_live.py](tw_live.py) 按 norm2 张量指针辨认 Q 投影，不能直接返回三片对象或把打包的 norm2 交给未改造的 BA。若有额外消费者、未知布局或旁路，必须在进入有状态路径之前保留原始调用。线上仍需同输入原生逐项重算、自由调度逐 token 和独立三轮整模配对。

## 原机复核

沿用 [上一轮目录定义](PAPER23.md)。R、D、G 分别是授权根、部署根和维护者仓库。设置 Q38_BA_FMT 为服务实测值，2 表示 ND，29 表示 NZ。禁止把 RAW 或权重复制离机。下列命令只生成计划。

```bash
set -euo pipefail
set -C
umask 077
export Q38_BA_FMT=${Q38_BA_FMT:?requires observed BA weight format}
export Q38_TW_LIB="$D/tw35" Q38_FFN_LIB="$D/tw19ffn" Q38_VARIANT="$D/tw19depth6"
C="$R/q38tw-frame03.RBT4Om1Z/candidate"
src="$G/projects/qwen36-paper-portfolio/tools/tokenweave_20261218"
work=$(mktemp -d "$D/tw24norm.XXXXXXXX")
cd "$work"
for f in depth_replay.py depth_owner.sh tri_tree22.py tri21_flow.py xy23.py xy23_owner.sh norm24.py norm24_owner.sh; do
    cat "$src/$f" > "$f"
done
bash -n norm24_owner.sh
python3 -B norm24.py "$C" > plan.json
pin=$(python3 -c 'import json; d=json.load(open("plan.json")); print(d["pin"])')
python3 -c 'import json; print(json.load(open("plan.json"))["ba"])'
```

使用 [norm24_owner.sh](norm24_owner.sh) 作为 MAIN 的新 TP4 阶段。实参按顺序为镜像 Python、C、pin、Q38_TW_LIB、Q38_FFN_LIB 和 Q38_VARIANT。继承相同的 Q38_BA_FMT。结束后释放设备，核对实际 owner 的退出码及 SHA256SUMS。用 `python3 -B norm24.py "$C" "$owner/results" --pin "$pin"` 重审，仅在新路径保存报告。CPU 合约测试在工具目录运行 `python -B -X utf8 -m unittest -q test_norm24 test_xy23`。
