# 三片内部残差直接交接

[ALT §4.2 和图 5](https://wanhaoran.github.io/assets/papers/alt_eurosys.pdf#page=6)让生产者直接输出下游需要的布局。[TASO §2.1 和图 3](https://cs.stanford.edu/~zhihao/papers/sosp19.pdf#page=4)将按原边界切分定义为对应拼接的逆操作。本次将这两点用于已经验证的[三片 ALT](MIXED21.md)。没有改变 Q 的三次投影、矩阵乘形状、切点、归约、Attention、GDN、状态写回或采样。

## 和原版的差异

每层输出的残差为三块连续 BF16 张量，行数为 `k, k, n−2k`。A 在主流拼成一个连续张量，下层用 `narrow` 再拆回原三片。B 用带通信流、置换对象和切点的 `ResidualPieces` 保存同三块张量，下一层直接逐个使用。两侧沿用 12 区排位、三片时序和两层主机队列。

只对层间使用。首层从原序获取，最后一层恢复完整逻辑顺序。每个接管步的内部 62 条边各删除一次拼接和一次消费完成事件。以 7200 行、5120 列 BF16 为例，每边少一次约 70.31 MiB 的读和一次同量的写。原来的 `narrow` 是视图，没有计入额外流量。实际设备传输、分配峰值和收益都需要单独测量。

## 所有权和失败路径

- B 的三片在通信流的第二次 AddNorm 分配，同一流的下层第一次 AddNorm 直接读取。测量阶段主流不读取这些张量。通过原 ALT 标志和 `pending_alt` 持有引用，接收时检查同一流、置换对象及切点。每片输入继续由 `producer` 保持到读取完成事件已经交接。禁止重放失败的集合通信。
- 核对阶段主流已经等待三次 AddNorm2，再额外拼接残差，与逻辑行参考逐位比较。即使拼接抛错，`finally` 也在通信流排入等待主流最后一次读取的事件后才释放源块。残差没有转移给另一条通信流。首末层及异常收尾沿用冻结的三片实现。
- `alt22_flow.render_live` 仅替换内部边的验证读。实际线上量测仍需从父部署新建独立变体，按先 verify 后 measure 的顺序运行。CPU 测试使用真实 ALT Block、缩小通道宽度、模拟流，覆盖 63 段接管、62 次身份交接、189 项无损检查、单比特错误和失败回送。它没有模拟硬件内存分配器。

## 复现四帧 TP4

本地检查用 `python -B -m unittest test_alt22`。yyp 的 R、D、G、MAIN 与[原回放协议](paper21_TASO.md#yyp-本机执行与复核)相同。A 直接读取 `D/tw21tl` 的三片四文件版，清单 SHA-256 为 `5a09b4ec6b2abe04f1addeb5686308a9ad4c10c3f3391a5baafa4fb2a044901d`。保留现有 `D/tw19depth6` 用于载入原始真帧及冻结辅助模块，禁止以其两片实现替换 A。所有原始输入及回执留在本机。

```bash
set -euo pipefail
set -C
umask 077
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3
export Q38_TW_LIB="$D/tw35" Q38_FFN_LIB="$D/tw19ffn" Q38_VARIANT="$D/tw19depth6"
C="$R/q38tw-frame03.RBT4Om1Z/candidate"
src="$G/projects/qwen36-paper-portfolio/tools/tokenweave_20261218"
admit="$G/.agents/workstreams/qwen36-damp-ascend-20261006/yyp-device-admission/main_admit.py"
tmp=$(mktemp -d "$D/alt22.XXXXXXXX")
cd "$tmp"
for file in alt22_flow.py alt22_replay.py alt22_owner.sh paper21_replay.py alt_edge.py depth_replay.py depth_owner.sh; do
    cat "$src/$file" > "$file"
done
bash -n alt22_owner.sh
python3 -B alt22_replay.py "$C" > plan.json
pin=$(python3 -c 'import json; print(json.load(open("plan.json"))["pin"])')
tag="tw22-edge-$(date -u +%Y%m%dT%H%M%SZ)-$$"
printf '%s\n' "$tag" > tag
runtime=/home/chicaihong/ascend/vllm-ascend030-runtime.ZmIQP1Jk/exact-image-python
python3 -B "$admit" --config "$R/YYP_LEASE_CONFIG.json" --wait-seconds 1200 tp4 "$tag" -- \
    timeout -k 90s 660s bash "$PWD/alt22_owner.sh" "$runtime" "$C" "$pin" \
    "$Q38_TW_LIB" "$Q38_FFN_LIB" "$Q38_VARIANT"
owners=("$R/$tag".*)
test "${#owners[@]}" = 1
(cd "${owners[0]}" && grep -qx 0 exit_code && sha256sum --quiet -c SHA256SUMS)
python3 -B alt22_replay.py "$C" "${owners[0]}/results" > report.json
sha256sum plan.json report.json
```

两臂以同一原生残差构造各自上游的真实内部格式。A 的输入在主流连续，B 的输入在通信流独立分配。计时包含原生投影、归约、等待、归一化输出和 Q 的完整恢复、各自生产下一层所需残差格式。前置输入构造和专用于判定的原序恢复都在计时外。两组均有 2 对预热和 12 对计量，每组连发 6 次，按最慢秩均摊。每帧留存批检查全部返回，其他批检查尾次。四帧共 1920 项 BF16 有限性和位型检查。

查看 `pieces_vs_three`。四帧中每帧的配对设备和墙钟中位节省均为正、分别至少赢 7/12、两种先后顺序一致且常规峰值不增，再建议跑整模。四个 Q32 独立真帧不能证明连续跨层收益、自由调度无损或 Q64 性能。
