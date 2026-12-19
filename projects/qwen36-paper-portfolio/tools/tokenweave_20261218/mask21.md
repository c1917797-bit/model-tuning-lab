# 在真实采样中观察 MTP1 的最小输出长度屏蔽

适用 Qwen3.8-27B BF16、vLLM 与 vLLM-Ascend 0.30、TP4、原生 MTP1 与 APC、8064 行预算、自由调度 32 路、32768 输入和每条 512 输出。保持冻结请求的 `temperature=0`、`min_tokens=max_tokens=512`、`ignore_eos=true`。

前序原生返回实验的 51,408 项投影边界比较全部逐位相等，17,408 个 HTTP 输出中有两项没有通过原始 top1 或并列检查。两项均为 rejected 的第二名，原始第一名是停止 token。`score21.py` 只能说明该现象与屏蔽规则相容。历史失败和退出码 2 原样保留。

## 观察位置与判据

- 沿用 `free21.py` 的原生返回路径和归档 Aobs。重新打开 ALT 验证作业、独立核对原输入和边界验证摘要。62 条内部残差边继续传递实际 packed ALT，所有返回模型的投影、规范化输出及末残差均来自独立原生重算。该模式会增加同步，不能用于性能计时。
- rank 0 在原始 `_sample` 前保留同一批原始分数的主机视图，计算原有 top2。记录真实 `target_logits_indices` 和 `bonus_logits_indices`，对照实际每行草稿数。没有草稿的请求仍占一个 bonus 索引。普通行、拒绝后未采用的 bonus、末步截断都须保持原下标。
- 在原始 `MinTokensLogitsProcessor.apply_with_spec_decode` 的外层读取调用前后的目标分数。每次观察仅包裹一次真实调用，保留原始输入、原生原地更新和实际返回对象。以当前采样调用的上下文限定观察范围。校验实际导入的 builtin、Ascend rejection sampler 及模型策略文件摘要。
- 将屏蔽前的每一行所有 FP32 位与对应原始目标行比较。屏蔽前后逐列比对，变化必须仅为从有限值到负无穷，变化列必须与实际处理器在该行维护的停止集合及其生效条件一致。对处理器输入、输出以及原采样器返回的 token 记录赢家、被选分数、最高分和索引摘要。只在主机内存暂存本步目标视图，不新写全量 logits。
- 独立通过四秩布局、MTP1 采样和 SSE 回执重新绑定全部 17,408 个输出、各行目标索引和屏蔽证据。`observed_spec_min_tokens` 只标记实际胜者被屏蔽、返回项达到屏蔽后最大值、先前已输出长度相符、原最高分严格更高且属于配置 EOS 的目标行。非目标行只有原始分数，不将推测算入已观察证据。
- 旧 raw 检查仍单独判定。任一项不合格即在输出报告后以 2 退出，即便所有异常都观察到原生屏蔽。屏蔽后目标选择没有达到最大值也以 2 退出。出现结构、调用次数、部署、位比较或证据漂移报错退出。报告始终不授予整模无损结论。

## 执行与复判

沿用 [OBSERVE.md](OBSERVE.md) 的部署根目录 D、MAIN 根目录 R、仓库 G、原有环境与独立新证据目录 S。W 为已授权只读的原机 `rootfs/vllm-workspace`。将 `mask21.py` 与 `mask21_probe.py` 放入已有 `free21.py`、`free21_witness.py`、`score21.py`、`sched21.py` 的 `tw19wd` 目录，保留 LF 字节和已有依赖。先在本地运行 `python -B -m unittest test_mask21`，有 CPU Torch 时可测试实际原地屏蔽操作。

```bash
set -euo pipefail
set -C
umask 077
mkdir -m 700 "$S"
cd "$D/tw19wd"
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3
args=(--helpers "$D/pressure02" --workspace "$W")
python3 -B mask21.py plan "${args[@]}" > "$S/plan.json"

tag="tw21-mask-$(date -u +%Y%m%dT%H%M%SZ)-$$"
printf '%s\n' "$tag" > "$S/tag"
admit="$G/.agents/workstreams/qwen36-damp-ascend-20261006/yyp-device-admission/main_admit.py"
python3 -B "$admit" --config "$R/YYP_LEASE_CONFIG.json" --wait-seconds 1200 tp4 "$tag" -- \
    timeout -k 75s 645s python3 -B "$PWD/mask21.py" run "${args[@]}"
owners=("$R/$tag".*)
test "${#owners[@]}" = 1
test -d "${owners[0]}/Bobs"
printf '%s\n' "${owners[0]}" > "$S/owner"
(cd "${owners[0]}" && find . -type f -print0 | LC_ALL=C sort -z | xargs -0 sha256sum > "$S/owner.evidence")
rc=0
python3 -B mask21.py audit "${args[@]}" --owner "${owners[0]}" > "$S/mask.json" || rc=$?
printf '%s\n' "$rc" > "$S/mask.rc"
exit "$rc"
```

上卡预算最多 12 分钟，包含服务启动和退出。复判在释放设备后进行。超时先查原始标签及退出记录，不能把不完整回执当成新样本。当前运行没有复现旧异常时，只能报告本轮出现的事件，不能追认旧异常为已观察。即便原生屏蔽解释了本轮个别返回，独立自由调度之间的状态漂移仍需单独验证。
