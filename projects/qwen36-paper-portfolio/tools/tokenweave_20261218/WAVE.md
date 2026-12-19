# 在服务端合并短时间内到达的请求，隔离调度影响

本实验保持两臂 HTTP 同时放行，内部入队策略改变。两臂都加入观察器和同一服务端插件，Bobs 额外加载既有 TokenWeave measure。两臂都不使用排位干预。此诊断不能代替未修改的原生 A，也不记为原生自由调度无损或正式性能。

上一轮 [单次排位](LAYOUT_ONCE.md) 在到齐的同成员批开始时才介入，部分请求已经生成过百个 token。后续同槽仍可能携带不同的预填充状态。先问两个问题。将服务端首次可见的相同成员按相同规则入队，能否实际得到相同的成员和槽位轨迹？如果两臂轨迹相同，所有输出是否仍有首差？

## 入口与边界

- `tw_wave.py` 在 API 进程的 `AsyncLLM._add_request` 入口拿到完成分词的 EngineCoreRequest。只处理默认优先级、单路文本生成且没有会话、续流或 LoRA 的普通请求。其余调用原路径。服务端插件本身不读取请求文件、历史轨迹、题号、参考结果或测试集大小。
- 每个客户端实例有自己的异步窗口。每个窗口的截止点为首条可见请求进入后 750 毫秒，后续请求不延长截止。达到引擎 max_num_seqs 提前放行，无法读取时容量为 128。单请求和非满批到时就放行。该上限只约束插件主动等待，事件循环延迟、序列化和原生传输时间另计。窗口会增加首 token 时延。
- 每个窗口按实际 token ID 序列的小端 uint32 SHA-256 稳定排序。相同内容维持抵达次序。事件循环按序唤醒各请求自身任务，最后到达者也必须等待自己的唤醒回调。保留原 admission 检查、采样、请求优先级、MTP1、APC、HTTP 结果收集和原生发送。不会等待前一请求完成生成或等其发送返回。注册前取消的请求从异步等待中移除。
- 核心进程在原生 `Scheduler.add_request` 返回且确认实际持有该请求之后记录请求摘要、优先级、长度及入队时刻。没有在核心调度器等待、改队列或改优先级。TP 工作进程由原 `tw_observe.py` 记录真实行布局和采样，本插件不重排 worker。原生代码哈希位于 `tw_wave.FILES`。API 和核心中任一插件未命中或源码漂移，都无法完成审计。
- 所有私有证据在原机保存。API 和核心日志中的身份和输入均为摘要，不能把这些摘要当作可以公开的匿名数据。

## 独立运行

沿用 [OBSERVE.md](OBSERVE.md) 的 G、R、D、独立新证据目录 S、授权及 MAIN 调度。先在仓内运行 `python3 -B test_wave.py`。真实执行使用 LF 文件。原附属文件和哈希依次在 `wave_entry.PINS`、`obs_entry.SOURCES`、`q64_live.MP` 中。无需排位插件或排位证据。先完成 Aobs 复判，再启动 Bobs。每阶段各自申请与释放 TP4，连接中断先按保存的唯一标签和启动标识查退出与清理记录。

```bash
set -euo pipefail
set -C
umask 077
cd "$G/projects/qwen36-paper-portfolio/tools/tokenweave_20261218"
mkdir -m 700 "$S"
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3
admit="$G/.agents/workstreams/qwen36-damp-ascend-20261006/yyp-device-admission/main_admit.py"
L=32768
args=("$L" --helpers "$D/pressure02")
if [[ "$L" == 65536 ]]; then
    args+=(--frozen "$D/natural-q64.QArrOr70/private/frozen.json")
fi
for role in Aobs Bobs; do
    python3 -B wave_entry.py plan "$role" "${args[@]}" > "$S/$role-plan.json"
done
run_wave() {
    local role="$1" tag
    tag="q38tw-wave-$L-$role-$(date -u +%Y%m%dT%H%M%SZ)-$$"
    printf '%s\n' "$tag" > "$S/$role-tag"
    python3 -B "$admit" --config "$R/YYP_LEASE_CONFIG.json" --wait-seconds 1200 tp4 "$tag" -- \
        timeout -k 90s 2220s python3 -B "$PWD/wave_entry.py" run "$role" "${args[@]}"
    local owners=("$R/$tag".*)
    test "${#owners[@]}" = 1
    test -d "${owners[0]}/$role"
    (cd "${owners[0]}" && grep -qx 0 exit_code && sha256sum --quiet -c SHA256SUMS)
    (cd "${owners[0]}" && find . -type f -print0 | LC_ALL=C sort -z | xargs -0 sha256sum > "$S/$role.evidence")
    printf '%s\n' "${owners[0]}" > "$S/$role-owner"
}
run_wave Aobs
AA="$(cat "$S/Aobs-owner")"
python3 -B audit_wave.py "${args[@]}" --aobs "$AA" > "$S/first-arm.json"
run_wave Bobs
BB="$(cat "$S/Bobs-owner")"
python3 -B audit_wave.py "${args[@]}" --aobs "$AA" --bobs "$BB" --detail > "$S/pair.json"
```

Q64 使用 `L=65536` 与不同的 S。入口按原始冻结输入、并发、两次预热和 512 输出验证这两组。传给审计器的是已关闭的 MAIN 根目录。

## 复判

1. 查看 `measured_waves`、`complete_single_wave`、`moved_in_api`、`measured_max_window_ms`、`max_timer_overrun_ms`。分批时仍要交付每一条请求。若未改变任何位置，不声称观察到了重排序干预。
2. 核对窗口实际抵达、排序、API 提交、核心原生入队和 HTTP 时钟与身份。比较 `same_api_cohorts`、`same_actual_enqueue_order`。跨臂窗口不同要单列，不能把多个小组描述成一次同成员排序。核心顺序与实际提交顺序冲突时审计失败。
3. 核对 `same_worker_first_seen`、`same_sampler_layout`、`first_sampler_layout_difference`。相同服务入队顺序仍可能因首个模型步收到的请求数不同而产生不同预填充分块。报告按四秩每步的请求、计算长度、行序、草稿数和总几何复核，不能把入队相同直接称为同调度。
4. 比较 `measured_sampler_alignment` 的各字段。槽位、草稿内容、接受状态和实际采样角色分列。每臂按 34×512 核对 HTTP，预热与计量的逐 token 结论分列。即使输出和采样槽位全部相同，也不能据此签发未检查的内部张量无损或原生性能提升。
