# Q32 原生 A/A 预连诊断

适用于 yyp 的 Qwen3.8-27B BF16、vLLM-Ascend 0.30、TP4、MTP1、APC、FULL_DECODE_ONLY、8064 行预算，固定 32768 输入、512 输出和 BS32。只回答客户端连接抖动是否可能影响原生逐 token 重现性。保留原始原生 A1/A2 的结论和所有失败请求。

## 设计依据

- 原有 `timed_c32_client.request_case` 在屏障前生成请求并写入 `request.json`，随后才调用 `client.open`。建立 TCP 连接发生在屏障放行后。本次继续使用原请求编码器和原 SSE 接收、写盘、验收路径。
- 旧自由观察 Aobs/Bobs 的 32 条请求按自然服务次序对齐时分块一致 32 条，按同一请求比较仅 8 条，处于同一次序的请求有 2 条。这个现象值得检验客户端抖动，尚未说明原因。
- 首次预热后 32 路请求应各命中 16128 个前缀 token。复用同一进程重复同一批请求会引入上一轮完整前缀和缓存淘汰，因此两轮各用新进程、新 MAIN 目录、相同两次预热。要求每轮预热 APC 分别为 0、16128。进程退出后先释放卡，再复判。
- 沿用原生 `run_arm.run("A",8064)`。服务参数、原生插件清单、环境、调度、采样、缓存及 `audit_probe.examine` 均沿用原值。入口另记 `fan21.py` 的文件摘要。没有引入观察插件、固定次序、错峰发包或结果对齐。

## 唯一的传输改动

每个测量线程持有一个新的私有 opener，复用原 `urllib.request.HTTPHandler.do_open`，仅替换该实例的连接工厂。线程在调用原屏障前验证编码后的字节与归档 A1 的对应请求完全相同，建立一个回环 TCP 连接，然后参加同一个 33 方屏障。主线程和 32 个请求线程一起放行。释放回调只记一次时间。没有跨线程发送锁，无等待上一个请求的条件。线程池按列表回收 future 的顺序不约束各线程发送。

`native/client/FAN21.json` 记录 32 个不同客户端端口、服务端端口、编码校验完成、连接完成、屏障唤醒、连接交付与首末次写入的单调时钟。完成后从实际送给 socket 的字节独立拆出 body，逐字节复核，持久记录只含摘要和长度。原生请求文件及响应继续按原流程保留在原机。任何提前发送、重连、重复端口、载荷漂移、缺失 SSE 或退出异常都无法通过审计。

## 运行

先在本地脚本目录执行 `python -B -m unittest test_fan21`。测试使用回环 TCP 服务，收到全部 32 个请求才允许发出第一份响应，无需模型或加速卡。

在原机，`D`、`R`、`G` 分别沿用 [OBSERVE.md](OBSERVE.md) 的部署根目录、MAIN 所属运行根目录和仓库，`S` 为原机独立新证据目录。使用原 vLLM 运行环境。以下每次运行一个原生服务，按共享轮转规则分别调度。

```bash
set -euo pipefail
set -C
umask 077
mkdir -m 700 "$S"
cd "$D/tw19wd"
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3
admit="$G/.agents/workstreams/qwen36-damp-ascend-20261006/yyp-device-admission/main_admit.py"
args=(--helpers "$D/pressure02")
python3 -B fan21.py plan "${args[@]}" > "$S/plan.json"
grep -q '"env_match":true' "$S/plan.json"

run_fan_native() {
    local role="$1" tag
    tag="fan21-$role-$(date -u +%Y%m%dT%H%M%SZ)-$$"
    printf '%s\n' "$tag" > "$S/$role-tag"
    python3 -B "$admit" --config "$R/YYP_LEASE_CONFIG.json" --wait-seconds 1200 tp4 "$tag" -- \
        timeout -k 90s 1820s python3 -B "$PWD/fan21.py" run "${args[@]}"
    local owners=("$R/$tag".*)
    test "${#owners[@]}" = 1
    test -d "${owners[0]}/native"
    printf '%s\n' "${owners[0]}" > "$S/$role-owner"
    python3 -B fan21.py audit "${args[@]}" --owner "${owners[0]}" > "$S/$role-audit.json"
    (cd "${owners[0]}" && find . -type f -print0 | LC_ALL=C sort -z | xargs -0 sha256sum > "$S/$role.evidence")
}
run_fan_native A1
# 核对第一次退出、审计和当前租约，再为第二次单独申请。
run_fan_native A2
rc=0
python3 -B fan21.py audit "${args[@]}" --owner "$(cat "$S/A1-owner")" \
    --other "$(cat "$S/A2-owner")" > "$S/pair.json" || rc=$?
printf '%s\n' "$rc" > "$S/pair.rc"
exit "$rc"
```

连接中断后先按标签和 MAIN 回执核对终态。若已启动，保留原目录及证据，不覆盖或自动重投。

## 读数与停止条件

- 先看每轮 `preconnected` 是否为 32。分别报告从屏障放行到全部线程唤醒、全部开始写、全部完成写的毫秒数。可将 `release_to_last_submit_ms` 与旧 A1/A2 相同定义的提交跨度对比。TCP 本地写完不能推出服务端实际接收次序。
- 双臂复判逐请求读取原始 HTTP、SSE、MTP1 包宽和输出 ID，要求预热 2/2、测量 32/32 全部相同，任何首差保留并返回退出码 2。其他结构异常报错退出。单轮复判只能证明该轮证据完整。
- 原生组无 worker 观察器，仅能看到服务 iteration 总量和 HTTP 顺序，无法还原某个请求的真实槽位。若仍有首差，停止把预连当作充分修复。若全部相同，只能报告该对原生 A/A 通过。不能宣称候选无损、正式吞吐收益或已证明因果。
- 后续 B 可显式复用 `collect(wire,h,pins,base_url,rows,out,until)` 及 `check_network`，为 B 独立校验插件部署、命中和数值证据。此入口只允许原生 A。
