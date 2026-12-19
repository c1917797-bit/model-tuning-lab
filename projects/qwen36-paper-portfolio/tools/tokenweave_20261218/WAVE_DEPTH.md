# Q64 的服务端入队与两层提交诊断

使用 [原始服务端入队实验](WAVE.md) 的 HTTP 屏障、API 与核心日志和 TP4 采样检查。Q32 的原双流由原 wave 入口运行，轻量对照另见文末。wave_depth_entry.py 只接受 Q64。Aobs 没有 TokenWeave，Bobs 在相同的入队和观察插件上加载 [select 双层提交](LEAN_DEPTH.md)。两臂显存比例均为 0.94。插件主机队列深度为 2，测量和原生对照校验的启动预留均为 6 份。每份为 8064 × 5120 × 2 字节，共 495452160 字节。所有计量都保持 65536 输入、512 输出、32 个 HTTP 请求同时放行、原生 MTP1 与 APC。实际在跑并发由运行记录给出。

## 不覆盖既有证据

只读取 D/tw19depth6 下的 `LEAN_VARIANT.json` 和清单里的每一个文件。清单 SHA-256 为 `db3f0d65fe1d5dcf3e7baf661d3cbba309aadf1fd214412cfb60ecaa4964dd09`。离线测试基于仓库生成器的 6、6 参数重建该清单，核对源漂移、两臂加载、测量预留、全部步几何、两种新增行数和测量与校验的区分。仓库端运行 `python3 -B test_wave_depth.py` 和 `python3 -B test_wave.py`。

下列 G、D、R、MAIN 和权限与 [OBSERVE](OBSERVE.md) 一致。只在首次部署时创建 D/tw19wd。从原始仓库拷贝 LF 字节的文件，不从生成目录取同名的 q64_live 和 q64_audit。若该目录已就绪，跳过首次部署段，核对文件摘要后直接使用下面的运行段。不要修改历史目录。

```bash
set -euo pipefail
set -C
umask 077
src="$G/projects/qwen36-paper-portfolio/tools/tokenweave_20261218"
mkdir -m 700 "$D/tw19wd"
for file in wave_cut.py reuse_wave32.py tw_capacity.py capacity_wave.py wave_depth_entry.py audit_wave_depth.py wave_entry.py audit_wave.py \
    tw_wave.py obs_entry.py audit_observe.py tw_observe.py tw_capture.py \
    free_compare.py q64_live.py q64_audit.py; do
    cat "$src/$file" > "$D/tw19wd/$file"
done
cat "$src/../mixed_q38_20261218/mp_run.py" > "$D/tw19wd/mp_run.py"
```

运行段每次为报告创建独立子目录。实际 MAIN 原始回执仍在对应唯一作业目录，核验后保存清单和作业目录名。仅对照已有作业时，直接传相应 AA 和 BB 读取，不重新启动。连接中断按 TAG 和进程启动标识查终态。两阶段独立服从 TP4 互斥。

```bash
set -euo pipefail
set -C
umask 077
cd "$D/tw19wd"
S=$(mktemp -d "$D/tw19wd/check.XXXXXXXX")
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3
admit="$G/.agents/workstreams/qwen36-damp-ascend-20261006/yyp-device-admission/main_admit.py"
args=(65536 --helpers "$D/pressure02" --frozen "$D/natural-q64.QArrOr70/private/frozen.json")
for role in Aobs Bobs; do
    python3 -B wave_depth_entry.py plan "$role" "${args[@]}" > "$S/$role-plan.json"
done
run_depth_wave() {
    local role="$1" tag
    tag="tw19-wd-$role-$(date -u +%Y%m%dT%H%M%SZ)-$$"
    printf '%s\n' "$tag" > "$S/$role-tag"
    python3 -B "$admit" --config "$R/YYP_LEASE_CONFIG.json" --wait-seconds 1200 tp4 "$tag" -- \
        timeout -k 90s 2220s python3 -B "$PWD/wave_depth_entry.py" run "$role" "${args[@]}"
    local owners=("$R/$tag".*)
    test "${#owners[@]}" = 1
    test -d "${owners[0]}/$role"
    (cd "${owners[0]}" && grep -qx 0 exit_code && sha256sum --quiet -c SHA256SUMS)
    (cd "${owners[0]}" && find . -type f -print0 | LC_ALL=C sort -z | xargs -0 sha256sum > "$S/$role.evidence")
    printf '%s\n' "${owners[0]}" > "$S/$role-owner"
}
run_depth_wave Aobs
AA="$(cat "$S/Aobs-owner")"
python3 -B audit_wave_depth.py "${args[@]}" --aobs "$AA" > "$S/Aobs-audit.json"
run_depth_wave Bobs
BB="$(cat "$S/Bobs-owner")"
python3 -B audit_wave_depth.py "${args[@]}" --aobs "$AA" --bobs "$BB" --detail > "$S/pair.json"
```

## 结果判读

- 默认核对 D/tw19depth6/tw19-dv64.json，其 SHA-256 为 `b2093693eec82b327751c7827bdb7246ece902344228f1f98b85a8aeddb08779`。该报告来自 `tw19-dv64.85sd5iFi`，独立校验 274 步共 207144 项，7188 行 106 次、7314 行 14 次。加 `--verified "$R/tw19-dv64.85sd5iFi"` 会重读该次作业、SSE、设备日志和四个 rank 的校验。对应字段 `prior_boundaries` 仅证明历史覆盖。
- `geometry.sampler_peak` 为每个真实采样步的请求数最大值，含混合批。`pure_decode_peak` 单列纯解码。`pressure.running_peak_sampled` 是服务指标定时抽样，分开核对等待数、预占与 KV 峰值。应据实报告 10 或 11 等实际峰值，不能按 32 路 HTTP 并发替代。
- `comparison.new_rows_A_B` 列实际满足资格的两个行数计数。A 没有接管，B 的 measure 仅记录每秩首次命中。后续行数由采样步与引擎日志确认符合资格。`rows_without_prior_coverage` 列历史缺少的行数，列表为空也不能宣称本轮全程数值通过。
- `same_actual_enqueue_order`、`same_sampler_layout`、`measured_sampler_alignment` 与逐请求首差用于判断服务端排序后的对齐程度。两组均采用公共服务端排序，不能据此签发原生自由调度无损或正式性能。

## Q32 复用已审计的 Aobs

`reuse_wave32.py` 与上面文件放在同一诊断目录。它只启动新的轻量 Bobs。Aobs 沿用 tw19-wa.fpq2QLkd，先比对报告摘要并重读请求、服务端入队、采样布局、每个 token 和清理回执。另对 tw19-dv32.bL0pfovu 的验证报告检查摘要、模式、实现及 51,408 项检查。入口只支持此套证据，其他机器须重新生成并绑定本机对照。原始工作目录和验证输出保持只读。启动前单独执行 plan，回读时再次执行控制检查。单独执行 run 不会重新读 A 回执。退出码为 0 仅说明诊断完成，还需核对 `rows_without_prior_coverage`、逐项对齐数和全部两次预热、32 条计量序列。工作空间标记本次从 B 的 server.stdout 读取。

```bash
cd "$D/tw19wd"
python3 -B reuse_wave32.py plan --helpers "$D/pressure02"
python3 -B reuse_wave32.py audit --helpers "$D/pressure02" \
    --owner "$R"/tw19-w32lean.* | cmp - tw19-w32lean-audit.json
```

新作业在 plan 成功后通过同一个 MAIN 启动，另建接收目录保存唯一标签与报告。

```bash
set -euo pipefail
set -C
S=$(mktemp -d "$D/tw19wd/recheck.XXXXXXXX")
tag="tw-q32-b-$(date -u +%Y%m%dT%H%M%SZ)-$$"
printf '%s\n' "$tag" > "$S/tag"
python3 -B reuse_wave32.py plan --helpers "$D/pressure02" > "$S/plan"
python3 -B "$admit" --config "$R/YYP_LEASE_CONFIG.json" --wait-seconds 1200 tp4 "$tag" -- \
    timeout -k 90s 1590s python3 -B "$PWD/reuse_wave32.py" run --helpers "$D/pressure02"
owners=("$R/$tag".*)
test "${#owners[@]}" = 1
(cd "${owners[0]}" && grep -qx 0 exit_code && sha256sum --quiet -c SHA256SUMS)
python3 -B reuse_wave32.py audit --helpers "$D/pressure02" --owner "${owners[0]}" > "$S/compare.json"
```

## Q64 容量对照的适用条件

只在两臂入队顺序相同、轻量 Bobs 的实际 KV 容量较小、采样轨迹及输出仍有差异时使用。保留原始 Aobs 与 Bobs。新建单独的 Aobs，仅在 vLLM 计算可分配 KV 容量的启动探测中申请 495,452,160 字节，在探测返回时释放，与轻量 Bobs 的额外预留相同。模型执行仍走原生投影。原始显存利用率参数 0.94 保持。审计从引擎日志读取真实容量，并重新读取原 Bobs 和历史验证，容量不相同时不能认定干预完成。两臂均使用服务端排序，Aobs 还更改了启动探测。本实验只能解释调度差异。

启动前执行 `python3 -B capacity_wave.py plan "${args[@]}"`。按上述 MAIN 方式用新标签运行 `capacity_wave.py run "${args[@]}"`，超时 2,220 秒。核对新作业的退出与文件清单后执行下列只读复核。AA 指新增容量对照，BB 指已审计的轻量 Q64 Bobs。

```bash
python3 -B capacity_wave.py audit "${args[@]}" --verified "$R"/tw19-dv64.* \
    --aobs "$AA" --bobs "$BB"
```

## 逐步回读

`wave_cut.py` 额外核对配对报告摘要、各臂 rank 0 采样原始文件和布局摘要。先使用前述四秩审计，再用此入口核对计量阶段最早的布局和采样记录差异。SHA 从实验记录中读取，不修改任何回执。

```bash
cd "$D/tw19wd"
python3 -B wave_cut.py "$R" ../tw19wave/tw19-wb-audit.json \
  7928055a0fb99e212912100ff4488464381f24b1e7f540f8dda30beaae8bd997
python3 -B wave_cut.py "$R" tw19-wdb-audit.json \
  249b8baa31749eb6d64446cb2e6508782027622b29812308626b7c36808dad14
python3 -B wave_cut.py "$R" tw19-w32lean-audit.json \
  ff0882c98ff3f71a0df859b43da53e2b62c9892d9880f51a223a8f2b51f83ec3
```
