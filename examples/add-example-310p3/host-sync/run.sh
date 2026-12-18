#!/usr/bin/env bash
# Optional reproduction of the AddExample study only. No package installation.
set -euo pipefail
if [[ $# != 2 || ! -f "$1/winner.json" || "$2" != /* || "$2" =~ [^a-zA-Z0-9_./-] ]]; then
    echo "usage: bash run.sh PAIR_DIR NEW_ABSOLUTE_RUN_DIR" >&2
    exit 2
fi
here=$(cd "$(dirname "$0")" && pwd)
tk=/usr/local/Ascend/ascend-toolkit/latest
export ASCEND_VISIBLE_DEVICES=0 ASCEND_RT_VISIBLE_DEVICES=0
export ASCEND_CUSTOM_OPP_PATH="$tk/opp/vendors/custom_transformer"
api="$ASCEND_CUSTOM_OPP_PATH/op_api"
lib="$ASCEND_CUSTOM_OPP_PATH/op_impl/ai_core/tbe/op_tiling/lib/linux/aarch64/libcust_opmaster_rt2.0.so"
(cd "$here" && sha256sum -c SHA256SUMS)
python3 -B "$here/study.py" --check-install "$1" "$lib" "$2"
command -v msprof
mkdir -m 700 -- "$2"
cd "$2"
sha256sum "$lib" "$api/lib/libcust_opapi.so" > installed.sha256
for name in host_bench check_io check_poll; do
    g++ "$here/$name.cpp" -O2 -Wall -Wextra -std=c++17 -I"$api/include" -I"$tk/include" \
        -L"$api/lib" -L"$tk/lib64" -lcust_opapi -lascendcl -lnnopbase -lc_sec \
        -Wl,-rpath="$api/lib" -o "$name"
done
sha256sum host_bench check_io check_poll > binaries.sha256
mkdir confirm retest io poll_io trace poll_trace
modes=original,original:2,plain,plain:2,cache,cache:2,cache:2@1,poll,eventcache:2,batch:2
measure() {
    local log=$1
    shift
    sha256sum -c installed.sha256
    npu-smi info > "$log.before"
    "$@" > "$log" 2> "$log.err"
    npu-smi info > "$log.after"
}
for i in {0..5}; do
    measure "confirm/trial$i.log" ./host_bench "$modes" 2 240 "$((5177+7919*i))"
done
for i in {0..2}; do
    measure "retest/trial$i.log" ./host_bench plain,plain:2,cache:2,poll 2 400 "$((913+103*i))"
done
measure io/samples.log ./check_io
measure poll_io/samples.log ./check_poll
profile() {
    msprof --application="$PWD/host_bench $2" --output="$PWD/$1" --task-time=on \
        --runtime-api=on --aic-mode=task-based --aic-metrics=PipeUtilization > "$1/profile.log" 2>&1
}
profile trace "plain,plain:2,cache:2 1 20 811"
profile poll_trace "plain,cache,poll,cache:2 1 32 637"
sha256sum -c installed.sha256
sha256sum -c binaries.sha256
python3 -B "$here/study.py" "$PWD"
