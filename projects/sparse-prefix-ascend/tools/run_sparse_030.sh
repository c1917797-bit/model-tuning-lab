#!/usr/bin/env bash
# Usage: bash run_sparse_030.sh <new tag> <absolute site> [verified native stage]
set -euo pipefail
umask 077
set -C
here=$(cd -- "$(dirname -- "$0")" && pwd -P)
root=$(dirname -- "$(dirname -- "$here")")
tag=$1
site=$(cd -- "$2" && pwd -P)
[[ "$tag" =~ ^[[:alnum:]-]+$ ]]
cd "$here"
inventory(){
    local run=$1
    (cd "$run"; grep -qx 0 exit_code; sha256sum --quiet -c SHA256SUMS)
    local idx="$here/$(basename "$run").evidence"
    if [[ ! -e "$idx" ]]; then
        (cd "$run"; find . -type f -print0 | LC_ALL=C sort -z | xargs -0 sha256sum > "$idx")
    fi
    (cd "$run"; sha256sum --quiet -c "$idx")
    sha256sum "$idx"
}
launch(){
    local arm=$1 status attempt name
    local -a candidates
    shift
    for ((attempt=1;attempt<=20;attempt++)); do
        name="hauto-$arm-sparse-$tag-$attempt"
        if compgen -G "$root/$name.*" >/dev/null; then return 74; fi
        sleep 8
        if ! npu-smi info | python3 -c 'import re,sys; sys.exit(0 if {2,3,4,5}.issubset({int(x) for x in re.findall("No running processes found in NPU ([0-9]+) ",sys.stdin.read())}) else 1)';then continue;fi
        status=0
        bash run_auto.sh "$arm" "$name" --probe "$@" || status=$?
        candidates=("$root/$name".*)
        [[ ${#candidates[@]} == 1 && -d "${candidates[0]}" ]]
        current=${candidates[0]}
        if [[ "$status" == 75 && ! -e "$current/stdout.log" && ! -e "$current/launch.json" ]];then continue;fi
        if [[ "$status" != 0 ]];then return "$status";fi
        inventory "$current"
        test -s "$current/probe/summary.json"
        return 0
    done
    return 75
}
python3 -B sparse_trial.py plan > "plan-$tag.json"
if [[ $# == 3 ]];then
    A=$(cd -- "$3" && pwd -P)
    [[ "$A" == "$root"/hauto-A-sparse-*.* ]]
    inventory "$A"
else
    launch A
    A=$current
fi
launch B --site "$site"
python3 -B sparse_trial.py audit --a "$A" --b "$current" --wheel "$site"/../wheels/*.whl > "checked-$tag.json"
sha256sum "checked-$tag.json"
