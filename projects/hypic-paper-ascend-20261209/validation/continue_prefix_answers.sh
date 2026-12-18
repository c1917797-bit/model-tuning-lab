#!/usr/bin/env bash
# Continue after the matched 127 x 3 job. Run only on an authorized exclusive MAIN window.
set -euo pipefail
umask 077
set -C
here=$(cd -- "$(dirname -- "$0")" && pwd -P)
root=$(dirname -- "$(dirname -- "$here")")
qa=$(cd -- "$1" && pwd -P)
A=$(cd -- "$2" && pwd -P)
B=$(cd -- "$3" && pwd -P)
y=$(cd -- "$4" && pwd -P)
v=$(cd -- "$5" && pwd -P)
label=$6
[[ "$label" =~ ^[[:alnum:]-]+$ && "$A" == "$root"/prefixqa-A-*.* && "$B" == "$root"/prefixqa-B-*.* ]]
[[ -d "$y/p02/site" && -d "$y/p03/site" && -e "$v/audit_prefix_service.py" ]]
cd "$here"
for ((i=0;i<1240;i++)); do
    if [[ -s "$B/SHA256SUMS" ]]; then break; fi
    sleep 6
done
inventory(){
    local run=$1 folder=$2 full
    (cd "$run"; grep -qx 0 exit_code; sha256sum --quiet -c SHA256SUMS)
    full="$folder/$(basename "$run").evidence"
    if [[ ! -e "$full" ]]; then
        (cd "$run"; find . -maxdepth 5 -type f -print0 | LC_ALL=C sort -z | xargs -0 sha256sum > "$full")
    fi
    (cd "$run"; sha256sum --quiet -c "$full")
    sha256sum "$full"
}
run_arm(){
    local folder=$1 guard=$2 arm=$3 name=$4 status tag retry
    shift 4
    local -a candidates
    cd "$folder"
    for ((retry=1;retry<=12;retry++)); do
        tag="prefixqa-$arm-$name-$label-$retry"
        if compgen -G "$root/$tag.*" >/dev/null; then return 74; fi
        sleep 12
        if ! npu-smi info | python3 -c 'import re,sys; sys.exit(0 if {2,3,4,5}.issubset({int(x) for x in re.findall("No running processes found in NPU ([0-9]+) ",sys.stdin.read())}) else 1)'; then continue; fi
        status=0
        bash "$guard" "$arm" "$tag" "$@" || status=$?
        candidates=("$root/$tag".*)
        [[ ${#candidates[@]} == 1 && -d "${candidates[0]}" ]]
        run=${candidates[0]}
        if [[ "$status" == 75 && ! -e "$run/stdout.log" && ! -e "$run/launch.json" ]]; then continue; fi
        if [[ "$status" != 0 ]]; then return "$status"; fi
        inventory "$run" "$folder"
        test -s "$run/challenge/results.json"
        return 0
    done
    return 75
}
inventory "$A" "$qa"
inventory "$B" "$qa"
PYTHONPATH="$v" python3 -B "$qa/audit_prefix_quality.py" "$A" "$B" "$y"/p02/wheels/*.whl "$qa" > "$qa/audit-proxy-$label.json"
run_arm "$qa" run_hot_only.sh B longhot --site "$y/p03/site"
PYTHONPATH="$v" python3 -B "$qa/audit_prefix_quality.py" "$A" "$run" "$y"/p03/wheels/*.whl "$qa" hot-only > "$qa/audit-hot-$label.json"
run_arm "$here" run_answers_2.sh A choice
base_run=$run
for version in 2 1; do
    build=$y/p0$((version+1))
    run_arm "$here" "run_answers_$version.sh" B "choice$version" --site "$build/site"
    PYTHONPATH="$v" python3 -B prefix_answer_only.py audit "$base_run" "$run" "$build"/wheels/*.whl "$version" > "$here/audit-choice$version-$label.json"
done
sha256sum "$qa"/audit-{proxy,hot}-"$label".json "$here"/audit-choice{1,2}-"$label".json
