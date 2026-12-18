#!/usr/bin/env bash
# Continue after an already dispatched native arm. Each invocation needs a fresh tag.
set -euo pipefail
umask 077
here=$(cd -- "$(dirname -- "$0")" && pwd -P)
root=$(dirname -- "$(dirname -- "$here")")
site=$(cd -- "$1" && pwd -P)
A=$(cd -- "$2" && pwd -P)
tag=$3
[[ "$A" == "$root"/prefixqa-A-*.* && "$tag" =~ ^[[:alnum:]-]+$ ]]
set -C
cd "$here"
for ((i=0;i<1220;i++)); do
    if [[ -s "$A/SHA256SUMS" && -e "$A/exit_code" ]]; then break; fi
    sleep 6
done
check_result(){
    local path=$1
    (cd "$path" && grep -qx 0 exit_code && sha256sum --quiet -c SHA256SUMS)
    python3 -B - "$path" <<'PY'
from pathlib import Path
import json,sys
from prefix_quality import prepare, read_run, require, sha
stage = Path(sys.argv[1])
config, *_ = read_run(stage/"quality")
expected, *_ = prepare(Path("data.json"),Path("127.json"),"qwen38-27b",16,3)
require(config == expected, "source or run changed")
receipt = json.loads((stage/"launch.json").read_bytes())
for name, key in (("prefix_quality_service.py","launcher"),("prefix_active_check.py","active"),
                  ("active.json","inputs"),("manifest.json","manifest"),("127.json","ensemble")):
    require(sha(Path(name).read_bytes()) == receipt[key], "changed " + name)
require(json.loads((stage/"cleanup.json").read_bytes())["server_exit"] == 0, "cleanup")
PY
}
check_result "$A"
bash run_qa.sh B "prefixqa-B-$tag" --site "$site"
paths=("$root/prefixqa-B-$tag".*)
[[ ${#paths[@]} == 1 ]]; B=${paths[0]}
check_result "$B"
python3 -B prefix_quality.py score "$A/quality" "$B/quality" > "quality-$tag.json"
sha256sum "quality-$tag.json"
