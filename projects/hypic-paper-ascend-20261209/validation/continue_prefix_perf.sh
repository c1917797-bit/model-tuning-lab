#!/usr/bin/env bash
# Start TWO new services on the authorized host. An interrupted or existing arm is never overwritten.
set -euo pipefail
umask 077
here=$(cd -- "$(dirname -- "$0")" && pwd -P)
root=$(dirname -- "$(dirname -- "$here")")
site=$(cd -- "$1" && pwd -P)
tag=$2
[[ "$tag" =~ ^fixed[[:alnum:]-]+$ ]]
set -C
cd "$here"
ah=prefix38-A-$tag
bh=prefix38-B-$tag
check_result(){
  local path=$1
  (cd "$path" && grep -qx 0 exit_code && sha256sum --quiet -c SHA256SUMS)
  python3 -B - "$path" <<'PY'
from pathlib import Path
import json,sys
stage = Path(sys.argv[1])
r = json.loads((stage/"waves/summary.json").read_bytes())["rounds"]
if len(r)!=3 or any(x["output_tokens"] != 40960 or x["successful"] != 40 or x["short"]
                    or x["warmup_errors"] or x["errors"] for x in r):
    raise SystemExit("not a fixed 3 x 40 x 1024 arm")
if json.loads((stage/"cleanup.json").read_bytes())["server_exit"] != 0:
    raise SystemExit("cleanup")
PY
}
if [[ "$#" == 3 ]]; then
  A=$(cd -- "$3" && pwd -P)
  [[ "$A" == "$root"/prefix38-A-fixed*.* ]]
  python3 -B - "$A" "$here" <<'PY'
import json,hashlib,sys
from pathlib import Path
stage,here = map(Path,sys.argv[1:])
r = json.loads((stage/"launch.json").read_bytes())
if r["arm"]!="A" or any(hashlib.sha256((here/name).read_bytes()).hexdigest()!=r[field] for name,field in (
    ("prefix_service.py","launcher"),("fixed_prefix_waves.py","client"),("manifest.json","manifest"))):
    raise SystemExit("control changed")
PY
else
  bash run_prefix.sh A "$ah" --fixed
  paths=("$root/$ah".*)
  [[ ${#paths[@]} == 1 ]]; A=${paths[0]}
fi
check_result "$A"
bash run_prefix.sh B "$bh" --fixed --site "$site"
paths=("$root/$bh".*)
[[ ${#paths[@]} == 1 ]]; B=${paths[0]}
check_result "$B"
python3 -B audit_prefix_service.py "$A" "$B" manifest.json "$site"/../wheels/*.whl > "$tag-results.json"
sha256sum "$tag-results.json"
