#!/usr/bin/env bash
# No inference or code generation. Original evidence must remain on yyp.
set -euo pipefail
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3 PYTHONDONTWRITEBYTECODE=1
F=$(dirname "$(realpath "$0")")
D=$(realpath "${1:?original evidence folder}")
Y="$D/tw142-queue.utN3uESI"
G="$D/tw143-recheck.DDL4dlCu"
K="$D/tw141-score.rfc2A5aT"
J="$D/tw141-gsm.YlcM0f9R"
P="$D/tw143-pair.UUXgJEBg"
pin() { echo "$2  $1" | sha256sum --quiet -c -; }
pin "$G/launch.sha256" 1da83fa315133b168e3f45ffede86e790fffa2f784eb3f59248844d58e02bd0b
pin "$Y/launch.sha256" 6d0f15b785a5ad8f209ae2ede0b087a5593ec4f3ca7d195583a138c3cc50b1a1
for d in "$G" "$Y";do (cd "$d";sha256sum --quiet -c launch.sha256);done
for name in paired143.py full141.py smoke57.py risk138.py score141.py; do cmp "$G/$name" "$F/$name";done
pin "$P/paired.json" cf0e9da0c53c0fc5ce09e01dbfe9ef40f4350517b9bcc64dd15b23b9bbd42139
pin "$K/grades/results.sha256" 116c59b3539b93cd85110a90cf9859c85de1f4dcb81130d3aa0a9e4a7e122b06
(cd "$K/grades";sha256sum --quiet -c results.sha256)
grep -qx 0 "$J/relay141/exit"
grep -qx 0 "$K/grades/exit"
pin "$J/A.json" 2ff4d07f2d883cd26f9a61453e08366b7ad99e2c19547db9bfe70e6fe208d35a
pin "$J/B.json" c233f748c94f1b5580f67ffc8d644c0258a157aee659579cccea09675d945f80
/usr/bin/python3.11 -B "$G/paired143.py" "$D" pair | cmp - "$P/paired.json"
cd "$Y"
/usr/bin/python3.11 -B - "$P" "$D" <<'PY'
import json
from pathlib import Path
import sys
import score142 as v
p,d=map(Path,sys.argv[1:])
report=json.loads((p/"paired.json").read_bytes())
stored=json.loads(Path("first.json").read_bytes())
proof=v.worker_check(d,d.parent/report["B"]["owner"])
assert proof==stored["proof"] and proof["resident"]==692 and all(proof["visible_in_log"])
assert stored["comparison"]==report["metrics"]
print("S143 verified",report["metrics"])
PY
