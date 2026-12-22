#!/usr/bin/env bash
# Host-only second read, no lease or inference. D is the private evidence root.
set -euo pipefail
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3
D=$(realpath -e "${1:?evidence root}")
r=$(dirname "$D")
src=$(cd "$(dirname "$0")" && pwd -P)
cd "$D/tw59-free.kHFeuo02"
sha256sum --quiet -c - <<'HASH'
4cc59323347e88d80a0a50d8f3f0ddd406b0e7ea2d96ef67d1af25ad3aa3ff86  launch.sha256
7eb33fe2cfbb27247464be44ec71394a78c181874f9cfa21799fb932e4687e28  audit.json
HASH
sha256sum --quiet -c launch.sha256
(cd "$D" && sha256sum --quiet -c - <<'HASH'
f43a32ac864fa0b6b21a55acc2c2833b9a1b561b08a633409d5ea9db62ff6d24  tw59-anchor.LOmXz9nT/result.json
0a24f613b73e76a8de16f18f274beed81c0b5ea214f3e459954d3ccd7e624b88  tw59-review.dQpZwX76/result.json
5cb4e84fe04bed6a61024cdbcbb26e8dd546c5b3667e07b463a56edfa6b650ae  tw59-issue.n0hOiBrk/issue.json
HASH
)
python3 -B "$src/anchor59.py" "$D" | cmp - "$D/tw59-anchor.LOmXz9nT/result.json"
python3 -B "$src/review59.py" "$D" | cmp - "$D/tw59-review.dQpZwX76/result.json"
python3 -B "$src/issue59.py" "$r/tw43-c1.NoiAPGH6" "$D/tw43-check.ZkyfGGwb/audit.json" | cmp - "$D/tw59-issue.n0hOiBrk/issue.json"
echo 'S59 reproducible. Token equality only on matched ingress. Original state gate still failed.'
