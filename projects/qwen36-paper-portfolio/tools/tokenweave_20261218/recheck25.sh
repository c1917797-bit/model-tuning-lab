#!/usr/bin/env bash
# Read-only on yyp, using the existing immutable owner directories.
set -euo pipefail
D=$(realpath "${D:?directory holding tw19wd and tw25*}")
R=$(dirname "$D")
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3
export Q38_TW_LIB="$D/tw35" Q38_FFN_LIB="$D/tw19ffn" Q38_VARIANT="$D/tw19depth6"
C="$R/q38tw-frame03.RBT4Om1Z/candidate"
opts=(--helpers "$D/pressure02" --frozen "$D/natural-q64.QArrOr70/private/frozen.json")
closed() {
    local expected=$1 tag=$2 stages=("$R/$2".*)
    [[ ${#stages[@]} = 1 && -d "${stages[0]}" ]]
    owner=${stages[0]}
    list="$PWD/$(basename "$owner").evidence"
    (cd "$owner";grep -qx "$expected" exit_code;sha256sum --quiet -c SHA256SUMS
     sha256sum --quiet -c "$list";find . -type f -print0 |LC_ALL=C sort -z|xargs -0 sha256sum |cmp - "$list")
    sha256sum "$list"
}
cd "$D"
sha256sum --quiet -c - <<'HASH'
bd60988ed1907278c0f18830ab03f17d7a74616f69435945502ec93c1c6a32e5  tw19wd/tw25-po-audit.json
d7097e9f6a9cc8ff3df61607e2d437143b0be082f510a6b713531ada8d50f7cd  tw19wd/tw25-po.xAz1vZwc.evidence
bfc06493ac1610a5a61e86c4d73b979732228b16cbe30030e052266db26d8e16  ../tw25-po.xAz1vZwc/SHA256SUMS
0f185bd4d4979aa69cdcbb9d45d85110ced919ee10162e032fe68b04d36eccdc  tw19wd/tw25-row-audit.json
399c54dd3894075ab16d1ce83413acb7f873fc31dde2f727becb92449f160860  tw19wd/tw25-row.XMYzqhGd.evidence
29ca9056ae106df0669539f47b9d2e73ffc86022893893a3d6523fbd94aea89c  ../tw25-row.XMYzqhGd/SHA256SUMS
63a5237af804b10a0f7da662498eb9f18411f28e3212f0ee17e6cdcc69fcfe21  tw25sm.rJMc0ClF/tw25-sm-audit.json
ba7f31b4ebc300b8e1223c5a5b56cd2f0640e119d25ad72f88d2f8949e43e3b6  tw25sm.rJMc0ClF/tw25-sm.2twuHIYP.evidence
beadd0f154bbe229090527d2a7574f0f68ccfdd20cd3009f6ffc71daf89fb253  ../tw25-sm.2twuHIYP/SHA256SUMS
b5b8d8c466ddeb85d94b4419aa4421369e6890b4e232afcd67169572451c8706  tw19wd/tw25-g-audit.json
14aa0a2ad5ee2390d3d03e6d55e8283396b691a3cb6a1a486d79405d8e28e7a1  tw19wd/tw25-g.RnxrHrSX.evidence
abd8bfe69d5c3f31d6c4c462a18ce2a21981e002c81e02df45c223d5ca834bd1  ../tw25-g.RnxrHrSX/SHA256SUMS
ea97ffbae2e42d87f913961607d21d06bdc1926d94843e375486cb455ad33c17  tw19wd/tw25-na-audit.json
7d8dc7ba5ae6ae1c0f0f8fded49ace0f8b742540b16800b8288a3f3a2fb9ea2a  tw19wd/tw25-na.yRAsD4M9.evidence
7688ee18a7bfa0feb03f4880afc988e2bd350a6d41b6ae8205a979f70f38a2c2  ../tw25-na.yRAsD4M9/SHA256SUMS
HASH
cd "$D/tw19wd"
tag=tw25-po
closed 0 "$tag"
python3 -B order24.py plan --helpers "$D/pressure02" |cmp - "$tag-plan.json"
{ rc=0; python3 -B order24.py audit --helpers "$D/pressure02" --owner "$owner" || rc=$?
  [[ $rc == 2 ]] && grep -qx "$rc" "$tag-audit-exit"
} |cmp - "$tag-audit.json"
sha256sum "$tag-audit.json"

cd "$D/tw19wd"
tag=tw25-row
closed 0 "$tag"
pin=4428838e900ca0d0ff955fd9bf2e41d4bca9811a7794fa9a99f836b91526c0ef
python3 -B row25.py plan |cmp - row25-plan.json
python3 -B row25.py audit --pin "$pin" --plan row25-plan.json --out "$owner/results" --receipt "$(sha256sum "$list"|cut -d' ' -f1)" |cmp - "$tag-audit.json"
sha256sum "$tag-audit.json"

cd "$D/tw25sm.rJMc0ClF"
tag=tw25-sm
closed 0 "$tag"
python3 -B smooth25.py "$C" |cmp - plan.json
python3 -B smooth25.py "$C" "$owner/results" --pin 2755330961fca96b668cc9e99161068897864df807b9abfab66a63dc97875b27 |cmp - "$tag-audit.json"
sha256sum "$tag-audit.json"

cd "$D/tw19wd"
tag=tw25-g
closed 0 "$tag"
pin=79ae22508cec2ba10600b1b4ed854cbe60952e57b5e2dfff8e87af0b7a99a857
python3 -B gate25.py plan "${opts[@]}" --all |cmp - gate25-plan.json
python3 -B gate25.py audit --pin "$pin" --plan gate25-plan.json --out "$owner/results" --receipt "$(sha256sum "$list"|cut -d' ' -f1)" |cmp - "$tag-audit.json"
sha256sum "$tag-audit.json"

cd "$D/tw19wd"
tag=tw25-na
closed 0 "$tag"
python3 -B native25.py plan --helpers "$D/pressure02" |cmp - "$tag-plan.json"
{ rc=0; python3 -B native25.py audit --helpers "$D/pressure02" --owner "$owner" || rc=$?
  [[ $rc == 2 ]] && grep -qx "$rc" "$tag-audit-exit"
} |cmp - "$tag-audit.json"
sha256sum "$tag-audit.json"
cd "$D/tw19wd"
closed 0 tw22-so32
echo '13962b853fceee630c9e02bb8e4a1a95defb8ea24141196ff63d0f5c9f4dbb94  tw22-so32-audit.json' |sha256sum --quiet -c -
python3 -B stack_order22.py audit 32768 --helpers "$D/pressure02" --owner "$owner" |cmp - tw22-so32-audit.json
python3 -B - <<'PY'
import json
p,b=[json.load(open(name+"-audit.json")) for name in ("tw22-so32","tw25-po")]
assert p["Aobs"]==b["Aobs"] and p["length"]==b["length"]==32768
assert p["replay_exact"] and all(p["gates"].values())
assert p["Bobs"]["owner"]!=b["Bobs"]["owner"]
assert not b["replay_exact"] and b["alignment"]["http"]["measured_exact"]==31
print("same Aobs, ordered parent 32/32 and full-only child 31/32")
PY
