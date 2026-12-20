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

cd "$R"
sha256sum --quiet -c - <<'HASH'
ae2e1fea19aace31ff99e5395ee22005405d40b225e538c5cae9e87f97581940  .main-state/tp4-tw25-k.4l5ixpye/native_exit.json
92cf11d0ebdeb6855574236ea999b91943e7a7a55fc35dae9c834fe30bb5c58c  tw25-k.eSCFB818/npu-before.txt
d78d2418de191b521329f8695f8867688f7d1834f3172601d4f206c1bac4b0c4  tw25-k.eSCFB818/owner.pid
5595c249ef66ed50192b3d163d3cd0c71bdbddc6e3934f73802c229365dd1a48  tw25-k.eSCFB818/owner.procstat
b478c72128cd05c8050983d319882cfd584e8c94666d0a445210e4873903c34d  tw25-k.eSCFB818/started_target_clock
e48face25954febc788a34cba0ce9b7a0d836118d78a769d8ab8c61f1b592709  tw25-trans.physical-5.jxqENrq7/SHA256SUMS
HASH
[[ ! -e tw25-k.eSCFB818/exit_code && ! -e tw25-k.eSCFB818/results ]]
(cd tw25-trans.physical-5.jxqENrq7;grep -qx 1 exit_code;sha256sum --quiet -c SHA256SUMS;grep -q 'KeyError: 7186' stderr.log)
cd "$D/tw19wd"
tag=tw25-tr
closed 0 "$tag"
sha256sum --quiet -c - <<'HASH'
655e198917fe3250c3fef616d3c17ae59806f9d93fd8220e5ccb42d6f1f01efc  ../../tw25-tr.physical-5.GmuuChPW/SHA256SUMS
d11ddea68b4b8be2adcadc7ce276760b8655563415f7aa75bfbccd5fb3c1eb51  tw25-tr.physical-5.GmuuChPW.evidence
ea7a560652f4684211e85cb0156a89e49416443754fdd32042d5ce3db9c7d243  tw25-tr-audit.json
HASH
pin=26ca646bddaf5d78a6bb0e260835092694e96514d91f80de8cb01ba02dbcb82d
[[ "$(python3 -B transfer25r.py plan)" == "$pin" ]]
python3 -B transfer25r.py audit --pin "$pin" --owner "$owner" |cmp - "$tag-audit.json"
sha256sum "$tag-audit.json"
cd "$D/tw19wd"
tag=tw25-s
closed 0 "$tag"
sha256sum --quiet -c - <<'HASH'
2612f18e919571753e4ea5efa093a9b22b02bd580d309f5ff31a299fe1473105  ../../tw25-s.physical-5.UBw0XIOS/SHA256SUMS
7697bd4190880f3f95a9c7174e7dfc5cc720c0fb24ecac5203ddbd655f46f18b  tw25-s.physical-5.UBw0XIOS.evidence
6e294936b0bec92e742ee217949bd15c89ac4337b91436867045223daf953191  tw25-s-clean.json
HASH
pin=e5c4de063e2f230119215002a2358613e3f0e9cd79d211c299b8ee8c3a26b604
[[ "$(python3 -B single25.py plan)" == "$pin" ]]
python3 -B single25.py audit --pin "$pin" --owner "$owner" |cmp - "$tag-clean.json"
sha256sum "$tag-clean.json"
echo 'd6fa800217bfba7b4a751a32abc3583cebab2da76e8fd1713e4ed4e9ae12685b  tw25-whole-clean.json'|sha256sum --quiet -c -
python3 -B whole25.py "$R/tw25-g.RnxrHrSX" 6e294936b0bec92e742ee217949bd15c89ac4337b91436867045223daf953191 "$owner" |cmp - tw25-whole-clean.json
cd "$D/tw19wd"
tag=tw25-ksr
closed 0 "$tag"
sha256sum --quiet -c - <<'HASH'
ed4bd5f30d11a53999cb9f99589e47a6bf151557fdc70ad45dd7d8c6236dcd1f  ../../tw25-ksr.physical-5.5ebLZmwL/SHA256SUMS
a88031d18c691a45225f5fec0f5c9fc033f0d575473025ab0fd62c167c1732b3  tw25-ksr.physical-5.5ebLZmwL.evidence
da5ebc20005c9735ef2dcd752dd36ce803137ac2a66f0ddef26546a67457cba0  tw25-ksr-audit.json
HASH
pin=2280a90d55224b14c0fe2d14cf6c1014540273e1f3de106773eecbea338a1809
[[ "$(python3 -B ksolo25.py plan)" == "$pin" ]]
python3 -B ksolo25.py audit --pin "$pin" --owner "$owner" --helpers "$D/tw25sm.rJMc0ClF" --stream "$D/tw22stack" |cmp - "$tag-audit.json"
sha256sum "$tag-audit.json"
cd "$D/tw25join.ncf2QqoL"
tag=tw25-ms
closed 0 "$tag"
sha256sum --quiet -c - <<'HASH'
18f898700ab6112695d9b0ea601de584c8dfe62971c0f4799b2e12d37423ebb8  ../../tw25-ms.physical-5.nHc90x8V/SHA256SUMS
7dbe1a4f68ed449f0fbe0d25ffde4e860a3a457928ccc8d9edf453695e0c8f42  tw25-ms.physical-5.nHc90x8V.evidence
671d05759f50f4bb99560445259fd34979571387f35a88b553866fa2f16c0974  tw25-ms-audit.json
HASH
pin=d1761560cb5bd772f666ec41f7fe50cdc8011719bd9e4919c2c4e5b047b325ae
[[ "$(python3 -B mergesolo25.py plan --root "$C")" == "$pin" ]]
python3 -B mergesolo25.py audit --pin "$pin" --owner "$owner" --root "$C" |cmp - "$tag-audit.json"
sha256sum "$tag-audit.json"
