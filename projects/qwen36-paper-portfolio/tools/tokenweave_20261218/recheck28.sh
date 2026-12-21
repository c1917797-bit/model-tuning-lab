#!/usr/bin/env bash
# Read-only on yyp, using the existing immutable owner directories.
set -euo pipefail
D=$(realpath "${D:?directory holding tw19wd and the tw28 experiment folders}")
R=$(dirname "$D")
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3
export Q38_TW_LIB="$D/tw35" Q38_FFN_LIB="$D/tw19ffn" Q38_VARIANT="$D/tw19depth6"

closed() {
    local expected=$1 tag=$2 stages=("$R/$2".*)
    [[ ${#stages[@]} = 1 && -d "${stages[0]}" ]]
    owner=${stages[0]}
    list="$PWD/$(basename "$owner").evidence"
    (cd "$owner";grep -qx "$expected" exit_code;sha256sum --quiet -c SHA256SUMS
     sha256sum --quiet -c "$list";find . -type f -print0 |LC_ALL=C sort -z|xargs -0 sha256sum |cmp - "$list")
    sha256sum "$list"
}
n=$(realpath "$D"/../../../../vllm-ascend030-runtime.ZmIQP1Jk)
r="$R"
for stage in "${@:?stage required}";do
    cd "$D/tw19wd"
    tag=tw28-$stage
    unset Q38_TILE28
    C="$R/q38tw-frame03.RBT4Om1Z/candidate"
    case "$stage" in
      la|lc|drift|exact|pack|stack|long|open|match|repeat)
        closed 0 "$tag"
        refs=()
        if [[ $stage = open || $stage = match || $stage = repeat ]];then
            entry=open28.py
            args=(F --helpers "$D/pressure02")
            if [[ $stage = match || $stage = repeat ]];then
                args=(R --helpers "$D/pressure02" --candidate "$r"/tw28-open.*)
            fi
            refs=(--control "$r"/tw27-na32.*)
            sha256sum --quiet -c - <<'HASH'
cc9fbcb6cb7dcb201101f61e986869a2f23c8dab0df95e8fa47716e41f4003e0  open28.py
44ea8554174a21bd3d8ff737d858793cfb71333a7aabc3639dc68093c3f73b3e  pack28.py
536c75280deb86c615457e4b8dcc8b7a270b330c97415a6ff7aa177aa7f9618c  pack_live28.py
HASH
        elif [[ $stage = long ]];then
            entry=long28.py
            args=(--helpers "$D/pressure02" --frozen "$D/natural-q64.QArrOr70/private/frozen.json")
            sha256sum --quiet -c - <<'HASH'
be06b057159df73f4ff559de03f610f59050524e3a752a1357c3c01ddfe8df03  long28.py
44ea8554174a21bd3d8ff737d858793cfb71333a7aabc3639dc68093c3f73b3e  pack28.py
536c75280deb86c615457e4b8dcc8b7a270b330c97415a6ff7aa177aa7f9618c  pack_live28.py
HASH
        elif [[ $stage = stack ]];then
            entry=stack28.py
            args=(--helpers "$D/pressure02")
            sha256sum --quiet -c - <<'HASH'
d935b02c891f8e7569d8404103e37c749fc16e90e3facaaedf53517269c5833c  stack28.py
44ea8554174a21bd3d8ff737d858793cfb71333a7aabc3639dc68093c3f73b3e  pack28.py
536c75280deb86c615457e4b8dcc8b7a270b330c97415a6ff7aa177aa7f9618c  pack_live28.py
HASH
        elif [[ $stage = pack ]];then
            entry=pack_live28.py
            args=(A --helpers "$D/pressure02" --control "$r"/tw27-na32.* --candidate "$r"/tw27-nc32.*)
            sha256sum --quiet -c - <<'HASH'
536c75280deb86c615457e4b8dcc8b7a270b330c97415a6ff7aa177aa7f9618c  pack_live28.py
44ea8554174a21bd3d8ff737d858793cfb71333a7aabc3639dc68093c3f73b3e  pack28.py
HASH
        elif [[ $stage = exact ]];then
            entry=exact28.py
            args=(A --helpers "$D/pressure02" --workspace "$n/rootfs/vllm-workspace")
            sha256sum --quiet -c - <<'HASH'
b9774cd176b75122f70ca092fd22a6277c503d8df139e4dc3f5468df62c535fb  exact28.py
HASH
        elif [[ $stage = drift ]];then
            entry=drift28.py
            args=(A --helpers "$D/pressure02" --workspace "$n/rootfs/vllm-workspace")
            sha256sum --quiet -c - <<'HASH'
e8466b7929fcc00118cb7e7446b2865c8c0d63900c4a463c5c29a1e368158a6a  drift28.py
ca5cc017ee36dd46d7e13d261843c0e05dd9db1752a14bc6295f8294408d9341  drift28_probe.py
HASH
        else
            entry=q32live28.py
            args=(A --helpers "$D/pressure02" --control "$r"/tw27-na32.* --candidate "$r"/tw27-nc32.*)
            if [[ $stage = lc ]];then
                args[0]=C
                refs=(--other "$r"/tw28-la.*)
            fi
            sha256sum --quiet -c - <<'HASH'
28217e105a681b0cf3b8ab71275df6312ed1e57e5a956b86401d8553dd98cd3e  q32live28.py
HASH
        fi
        python3 -B "$PWD/$entry" plan "${args[@]}" |cmp - "$tag-plan.json"
        code=$(cat "$tag-audit-exit")
        [[ $code = 0 || $code = 2 ]]
        verify() {
            local rc=0
            python3 -B "$PWD/$entry" audit "${args[@]}" --owner "$owner" "${refs[@]}" || rc=$?
            [[ $rc = "$code" ]]
        }
        verify |cmp - "$tag-audit.json"
        if [[ $stage = repeat ]];then
            cmp tw28-match-plan.json tw28-repeat-plan.json
            closed 0 tw28-match
            closed 0 tw28-open
            python3 -B - "$D" <<'PY'
from pathlib import Path
import json
import sys
import open28 as o

D = Path(sys.argv[1])
root = D.parent
F = root / "tw28-open.bvBpsSm4"
ctx, (_, candidate, cf) = o.replay(D / "pressure02", F)
runs = []
for name in ("tw28-match.5OrVm6Kt", "tw28-repeat.6SLmOLxG"):
    p = root / name
    a = o.native_inspect(ctx, p)
    o.check(a["first"] == a["dispatched"] == ctx.keys[2:], "admission")
    rows, _ = o.f.read_trace(ctx, p, a)
    runs.append((a, rows))
runs.append((candidate, cf))
for key, i, j in (("R_R2", 0, 1), ("R_F", 0, 2), ("R2_F", 1, 2)):
    a, left = runs[i]
    b, right = runs[j]
    comp = o.n.comparison(a, b, left, right)
    diff = comp["alignment"]["http"]
    print(key, json.dumps(dict(
        gates=comp["gates"], http_exact=diff["measured_exact"], first=comp["first_fields"],
        count=comp["scan"]["prefix"]["hidden"], comparable=comp["scan"]["comparable_rows"],
        strict=all(comp["gates"].values())), sort_keys=True))
PY
        fi
        sha256sum "$tag-plan.json" "$tag-audit.json"
        continue ;;
      capture)
        closed 0 "$tag"
        unset Q38_TW_LIB Q38_FFN_LIB Q38_VARIANT
        sha256sum --quiet -c - <<'HASH'
85813e91bc303307705f2fc03e796bcafdf0a53e540164fcd568edbb06b0ef57  capture28.py
HASH
        python3 -B "$PWD/capture28.py" plan --helpers "$D/pressure02" |cmp - "$tag-plan.json"
        python3 -B "$PWD/capture28.py" audit --helpers "$D/pressure02" --owner "$owner" |cmp - "$tag-audit.json"
        sha256sum "$tag-plan.json" "$tag-audit.json"
        export Q38_TW_LIB="$D/tw35" Q38_FFN_LIB="$D/tw19ffn" Q38_VARIANT="$D/tw19depth6"
        continue ;;
      pulse)
        cd "$D/tw28share.MZBU4C6M"
        entry=pulse28.py
        pin=64724f794b01e86aee3097c9d623db418ba78b0886588ec072d3f63bdce5921a ;;
      held)
        cd "$D/tw28tile.b18k3LoO"
        cap=("$r"/tw28-capture.*)
        [[ ${#cap[@]} = 1 && -d "$cap/candidate" ]]
        grep -qx 0 "$D/tw19wd/tw28-capture-audit-exit"
        C="$cap/candidate"
        entry=held28.py
        pin=964a671b75617b432fababce85f1849f65ea7f89632e26a12a0010ae5e1e7e18
        export Q38_TILE28=Z ;;
      range)
        cd "$D/tw28tile.b18k3LoO"
        entry=range28.py
        pin=dbd10acdf7c266d5e205323845b38e2d12035bc90806cadb6a7860a1e0ca399f ;;
      bridge)
        sha256sum --quiet -c - <<'HASH'
659a4c2f12b6887f7467fdf75870531d1c8143926c4fe0cf8461b486624c6bd1  bridge28.py
0ce481f51ec83567089f1f5f54815688d825186f70c7024fa0b28fe28e6fd98a  tw28-bridge.json
HASH
        python3 -B bridge28.py "$r" |cmp - tw28-bridge.json
        sha256sum tw28-bridge.json
        continue ;;
      spread)
        sha256sum --quiet -c - <<'HASH'
993a0ab4fa6502f1349631497d5ec679479171d1b0908a43ff38583af39f95d2  native_spread28.py
a792945d74ceb35385a78f9cdde8b589ab09e912b47aa72c38298b759293c7d1  tw28-native-spread.json
HASH
        python3 -B native_spread28.py "$r" |cmp - tw28-native-spread.json
        sha256sum tw28-native-spread.json
        continue ;;
      share)
        cd "$D/tw28share.MZBU4C6M"
        entry=share28.py
        pin=ebc0cddab18dca27936e11041064e32775c71d88d19ef9c791844cd3ec68ad0c ;;
      kn)
        cd "$D/tw28tile.b18k3LoO"
        entry=tile28.py
        pin=14b45578cf549b2f53124b71fe38c1ee404f273e8c74c44f18fbedc562afbd56
        export Q38_TILE28=T ;;
      nz)
        cd "$D/tw28tile.b18k3LoO"
        entry=tile28.py
        pin=c0faf8a234a04ed26c08e4423d4442ceba17362a9543504f8773d3ae575e5324
        export Q38_TILE28=Z ;;
      internal)
        cd "$D/tw28tile.b18k3LoO"
        entry=internal28.py
        pin=a0d6b704ba82a7aba28e2bdf3ff2151e58a9773c6301e5e385a3911c543f7e02
        export Q38_TILE28=Z ;;
      front)
        cd "$D/tw28tile.b18k3LoO"
        entry=front28.py
        pin=64c18d1e39fccbd81d4831ce1ac40a4becf898f67e9a056a769ceaeb76864e40 ;;
      *) echo "Unknown stage" >&2;exit 1 ;;
    esac
    python3 -B "$entry" "$C" |cmp - "$tag-plan.json"
    if [[ $stage = nz ]];then
        closed 1 "$tag"
        grep -qm1 'NZ not active' "$owner/stderr.log"
        grep -qm1 'allow_internal_format=False' "$owner/stderr.log"
        sha256sum "$tag-plan.json"
        continue
    fi
    closed 0 "$tag"
    python3 -B "$entry" "$C" "$owner/results" --pin "$pin" |cmp - "$tag-audit.json"
    sha256sum "$tag-plan.json" "$tag-audit.json"
done
