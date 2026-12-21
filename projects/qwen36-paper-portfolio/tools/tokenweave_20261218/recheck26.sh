#!/usr/bin/env bash
# Read-only on yyp, using the existing immutable owner directories.
set -euo pipefail
D=$(realpath "${D:?directory holding tw19wd and tw26c32}")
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
W="$D"/../../../../vllm-ascend030-runtime.ZmIQP1Jk/rootfs/vllm-workspace
W=$(realpath "$W")
cd "$D"
sha256sum --quiet -c - <<'HASH'
cc35d41fc3af8ec20f72b8330751eb5798f304530e01dfd274b90d3a9cc268fa  tw19wd/fence26.py
a7f9730dee3c81b3f0d17c277c3971927799194c18b6d0be3c22f4f1f6b1d335  tw19wd/repeat26.py
6d9ec610c4e6b83b9663e9844d0f618200510aa605679298ed563340d324786b  tw19wd/repeat26_probe.py
654668b8d39f2c33b1613de1b656c1e63607d5857a5ab74cf73698931ec0cf81  tw19wd/focus26.py
8c6b1236567328688eae5b9dbfc67b46b92e8e408362efe6a04229210250d9e3  tw19wd/focus26_probe.py
33f4177574a6d5908200490df5e920e8bef6a7859d2d7a29eb0dfcd15a3c81a1  tw19wd/long26_order.py
e90b824f6edda31cb2b4d2d4ebe929746c9a3bfc981f11330393f3c37a96cf9d  tw19wd/dispatch26.py
a28308dd4a9072f6c66f7ee15e8ea88cf432a94f87ada0c3029df95d13a2b2fb  tw19wd/dispatch26_probe.py
c6a6f3958beebc8cfc0fcf9890c13c169c40a65230d6f0c3ba730de085e0466f  tw26overlap.2HLhtGTg/overlap26.py
cc4ca479a96a9b1e39d2c77f5be26c497855f7ae1cd0fdad57b5dd63fd4639ba  tw26overlap.2HLhtGTg/overlap26_owner.sh
c0d24288a088a73e2277077330259d98a8101e7844874fef385e27034257643d  tw19wd/witness26.py
e2772f1ea9811ce016a499746ef300e39e62daa48d321b90b657af8d370d440b  tw19wd/witness26_audit.py
1b8dbb3fd42ae60cf7fb60064b4d5e1641971922e4560dbb99f1b67a01874046  tw19wd/witness26_probe.py
df2ae204d85f51b463713628ada4bcc458d09af07cc7a1702d8e49a5c02b0076  tw19wd/vanilla26.py
99a524a6c7cf01f137bb2ba617be533c22659b000c6024139a22df4fceb185c1  tw22paper/cross26.py
8e5441546c1329157b73270e096440552d00f14d5750270d0a7ab6e489a5f67e  tw22paper/cross26_build.py
b9935181b863dfd8d3e849f4c7add519c9c29dca67621bc30e2943283d99cee9  tw26piece.0ipX1643/piece26_owner.sh
2f3e8fdb0789507854384a12cedf298ce8848cef0c7eb438083941cebf634960  tw26piece.0ipX1643/piece26.py
66f9ab7f23d09419e6b848032d93679f2f9e44baea7811176f691306e4d84c14  tw25join.ncf2QqoL/join25.py
89f15728aae3cbd04d2d42a5815baa6e715bdfa22f2416ad947452111a6c1977  tw25join.ncf2QqoL/join25_owner.sh
6b30cc796fd85fdc43bb484646d87266ae320fb7202bcb78e86d377d3a5b9e3b  tw19wd/cross26_order.py
32523f2edea1a3f0a330c7636e907fe5b667733da671cbb300f50a86277926af  tw22paper/long26.py
fc937efe211d38c03cc45a1ee35fbf931283e684c8c0a556e4861910f8c80d22  tw22paper/stack64_budget22.py
9ecc93c75543dcb720f690d924eea5d82e9d8a2e44e786ee0466513543cf3bc5  tw26cost.tGuTGiMq/gatecost26.py
ead55bca1873a59d0e4b11d5573267fc914760d1f7d9a82ebb825e70701d9b14  tw26cost.tGuTGiMq/gatecost26_owner.sh
02a8482c12a14f36e3bce26fd95580d9bd3807d9ab529d77cd202189b6a4cd92  tw19wd/trace26.py
fbdd5c4f5a8186c2d9293af97b90fad4f883ca8e4cd32cea91a1a03c147ecf4a  tw19wd/trace26_probe.py
HASH
status_is() {
    local expected=$1 rc=0
    shift
    "$@" || rc=$?
    [[ $rc = "$expected" ]]
}
for arg in "${@:-}";do
    tag=tw26-$arg
    case "$arg" in
      piece|join|gc|ov)
        if [[ $arg == join ]];then
            cd "$D/tw25join.ncf2QqoL";entry=join25.py
            pin=240d3d6c23b695671735885df2a9668b93290bc834b2a1bacb08d59507159125
        elif [[ $arg == ov ]];then
            cd "$D/tw26overlap.2HLhtGTg";entry=overlap26.py
            pin=537ac02ad57c2a2bb8a5c7966766ed4a0d6c6a48fb033bca83e50393384dca3e
        elif [[ $arg == gc ]];then
            cd "$D/tw26cost.tGuTGiMq";entry=gatecost26.py
            pin=3a6755fcaf55a2bce10688b97bdb96b18b17e6d9b36a847bc3192c8c022be25c
        else
            cd "$D/tw26piece.0ipX1643";entry=piece26.py
            pin=ef56a37c6d148d254cedf52f57e9c12907218de683fbab136d9cd86c980a6636
        fi
        closed 0 "$tag"
        python3 -B "$entry" "$C"|cmp - plan.json
        python3 -B "$entry" "$C" "$owner/results" --pin "$pin" |cmp - "$tag-audit.json"
        sha256sum "$tag-audit.json" ;;
      wp|wb|a3|co|ta|tp|da|dp|fa|fp|ra|sa)
        cd "$D/tw19wd";closed 0 "$tag"
        args=(--helpers "$D/pressure02")
        other=()
        if [[ $arg = co ]];then
            entry=cross26_order.py
        else
            args+=(--workspace "$W")
            if [[ $arg = sa ]];then
                entry=fence26.py;args=(A "${args[@]}")
            elif [[ $arg = ra ]];then
                entry=repeat26.py;args=(A "${args[@]}")
            elif [[ $arg = fp ]];then
                entry=focus26.py;args=(P "${args[@]}")
            elif [[ $arg = fa ]];then
                entry=focus26.py;args=(A "${args[@]}");other=(--parent-owner "$R"/tw26-fp.*)
            elif [[ $arg = dp ]];then
                entry=dispatch26.py;args=(P "${args[@]}")
            elif [[ $arg = da ]];then
                entry=dispatch26.py;args=(A "${args[@]}");other=(--parent-owner "$R"/tw26-dp.*)
            elif [[ $arg = tp ]];then
                entry=trace26.py;args=(P "${args[@]}")
            elif [[ $arg = ta ]];then
                entry=trace26.py;args=(A "${args[@]}");other=(--parent-owner "$R"/tw26-tp.*)
            elif [[ $arg = wp ]];then
                entry=witness26.py;args=(P "${args[@]}")
            else
                other=(--parent-owner "$R"/tw26-wp.*)
                if [[ $arg = wb ]];then
                    entry=witness26.py;args=(B "${args[@]}")
                else
                    entry=vanilla26.py
                fi
            fi
        fi
        python3 -B "$PWD/$entry" plan "${args[@]}" |cmp - "$tag-plan.json"
        status_is "$(cat "$tag-audit-exit")" python3 -B "$PWD/$entry" audit "${args[@]}" --owner "$owner" "${other[@]}" |cmp - "$tag-audit.json"
        sha256sum "$tag-plan.json" "$tag-audit.json" ;;
      cv|cm)
        cd "$D/tw26c32";closed 0 "$tag"
        tool="$D/tw22paper/cross26_build.py"
        args=("$D/tw22stack" "$D/tw26c32")
        python3 -B "$tool" check "${args[@]}" |cmp - "$D/tw22paper/tw26c32.json"
        mode=verify
        if [[ $arg = cm ]];then mode=measure;fi
        python3 -B "$PWD/mp_run.py" plan "$D/pressure02" "$PWD/$mode.json" |cmp - "$tag-plan.json"
        status_is "$(cat "$tag-http-exit")" python3 -B audit_mix.py "$D/pressure02" "$mode.json" "$owner" |cmp - "$tag.json"
        python3 -B audit_live.py "$owner" "$tag.json"|cmp - "$tag-audit.json"
        python3 -B vtc22_audit.py "$owner" "$tag-audit.json"|cmp - "$tag-extra.json"
        status_is "$(cat "$tag-coverage-exit")" python3 -B "$tool" coverage "${args[@]}" --reports "$owner" "$tag-audit.json" "$tag-extra.json" |cmp - "$tag-coverage.json"
        sha256sum "$tag-plan.json" "$tag.json" "$tag-audit.json" "$tag-extra.json" "$tag-coverage.json" ;;
      lo)
        cd "$D/tw19wd";closed 0 "$tag"
        v=("${opts[@]}" --coverage-pin e1062a0b4622f2c11cd988fa8cabb896856dda9516f854d35be4551eb48bf42e)
        grep -qx 0 "$tag-plan-exit"
        python3 -B "$PWD/long26_order.py" plan "${v[@]}" |cmp - "$tag-plan.json"
        status_is "$(cat "$tag-audit-exit")" python3 -B "$PWD/long26_order.py" audit "${v[@]}" --owner "$owner" |cmp - "$tag-audit.json"
        sha256sum "$tag-plan.json" "$tag-audit.json" ;;
      lm)
        cd "$D/tw26c64";closed 0 "$tag"
        x="$D/tw22paper"
        python3 -B "$x/long26.py" check "$D/tw23guard64" "$PWD"|cmp - "$x/tw26c64.json"
        v=(--mode measure "${opts[@]}" --lists "$PWD" --verified "$R"/tw26-lv.*)
        python3 -B "$PWD/q64_live.py" plan "${v[@]}" |cmp - "$tag-plan.json"
        status_is "$(cat "$tag-http-exit")" python3 -B "$PWD/q64_live.py" audit "${v[@]}" --owner "$owner"|cmp - "$tag.json"
        python3 -B "$x/long26.py" projection "$owner" "$tag.json"|cmp - "$tag-projection.json"
        python3 -B vtc22_audit.py "$owner" "$tag-projection.json"|cmp - "$tag-vtc.json"
        status_is "$(cat "$tag-coverage-exit")" python3 -B "$x/long26.py" coverage "$owner" "$tag.json" "$tag-vtc.json"|cmp - "$tag-coverage.json"
        sha256sum "$tag.json" "$tag-projection.json" "$tag-vtc.json" "$tag-coverage.json" ;;
      lv)
        cd "$D/tw26c64";closed 0 "$tag"
        m=ec9fd3e353f3df67153688dd924b458535c989542014aec34e1cfb3ec4f4e67e
        x="$D/tw22paper"
        echo "$m  LEAN_VARIANT.json"|sha256sum --quiet -c -
        python3 -B "$x/long26.py" check "$D/tw23guard64" "$PWD"|cmp - "$x/tw26c64.json"
        v=(--deploy "$PWD" --manifest-sha256 "$m" --mode verify "${opts[@]}" --lists "$PWD")
        python3 -B "$x/stack64_budget22.py" plan "${v[@]}"|cmp - "$tag-plan.json"
        status_is "$(cat "$tag-http-exit")" python3 -B "$x/stack64_budget22.py" audit "${v[@]}" --owner "$owner"|cmp - "$tag.json"
        python3 -B "$x/long26.py" proof "$D/tw23guard64" "$PWD" --owner "$owner"|cmp - "$tag-extra.json"
        python3 -B "$x/long26.py" projection "$owner" "$tag.json"|cmp - "$tag-projection.json"
        python3 -B vtc22_audit.py "$owner" "$tag-projection.json"|cmp - "$tag-vtc.json"
        status_is "$(cat "$tag-coverage-exit")" python3 -B "$x/long26.py" coverage "$owner" "$tag.json" "$tag-vtc.json"|cmp - "$tag-coverage.json"
        sha256sum "$tag.json" "$tag-extra.json" "$tag-projection.json" "$tag-vtc.json" "$tag-coverage.json" ;;
      *) echo "Use a sealed stage name" >&2;exit 1 ;;
    esac
done
