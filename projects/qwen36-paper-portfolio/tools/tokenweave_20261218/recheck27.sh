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
cd "$D/tw19wd"
sha256sum --quiet -c - <<'HASH'
64dea1f1b93f40adf24c09e7b04bbf52f560f6bcc8a37b1fc0ad418c68173092  case27.py
d057a68b9c16357187b97ca940529c9289d08078e6446f52f122282223d2a482  q32native27.py
5455f41f59aa9386c2bbcb2d380f4852e21aff9173274a713ea43d73d9cdc52d  q64native27.py
96ae7530729903cf3de0df3ad75788c85f0bf55ffc78e61ba3f9122221e549e7  q32free27.py
ffce11f2f8b2ff643a7244ba306e3b5977c2557771a355cae7f5e8ce980e2b06  free26_sse.py
7e8b6790f95990ba9e3eca601645be00fc6814089b5caee058664110e04a541e  q64free27.py
30be58e0737b3b4938e85ea83e29828e480dfe89065e54f8bf91f4ac5f56e402  fia27.py
b9c19465722dfeee2aa60777f2960ee6c41005c5c89d2847d431e661ae214fb6  fia27_probe.py
631573df08b537d53b87494426f68ad352d154b4b3319d41ecb8c2fe9d0fd3a1  geometry27.py
7371e986b5e7ee17f0c74ba33e8a7bd5b877e216ac28e2c57b6b309e43e6e26c  geom64_27.py
0175ecc66d860bc4936996e8984b9457053ceb6d57c13b8b88a7e55fa18c0ecb  place27.py
3df19c45f23ceb33a6c9025070e6219c9372c5ade6a66fec72d758fa0c3f1b6b  place27_owner.sh
31c578af510bfba08e1d3e955d581a4f1d1720d2d3076447fd121ff3d7c33431  witness27.py
f0eaebaba553cebabcefc97357ca1cbf40fca4a82fbc35c524fc63e056aafbc1  tail27.py
5fd171401cc003e3ca8d4cc90e6fddd9398a6e30c9f132bd94cc520f6c438e9c  tail27_owner.sh
HASH
status_is() {
    local expected=$1 rc=0
    shift
    "$@" || rc=$?
    [[ $rc = "$expected" ]]
}
q64=("${opts[@]}" --coverage-pin e1062a0b4622f2c11cd988fa8cabb896856dda9516f854d35be4551eb48bf42e)
for arg in "${@:-}";do
    cd "$D/tw19wd"
    tag=tw27-$arg
    refs=()
    case "$arg" in
      mix|sweep|fold)
        if [[ $arg = mix ]];then
            cd "$D/tw27mix.InmXpi6n"
            pin=a468e02ae6976f341198cdddf629956c9d3629f8d76ea48d2fcf37184392fb69
        elif [[ $arg = fold ]];then
            cd "$D/tw27fold.UA4CjuQj"
            pin=893787f8768176ae1b64dc2274d4f2913b73c29e9e3b197a2ddb15dcb0137f6b
        else
            cd "$D/tw27sweep.Ia37ElNk"
            pin=41cf094e7b101bc9acafa3dc5a694e63465c934e83e30395f6f2b8058f9d07d9
        fi
        closed 0 "$tag"
        python3 -B "$arg"27.py "$C" | cmp - plan.json
        python3 -B "$arg"27.py "$C" "$owner/results" --pin "$pin" |cmp - "$tag-audit.json"
        sha256sum plan.json "$tag-audit.json"
        continue ;;
      geo32|geo64|geo64ord)
        if [[ $arg = geo32 ]];then
            output=tw27-geometry32-ordered.json
            python3 -B "$PWD/geometry27.py" --helpers "$D/pressure02" --control "$R"/tw27-na32.* \
              --candidate "$R"/tw27-nc32.* --native "$R"/tw27-r32.* |cmp - "$output"
        else
            output=tw27-geometry64-free.json
            if [[ $arg = geo64ord ]];then
                refs=(--ordered "$R"/tw27-r64.*)
                output=tw27-geometry64-ordered.json
            fi
            python3 -B "$PWD/geom64_27.py" "${q64[@]}" --control "$R"/tw27-a64.* \
              --candidate "$R"/tw27-c64.* "${refs[@]}" |cmp - "$output"
        fi
        sha256sum "$output"
        continue ;;
      place)
        closed 0 "$tag"
        python3 -B place27.py plan --helpers "$D/pressure02" --control "$R"/tw27-na32.* \
          --candidate "$R"/tw27-nc32.* --q64-geometry "$PWD/tw27-geometry64-free.json" \
          --control64 "$R"/tw27-a64.* --candidate64 "$R"/tw27-c64.* --frozen "${q64[3]}" \
          --coverage-pin "${q64[5]}" |cmp - "$tag-plan.json"
        pin=$(python3 -B -c 'import json;print(json.load(open("tw27-place-plan.json"))["pin"])')
        python3 -B place27.py check --plan "$PWD/$tag-plan.json" --pin "$pin"
        python3 -B place27.py audit --plan "$PWD/$tag-plan.json" --pin "$pin" \
          --out "$owner/results" |cmp - "$tag-audit.json"
        sha256sum "$tag-plan.json" "$tag-audit.json"
        continue ;;
      witness)
        code=$(cat tw27-witness-exit)
        [[ $code = 0 || $code = 2 ]]
        status_is "$code" python3 -B "$PWD/witness27.py" "${q64[@]}" --control "$R"/tw27-a64.* \
          --candidate "$R"/tw27-c64.* --ordered "$R"/tw27-r64.* |cmp - tw27-witness.json
        sha256sum tw27-witness.json
        continue ;;
      tail)
        closed 0 "$tag"
        pin=68836106de0404f94c86405eebb524e1354d723435b0e6043a9dce0c39f2d4da
        python3 -B tail27.py plan |cmp - "$tag-plan.json"
        python3 -B tail27.py audit --pin "$pin" --out "$owner/results" |cmp - "$tag-audit.json"
        sha256sum "$tag-plan.json" "$tag-audit.json"
        continue ;;
      history)
        python3 -B case27.py "$R" | sha256sum |grep -Fq f8ce997ac6cdbe3218d52e5c94642c1bacbc1dd7b601749b8b0fd95a18ee5e82
        echo "history checked"
        continue ;;
      na32|nc32)
        entry=q32free27.py
        args=(Aobs --helpers "$D/pressure02")
        if [[ $arg = nc32 ]];then
            args[0]=Bobs
            refs=(--control "$R"/tw27-na32.*)
        fi ;;
      a64|c64)
        entry=q64free27.py
        args=(Aobs "${q64[@]}")
        if [[ $arg = c64 ]];then
            args[0]=Bobs
            refs=(--control "$R"/tw27-a64.*)
        fi ;;
      fia)
        entry=fia27.py
        args=(A --helpers "$D/pressure02" --workspace "$W") ;;
      r32)
        entry=q32native27.py
        args=(--helpers "$D/pressure02" --candidate "$R"/tw27-nc32.*)
        refs=(--control "$R"/tw27-na32.*) ;;
      r64)
        entry=q64native27.py
        args=("${q64[@]}" --candidate "$R"/tw27-c64.*)
        refs=(--control "$R"/tw27-a64.*) ;;
      *) echo 'Unknown or missing receipt ID' >&2;exit 1 ;;
    esac
    closed 0 "$tag"
    python3 -B "$PWD/$entry" plan "${args[@]}" |cmp - "$tag-plan.json"
    code=$(cat "$tag-audit-exit")
    [[ $code = 0 || $code = 2 ]]
    status_is "$code" python3 -B "$PWD/$entry" audit "${args[@]}" --owner "$owner" "${refs[@]}" |cmp - "$tag-audit.json"
    sha256sum "$tag-plan.json" "$tag-audit.json"
done
