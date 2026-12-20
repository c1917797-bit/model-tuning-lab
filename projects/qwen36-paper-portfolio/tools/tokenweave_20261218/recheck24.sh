#!/usr/bin/env bash
# Read-only on yyp, using the existing immutable owner directories.
set -euo pipefail
D=$(realpath "${D:?directory holding tw19wd and tw24norm}")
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
b0b84c09e9cc5d496ccb17d26b3bd8dcbf79e6d5f0639919af6837d8818f331f  tw19wd/cause24.py
c24db4db137e4752de8a55891f71aa85a947dde92e0b0edf13df63757109691c  tw19wd/cause24_owner.sh
4c9a4deee32acd2d77dcd702d155d1332828f84befe3f67536c94fd75a0d5476  tw19wd/cells24.py
18a8b3b7415d805bdf8e0f70474c8aa7cbbc3d4e4498afbf7013935b877b9e46  tw19wd/compare24.py
75a3dd6231f169c58f94714170e600616c41876942c4a8da27fdd8dc811bd7a2  tw19wd/conv24.py
81730f548384385cd792826cd0c354c80722699f8908787c399d07e89862aa2b  tw19wd/device24.py
332fe3938a12dcdd25426a52daac055bbe1ea5f1f2fbe7c6fb0592dc42923d59  tw19wd/device24_owner.sh
c01846ec5ede977e71b98e2070a039be397fb7886088befa4e1a1f065a2dc316  tw19wd/embed24.py
3a4ee5ed97128740eb25e555327b031aaa9e37b08e86ebf657859b7b243fc402  tw19wd/fixed24.py
2be3816a3afcf0a6f16f906fd78f51ae947631a9cc29a4bfe4850a3fcb7144f3  tw24full/full24.py
0eac3fa7166635c088132f2e0613d08f47c0ad09e9452c6206223ea85e4c37b9  tw24full/full24_owner.sh
6420b435d5204258f20e2adaf358ac5aad6099d17a026ed5472b65040eb37b3d  tw24hyper/hyper24.py
0e5de29c270c66f8b2617dd335875b6654a7051a8fdb684581b7eb2a6fc833d5  tw24hyper/hyper24_owner.sh
6e9ebbb9b7abc3382f6cd53bd3ed5e57c1a72a641d12301e01b24b28590b67de  tw19wd/isolate24_fx.py
6de764bfc492334ea88efd127899ea1569ccc6ea96d0f555ad269db642263c61  tw19wd/manifest24.py
49624ac8aaef50d20e1e368db6ddcbec1ac083ec3efff7c967bef6261220806d  tw19wd/native24.py
cb3bba2eeb4937e299e6f8b8ec76298f37f420d357fd3226d78d9e57cea2505e  tw24norm/norm24.py
8f2388666148f08ca657343273cf5c3cc35ddb11a9709e7d86e8aa4aefa8cb4c  tw24norm/norm24_owner.sh
0dd19f3133e33ecfac60801399fa74819655c3dc51bd231a99c41bf6fa6e52e2  tw22paper/norm24_plugin.py
cdb0f0c981c922e39ed3315e60b38b7233004c7069e8390e6c846378ef5dc66e  tw19wd/order24.py
fddbee0ed2a822a74f2a0f407f4283375f50c45c7da26d990fc70611182b73c8  tw19wd/retry24.py
6b3a58b4c3f8d3e7d7208d302bea3965dd203710747b31bc80fe9d2c06a0085f  tw19wd/retry24_owner.sh
816337408e979e9fc45b9347e97d17508d901ec82388d2e9a5b8313f45c9c548  tw19wd/shadow24.py
142986f5367651069194185184987cb5a699e6f85e6eeeebc720bc1a1c6f9de6  tw19wd/shadow24b.py
05ffa27036c681300112374857022bc1cdaeb035c5044e51a4553f50c9ea370a  tw19wd/slot24.py
e2f500c215a2070e2740ead7f5b39e4fb350383433c120704d50110da15a3dd1  tw19wd/slot24_owner.sh
0ae563b4f88d5c82ccecaef5aaccc71f331d83079cfbeb28a3891c13f77a114e  tw19wd/stable24.py
163ab0afa14c2743e910b55d0f5d88e38d2592e2f42d33314df79bc4e8bc11a7  tw19wd/state24.py
6d69dfa2a7cb94e7aa81a5d027189653596057a473fbb93c53196c500cee242b  tw19wd/state24_fx.py
8871fa28420ca979d88b0dce379f5d310f7560de78a91e70b2cbfd83c99e8232  tw19wd/strict24.py
960a13bd634351bfe0cf53e0a75fac199b266a46eb6c4479c5db356bbc4e777a  tw19wd/switch24.py
e8304158b06a4240fe5d99b1405774df6a2b6dc9486a7667cc66fedaa997ed96  tw19wd/switch24_owner.sh
f48a0d1a79baaf1353e178070abfd81314ba8caed70d0cc04da03d60858ac958  tw19wd/tail24.py
accdb9ad825434204a6c9f0e207e91237c870326dbbed5cce71955a163d4eafa  tw19wd/tail24_owner.sh
d7b40104cf642d65bcbd9fd6fd40e6216097838a1bffa13c934763f60a7b9bd5  tw19wd/timeline24.py
7eaf81de2a650a881850db2545d4c58b6b5216c50a6811f8ab17cc09342a7f5b  tw19wd/attribution24.py
HASH
echo 'verified tool sources'
cd "$D/tw19wd"
closed 1 tw24-a
grep -qF 'RuntimeError: projection observer prefill offsets' "$owner/Aobs/server.stdout"
python3 -B cells24.py "${opts[@]}" --control "$R"/tw23-pa.* --candidate "$R"/tw23-pb.* \
    --replay "$R"/tw23-ra.retry1.* --report tw23-pb-audit.json \
    --replay-report tw23-ra.retry1-audit.json |cmp - tw24-cells.json
for label in A R;do
    tag=tw24-${label,,}2
    closed 0 "$tag"
    grep -qx 0 "$tag-audit-exit"
    python3 -B "$PWD/fixed24.py" plan "$label" "${opts[@]}" |cmp - "$tag-plan.json"
    python3 -B "$PWD/fixed24.py" audit "$label" "${opts[@]}" --owner "$owner" |cmp - "$tag-audit.json"
done
args=(--control "$R"/tw24-a2.* --replay "$R"/tw24-r2.* --report tw24-a2-audit.json --replay-report tw24-r2-audit.json)
python3 -B fixed24.py compare "${opts[@]}" "${args[@]}" |cmp - tw24-compare.json
python3 -B shadow24b.py "${args[@]}" --comparison tw24-compare.json |cmp - tw24-shadow-b.json
sha256sum tw24-{cells,compare,shadow-b}.json
python3 -B timeline24.py "${opts[@]}" |cmp - tw24-time.json
sha256sum tw24-time.json
pin=7d20e01a67171997b9e4fa9c450abb5adbcb087ee4189a09590e56d6f38a8d47
python3 -B retry24.py plan "${opts[@]}" |cmp - retry24-plan.json
closed 1 tw24-e
grep -q "partially initialized module" "$owner/stderr.log"
closed 1 tw24-e2
grep -qF 'Device properties not initialized' "$owner/stderr.log"
cd "$D/tw19wd"
closed 0 tw24-s
python3 -B slot24.py plan |cmp - slot24-plan.json
test ! -s tw24-s-audit.json
python3 -B manifest24.py slot 7c9fe5f3e1a42f8fb6b8a8ea39c1f50d8a70aef62d4c80202dcb9e3f3f834de2 --plan slot24-plan.json --pin bed7de4e89c45b7dca49a1310d1d49a334190d8663ba29118b5a15c443b956eb --out "$owner/results" |cmp - tw24-s-rank.json
sha256sum tw24-s-rank.json

pin=dbaa70fe0f02c1e97b9207ab26b9ece5054954033b9e47f04e9b77b5050fc18c
python3 -B device24.py plan "${opts[@]}" |cmp - device24-plan.json
closed 0 tw24-e3
python3 -B device24.py audit --pin "$pin" --plan device24-plan.json --out "$owner/results" \
    --report tw24-a2-audit.json --replay-report tw24-r2-audit.json |cmp - tw24-e3-audit.json
sha256sum tw24-e3-audit.json

python3 -B manifest24.py strict 6a6c8d13c392a42538cb797cf7eb31b56531bb4527bc5aca2bc6a6bf4ba0c308 --pin "$pin" --plan device24-plan.json --out "$owner/results" \
    --report tw24-a2-audit.json --replay-report tw24-r2-audit.json --audit tw24-e3-audit.json |cmp - tw24-e3-strict.json
sha256sum tw24-e3-strict.json
python3 -B attribution24.py |cmp - tw24-e3-locations.json
sha256sum tw24-e3-locations.json
echo "f460cfd82ae5fb1c025d68eff88f5d14420e84a05a238f05be3c21e749de34c2  placement24.py" |sha256sum --quiet -c -
echo "eb8e1b7fb1b05866ec6db0d353c5bbf2c8efd98917d6c279e621708f999cd1d8  tw24-e3-placement.json" |sha256sum --quiet -c -
python3 -B placement24.py . |cmp - tw24-e3-placement.json
sha256sum tw24-e3-placement.json

export Q38_BA_FMT=2
cd "$D/tw24norm"
closed 1 tw24-n
python3 -B norm24.py "$C" |cmp - plan.json
python3 -B - "$owner/results" "$D/tw19wd/tw24-r2-audit.json" <<'PY'
import json,sys
from pathlib import Path
plan=json.load(open("plan.json"))
heads=json.load(open(sys.argv[2]))["state"]["heads"]
for rank,head in enumerate(heads):
    assert head["rank"]==rank and head["physical"]==rank+2
    for layer in ("4","20"):
        w=head["ba"][layer]
        assert w["sha"]==plan["ba"]["rank_sha256"][layer][rank] and w["format"]==2
    d=json.load(open(Path(sys.argv[1])/f"rank-{rank}.json"))
    assert d["rank"]==rank and d["physical"]==rank+2 and d["config"]==plan
    f,=d["frames"]
    assert f["layout"]["A"]["rows_examined"]==7184
    for arm,failed in (("A",[]),("B",["ba"])):
        assert f["trace"][arm]["failed"]==[failed]*6
PY
cd "$D/tw24full"
closed 0 tw24-f
python3 -B full24.py "$C" |cmp - plan.json
python3 -B full24.py "$C" "$owner/results" --pin 72a2c16568bb1f63e824e2134247ebc5c4a338dc2cefa56ac30a7d50f38abb25 |cmp - tw24-f-audit.json
sha256sum tw24-f-audit.json
unset Q38_BA_FMT
cd "$D/tw24hyper"
closed 0 tw24-h
python3 -B hyper24.py "$C" |cmp - plan.json
python3 -B hyper24.py "$C" "$owner/results" --pin 1bd598aa7d39c71783f093de74bb3ddbd8cf8046bc3bf122311d9474e9d98939 |cmp - tw24-h-audit.json
sha256sum tw24-h-audit.json

cd "$D/tw24p32"
tool="$D/tw22paper/norm24_plugin.py"
args=("$D/tw22stack" "$D/tw24p32" --route full)
python3 -B "$tool" check "${args[@]}" |cmp - "$D/tw22paper/tw24p32.json"
for item in pv:verify;do
    tag="tw24-${item%:*}"
    mode=${item#*:}
    closed 0 "$tag"
    grep -qx 0 "$tag-coverage-exit"
    { rc=0; python3 -B audit_mix.py "$D/pressure02" "$mode.json" "$owner" || rc=$?
      [[ "$rc" = 0 || "$rc" = 2 ]] && grep -qx "$rc" "$tag-http-exit"
    } |cmp - "$tag.json"
    python3 -B audit_live.py "$owner" "$tag.json" |cmp - "$tag-audit.json"
    python3 -B vtc22_audit.py "$owner" "$tag-audit.json" |cmp - "$tag-extra.json"
    python3 -B "$tool" coverage "${args[@]}" --reports "$owner" "$tag-audit.json" "$tag-extra.json" |cmp - "$tag-coverage.json"
    sha256sum "$tag.json" "$tag-audit.json" "$tag-extra.json" "$tag-coverage.json"
done
