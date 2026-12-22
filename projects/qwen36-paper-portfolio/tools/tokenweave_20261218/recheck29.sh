#!/usr/bin/env bash
# Verify existing stage evidence only. Never starts a serve or an NPU job.
set -euo pipefail
export D=$(realpath "${D:?directory holding tw19wd}")
r=$(dirname "$D")
cd "$D/tw19wd"
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3
for phase in "${@:?stage required}";do
    cd "$D/tw19wd"
    case "$phase" in
      s37) entry=span37.py; side=S ;;
      guard37) entry=liveguard37.py; side=C ;;
      range37|chain37|held37)
        cd "$D/tw32chain.T1Lr09qH"
        export Q38_TW_LIB="$D/tw35" Q38_FFN_LIB="$D/tw19ffn" Q38_VARIANT="$D/tw19depth6"
        export Q38_TILE28=Z Q38_BA_FMT=2
        C="$r/q38tw-frame03.RBT4Om1Z/candidate"
        screen=()
        mode=chain
        case "$phase" in
          range37) mode=range; pin=8aec2fd326a8376ca15d8a47e928dbb0c945d2d63583583bea844f4f796c55cc ;;
          chain37) pin=7aabdbc80e6eb305fe5084ea7cae768e9d5154f7c98cad175a5d852453acfec6 ;;
          held37)
            C="$r/tw28-capture.DAkiLSgt/candidate"
            pin=6612235b0923d3c8ad2975e203d05a8bb72ff876c2a3e9a292552bcfdb2432fa
            screen=(--screen "$r/tw29-chain37.U7eKjaAl/results") ;;
        esac
        entry=select37.py ;;
      c36) entry=span36.py; side=C ;;
      z36) entry=span36.py; side=Z ;;
      r36)
        C=real36b-private.json
        pin=be74d13e8d1123b4d58fea181c0472510d4e3f667c652b112276d64b05567c7d
        entry=replay36.py ;;
      cyclec35) entry=cycle35.py; side=Bobs ;;
      cost34)
        cd "$D/tw32chain.T1Lr09qH"
        export Q38_TW_LIB="$D/tw35" Q38_FFN_LIB="$D/tw19ffn" Q38_VARIANT="$D/tw19depth6"
        export Q38_EXCHANGE_TREE="$D/tw22route/tw22-tree-audit.json"
        C="$r/q38tw-frame03.RBT4Om1Z/candidate"
        pin=72a7fbabccbdfe811485c86cafc554016df31ccf75579c7958a1da904b19313a
        entry=cost34.py ;;
      exchange34)
        cd "$D/tw32chain.T1Lr09qH"
        export Q38_TW_LIB="$D/tw35" Q38_FFN_LIB="$D/tw19ffn" Q38_VARIANT="$D/tw19depth6"
        export Q38_EXCHANGE_TREE="$D/tw22route/tw22-tree-audit.json"
        C="$r/q38tw-frame03.RBT4Om1Z/candidate"
        pin=63b7b02c1ebb1a36dea5c99961da88806d632d2d20078141a13a916fe5092a8c
        entry=exchange34.py ;;
      rs34)
        cd "$D/tw32chain.T1Lr09qH"
        export Q38_TW_LIB="$D/tw35" Q38_FFN_LIB="$D/tw19ffn" Q38_VARIANT="$D/tw19depth6"
        C="$r/q38tw-frame03.RBT4Om1Z/candidate"
        pin=e5c757c107fb9980bd8244ca68f57408464d69dddd44c0be1ad8c826ca29a11b
        entry=rs34.py ;;
      reduce34)
        C=real34-private.json
        pin=cf34d31973afca4c2a34442dd1c7a6fa678d05621a4ab97f4a4a63a61f460676
        entry=reduce34.py ;;
      range33)
        cd "$D/tw32chain.T1Lr09qH"
        export Q38_TW_LIB="$D/tw35" Q38_FFN_LIB="$D/tw19ffn" Q38_VARIANT="$D/tw19depth6"
        export Q38_TILE28=Z Q38_BA_FMT=2
        C="$r/q38tw-frame03.RBT4Om1Z/candidate"
        pin=4f3151f07fad0549a680e87158fddcfb9ac768fef47f80f4ec5103a4f1ee3ae0
        entry=range33.py ;;
      chain32|held33)
        cd "$D/tw32chain.T1Lr09qH"
        export Q38_TW_LIB="$D/tw35" Q38_FFN_LIB="$D/tw19ffn" Q38_VARIANT="$D/tw19depth6"
        export Q38_TILE28=Z Q38_BA_FMT=2
        C="$r/q38tw-frame03.RBT4Om1Z/candidate"
        pin=d9152f8e654fd128686ba094308e78610ff2ca62db219e6c2046a2fbe069f4ad
        screen=()
        if [[ $phase = held33 ]];then
            C="$r/tw28-capture.DAkiLSgt/candidate"
            pin=44dee92a8ca287ec7b95958b9c928509a566875112b11947d4a4a7c313f4e81d
            screen=(--screen "$r/tw29-chain32.vbYBzxLm/results")
        fi
        entry=chain32.py ;;
      npass)
        cd "$D/tw29pass.edrhzi4V"
        export Q38_TW_LIB="$D/tw35" Q38_FFN_LIB="$D/tw19ffn" Q38_VARIANT="$D/tw19depth6"
        export Q38_TILE28=Z Q38_BA_FMT=2
        C="$r/q38tw-frame03.RBT4Om1Z/candidate"
        pin=ef8203ba2bc3e65ba884b292a9f8d8cb81d0a97aeb55d2eec424dcd85e0d6d9a
        entry=npass29.py ;;
      bound30|bound30b) entry=bounded30.py; side=P ;;
      abba30|abba30b) entry=interleave30.py; side=P ;;
      fixedc31) entry=fixed31.py; side=C ;;
      capturec31) entry=capture31.py; side=C ;;
      capturea31) entry=capture31.py; side=A ;;
      phasec31|phasec31b) entry=phase31.py; side=C ;;
      spana32) entry=span32.py; side=A ;;
      spanc32) entry=span32.py; side=C ;;
      cyclec32) entry=cycle32.py; side=C ;;
      pinc31|pinc31b) entry=pin31.py; side=C ;;
      streamc31) entry=stream31.py; side=C ;;
      streama31) entry=stream31.py; side=A ;;
      batcha31) entry=batch31.py; side=A ;;
      batchp31) entry=batch31.py; side=P ;;
      guardc30|repeatc30) entry=guarded30.py; side=C ;;
      alla30) entry=allranks30.py; side=A ;;
      allp30) entry=allranks30.py; side=P ;;
      fulla30) entry=fullpages30.py; side=A ;;
      fullp30) entry=fullpages30.py; side=P ;;
      livea30) entry=livepages30.py; side=A ;;
      livep30) entry=livepages30.py; side=P ;;
      stridea) entry=stride29.py; side=A ;;
      stridep|stridep2) entry=stride29.py; side=P ;;
      kvnative) entry=pages29.py; side=A ;;
      kvpack) entry=pages29.py; side=P ;;
      pack) entry=split29.py; side=P ;;
      combo|rollback30) entry=split29.py; side=C ;;
      both) entry=split29.py; side=Z ;;
      nativefocus) entry=focus29.py; side=A ;;
      packfocus) entry=focus29.py; side=P ;;
      combofocus) entry=focus29.py; side=C ;;
      bothfocus) entry=focus29.py; side=Z ;;
      clear|confirm) entry=clear29.py; side=Z ;;
      private) entry=isolate29.py; side=Z ;;
      privatep) entry=isolate29.py; side=P ;;
      gatecheck) entry=gatecheck29.py; side=P ;;
      overlap) entry=overlap29.py; side=Z ;;
      *) echo "Unknown stage" >&2;exit 1 ;;
    esac
    tag=tw29-$phase
    stages=("$r"/"$tag".*)
    [[ ${#stages[@]} == 1 && -d ${stages[0]} ]]
    owner=${stages[0]}
    list="$PWD/$(basename "$owner").evidence"
    (cd "$owner";grep -qx 0 exit_code;sha256sum --quiet -c SHA256SUMS
     sha256sum --quiet -c "$list";find . -type f -print0 |LC_ALL=C sort -z|xargs -0 sha256sum|cmp - "$list")
    if [[ $phase = s37 ]];then
        sha256sum --quiet -c - <<'HASH'
12cd71047b23623b2402096cd1b462f05cbfe398c656d9849666167fe8318914  span37.py
d4e37573a5dc588bfaa16c9ab2d2ef29c5f6435c0793623829b3fff701387465  pack33.py
789d5800618ab756c385071e702cd3b35c29a7d213c7bff04325f76c8f8bde19  select37.py
HASH
    fi
    if [[ $phase = guard37 ]];then
        sha256sum --quiet -c - <<'HASH'
5b13ba333e8dc8a5453bc5557785850a2b62b491cfb2aee63006506a3379c9a0  liveguard37.py
219037bc4ef32b0d68bd6c5395b59a8919bfb3034d81e3e994494e0770c3117f  fia37.py
HASH
    fi
    if [[ $phase = range37 || $phase = chain37 || $phase = held37 ]];then
        sha256sum --quiet -c - <<'HASH'
6659f3f3383e79f4f0887470737a186bc65b054f2ad8ff26bf115567e6e41c05  seed.sha256
789d5800618ab756c385071e702cd3b35c29a7d213c7bff04325f76c8f8bde19  select37.py
07ee6f9b8ab780df5e83dfefc4ea3b4333a96ad74403d34c099b442c7b03967b  select37_owner.sh
HASH
        sha256sum --quiet -c seed.sha256
        grep -qx 0 "$tag-audit-exit"
        python3 -B "$entry" "$mode" "$C" "${screen[@]}" | cmp - "$tag-plan.json"
        python3 -B "$entry" "$mode" "$C" "$owner/results" "${screen[@]}" --pin "$pin" | cmp - "$tag-audit.json"
        sha256sum "$tag-plan.json" "$tag-audit.json" "$list"
        continue
    fi
    if [[ $phase = c36 || $phase = z36 ]];then
        sha256sum --quiet -c - <<'HASH'
6c62c60e19cd3f3b74639feacb0a1a9fcfa071639bd0c72638b748c49128c65c  span36.py
be06b057159df73f4ff559de03f610f59050524e3a752a1357c3c01ddfe8df03  long28.py
7f496af39c41b085245151db945e94fa4231622b388bb97672d9556858465330  span32.py
56823471dae421e235adfb3adf9c84a48084d693e0c8bc8b8044ecea486ebc50  overlap29.py
HASH
    fi
    if [[ $phase = r36 ]];then
        sha256sum --quiet -c - <<'HASH'
e04316695c4542381bee654400709e9856752d0f2d0e9b437761f861788413de  replay36.py
3cd13aa63d515cb9c7b09f442726f1694aae07535c51585046e3f9356c061e67  replay36_owner.sh
40e297e8421fb70b46bffca5a0776e0485c82afcba9fee4e2da667c3fb46d544  record36.py
fd444f65a44158802710de77902d96790cc6fd1d586cfb2d579d767003c67416  prefix36.py
7aec73f75495edcfccb8b5d4ba7d8a7e036608afa94b06769e8e020bb81ddd2a  real36b-private.json
HASH
        python3 -B record36.py "$D" |cmp - "$C"
        python3 -B - "$owner/results" <<'PY'
import json
from pathlib import Path
import sys
for i in range(4):
    p=Path(sys.argv[1])/f"rank-{i}.jsonl"
    with p.open() as f:
        head=json.loads(next(f))
    if head["stack"]!=["0.30.0+empty","0.30.0"] or head["torch_npu"]!="2.10.0.post7":
        raise RuntimeError("runtime version mismatch")
PY
        python3 -B "$entry" "$C" |cmp - "$tag-plan.json"
        verify_36() {
            local rc=0
            python3 -B "$entry" "$C" "$owner/results" --pin "$pin" || rc=$?
            [[ $rc = 0 || $rc = 2 ]] && grep -qx "$rc" "$tag-audit-exit"
        }
        verify_36 |cmp - "$tag-audit.json"
        sha256sum "$tag-plan.json" "$tag-audit.json" "$list"
        continue
    fi
    if [[ $phase = cyclec35 ]];then
        # The original owner finished. The first audit re-adapted a one-shot transport.
        # Retain that exit and compare the offline recovery to its own sealed bytes.
        sha256sum --quiet -c - <<'HASH'
667b99be6d2ff5e56d5d83f097e35c4b9eeaf2bf0ab3b472f731497c9555681b  cycle35.py
7e8b6790f95990ba9e3eca601645be00fc6814089b5caee058664110e04a541e  q64free27.py
7171ce66de2e37a1303f50676ef51564be490fd6f176144ecbf54510452095ef  cycle32.py
56823471dae421e235adfb3adf9c84a48084d693e0c8bc8b8044ecea486ebc50  overlap29.py
2a7d7e852666eb57c5f0667a2ba02daf41ad91effc35c7db50ed1d29ed035548  tw29-cyclec35-plan.json
3f361b13274964769438df8815426849413114670bb6813a0b214c8fdd4e0453  recover35.py
e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855  tw29-cyclec35-audit.json
4355a46b19d348dc2f57c046f8ef63d4538ebb936000f3c9ee954a27460dd865  tw29-cyclec35-audit-exit
c33b08ad96fa1e669d68e904556e0855ea57f17af1e2d74ae7e58658bdd4fefa  tw29-cyclec35-recovered.json
53c234e5e8472b6ac51c1ae1cab3fe06fad053beb8ebfd8977b010655bfdd3c3  tw29-cyclec35-recovered-exit
HASH
        grep -qx 1 "$tag-audit-exit"
        test ! -s "$tag-audit.json"
        python3 -B "$PWD/$entry" plan "$side" --helpers "$D/pressure02" |cmp - "$tag-plan.json"
        verify_recovered() {
            local rc=0
            python3 -B "$PWD/recover35.py" "$D" || rc=$?
            [[ $rc = 0 || $rc = 2 ]] && grep -qx "$rc" "$tag-recovered-exit"
        }
        verify_recovered |cmp - "$tag-recovered.json"
        sha256sum "$tag-plan.json" "$tag-audit.json" "$tag-recovered.json" "$list"
        continue
    fi
    if [[ $phase = rs34 || $phase = reduce34 || $phase = exchange34 || $phase = cost34 ]];then
        if [[ $phase = cost34 ]];then
            sha256sum --quiet -c - <<'HASH'
0f283f2fe8cb955de87ea5415faac1d09131cedd310fb9383f7828d2e5189dd3  cost34.py
d6839f9ee730dc486c11efe8a9f846a43d618e7a4dbdd5afc96606b87a576a23  cost34_owner.sh
HASH
        elif [[ $phase = exchange34 ]];then
            sha256sum --quiet -c - <<'HASH'
ff90e9ea3b76ff44b39d958d4875eb25efdb3e00ebebde9eecc4c40e6a3d0e49  exchange34.py
a07bd8dab945907babca3ce1c97088a2201a1ec052b45a7e782fa0bbc4a383c2  exchange34_owner.sh
HASH
        elif [[ $phase = rs34 ]];then
            sha256sum --quiet -c - <<'HASH'
358eccd522dfe6d9c27a12a03c09059012bbff7f3f017569abb8402fed8038e9  rs34.py
c0308fcc2fd17feb5f37f09d7192b2d9c62d075809f22e2b7cedc74aa3d5d2f5  rs34_owner.sh
HASH
        else
            sha256sum --quiet -c - <<'HASH'
198c9639f7bd37c132d65f723f731d2bcfa56eb9633c8b63de0cb9c06d6b1086  reduce34.py
94e9baa138f8e56226dc59e37cdccb6f4f031efc02f9cdb44ece5795f62baa1b  reduce34_owner.sh
2ee077a069d2586ee656181cd11db866e8e5ae2388c3e032d813602576648ce0  record34.py
04663a4a2bb19325a8d7b35b91cb0cd9d4683d1a45abe46fe588171e395dbf7a  reconstruct34.py
HASH
            python3 -B record34.py "$D"|cmp - "$C"
            python3 -B - "$owner/results" <<'PY'
import json
from pathlib import Path
import sys
for i in range(4):
    p=Path(sys.argv[1])/f"rank-{i}.jsonl"
    with p.open() as f:
        head=json.loads(next(f))
    if head["stack"]!=["0.30.0+empty","0.30.0"] or head["torch_npu"]!="2.10.0.post7":
        raise RuntimeError("runtime version mismatch")
PY
        fi
        python3 -B "$entry" "$C"|cmp - "$tag-plan.json"
        verify_34() {
            local rc=0
            python3 -B "$entry" "$C" "$owner/results" --pin "$pin" || rc=$?
            [[ $rc = 0 || $rc = 2 ]] && grep -qx "$rc" "$tag-audit-exit"
        }
        verify_34 |cmp - "$tag-audit.json"
        sha256sum "$tag-plan.json" "$tag-audit.json" "$list"
        continue
    fi
    if [[ $phase = range33 ]];then
        echo '6659f3f3383e79f4f0887470737a186bc65b054f2ad8ff26bf115567e6e41c05  seed.sha256' |sha256sum --quiet -c -
        sha256sum --quiet -c seed.sha256
        sha256sum --quiet -c - <<'HASH'
585192e561c2913b44ea456b52c256f18934571ca27f823cb0fe80369c7cacad  range33.py
27e487c834838579871e333a2e66f3b68ea681fd53aa02adf594ddf0dc577f21  range33_owner.sh
98a630befde5b2a4e5090367eeb0b067d1606720eae3e4c1ae5e0937f2be3044  test_range33.py
HASH
        python3 -B range33.py "$C"|cmp - "$tag-plan.json"
        verify_range() {
            local rc=0
            python3 -B range33.py "$C" "$owner/results" --pin "$pin" || rc=$?
            [[ $rc = 0 || $rc = 2 ]] && grep -qx "$rc" "$tag-audit-exit"
        }
        verify_range |cmp - "$tag-audit.json"
        sha256sum "$tag-plan.json" "$tag-audit.json" "$list"
        continue
    fi
    if [[ $phase = chain32 || $phase = held33 ]];then
        echo '6659f3f3383e79f4f0887470737a186bc65b054f2ad8ff26bf115567e6e41c05  seed.sha256' |sha256sum --quiet -c -
        sha256sum --quiet -c seed.sha256
        sha256sum --quiet -c - <<'HASH'
c8ba333f12383807ed4500c1d7a700e4dbc27f40f8bab023b9b61b260926d8a2  chain32.py
57bf50a6891f3c3f5c12e839c7bb6681bb0dc55d2f9bcf1e9a58c193395a652b  test_chain32.py
228a8bd51a07472ff404644ab6471c449e83645df810acffbf86ea9733a1495d  chain32_owner.sh
HASH
        grep -qx 0 "$tag-audit-exit"
        python3 -B chain32.py "$C" --base g --layout gdqo "${screen[@]}"|cmp - "$tag-plan.json"
        python3 -B chain32.py "$C" "$owner/results" --base g --layout gdqo "${screen[@]}" --pin "$pin"|cmp - "$tag-audit.json"
        sha256sum "$tag-plan.json" "$tag-audit.json" "$list"
        continue
    fi
    if [[ $phase = npass ]];then
        python3 -B npass29.py --check-owner >/dev/null
        python3 -B npass29.py "$C"|cmp - "$tag-plan.json"
        python3 -B npass29.py "$C" "$owner/results" --pin "$pin"|cmp - "$tag-audit.json"
        sha256sum "$tag-plan.json" "$tag-audit.json" "$list"
        continue
    fi
    python3 -B "$PWD/$entry" plan "$side" --helpers "$D/pressure02" |cmp - "$tag-plan.json"
    code=$(cat "$tag-audit-exit")
    [[ $code = 0 || $code = 2 ]]
    verify() {
        local rc=0
        python3 -B "$PWD/$entry" audit "$side" --helpers "$D/pressure02" --owner "$owner" || rc=$?
        [[ $rc = "$code" ]]
    }
    verify |cmp - "$tag-audit.json"
    sha256sum "$tag-plan.json" "$tag-audit.json" "$list"
done
