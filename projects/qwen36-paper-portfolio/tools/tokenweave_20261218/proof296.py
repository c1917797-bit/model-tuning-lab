"""Cross-read frozen ordinal 14667..15050 and S291. Offline, no timing credit."""
from pathlib import Path
import json
import sys
import review292 as v
from q64_audit import digest, read, check

A32 = "tw180-q32-116a.bdKggqIJ"
B32 = "tw180-q32-116b.FzjNN88w"
A64 = v.NATIVE
B64 = "tw264-q64-116-i8cvvndz.zsfUiExF"
E = "e2e-48h-20261226T102424Z.2xVT5rEr"
J291 = "tw202-pairs.state291.6q39HQtL"
J295 = "tw295-path.TiRdxhRn"


def sealed(path, sha):
    check(digest(path) == sha, "unexpected artifact")
    return read(path)


def observer(root):
    d = root.parent/E/J291
    record = sealed(d/"terminal.json","f724cc2ec4d66f78398bdd94daa0f959a2f6848c3c61cd1988a6da4c08095eed")
    a,b = [sealed(d/(name+".json"), record["arms"][name]) for name in ("state291-a","state291-b")]
    pair = sealed(d/"result.json",record["result"])
    check(a["projection"] is None and b["projection"]["direct_calls"] == 54144 and
          b["projection"]["mixed_events"] == 294 and b["projection"]["resident"] == 692 and
          a["observed"]["transport"]["layout_sha256"] == b["observed"]["transport"]["layout_sha256"]
          and a["pool"] == b["pool"] == 924, "activation or layouts")
    target = pair["target"]
    check(pair["observed_exact"] and pair["bound_response"] and not pair["accepted"] and
          target["arms"]["Aobs"] == target["arms"]["Bobs"] and target["first_difference"] is None and
          target["committed"] == 34*512 and target["measured"] == 32*512 and
          not target["full_model_state"] and not target["draft_model_state"] and not target["free_schedule"],
          "comparison")
    return dict(result=pair, seal=record, owners=[a["owner"],b["owner"]], trees=[a["tree"],b["tree"]],
                layout=a["observed"]["transport"]["layout_sha256"], projection=b["projection"])


def six(root):
    d = root/J295
    small = sealed(d/"audit.json","0bba878b134f4b7b7024d168177a6ee96dfa58b392d211ec263d5eb2b01508f3")
    end = sealed(d/"terminal.json","7f75ab387e78815d02226f993f22920c3030a3ffe110e840efecdbc197b35757")
    large = sealed(root/"tw294-review.cv8MQZxI/output.json",
                   "d954aca92c5372dc1637a06b7a8b76d40e169d419d3cd5bb989718bce06cd956")
    check(small["decision"] == end["decision"] and small["decision"]["witness"] and
          large["output_exact"] and not large["phase_complete"] and large["hot"][0]["event"] is None and
          small["phases"][0]["active"] is False, "cold event")
    check([x["step"] for x in small["phases"]] == [x["step"] for x in large["hot"]] and
          [x["active"] for x in small["phases"][1:]] == [x["event"]["active"] for x in large["hot"][1:]],
          "tagged arms")
    summary = {}
    base = None
    for k, control, plain, arm in [(32,A32,B32,small), (64,A64,B64,large)]:
        frames, native, native_position = v.rows(root/control/"native")
        old, before, position = v.rows(root/plain/"candidate")
        new, candidate, actual = v.rows(root/arm["owner"]/"candidate")
        if base is None:
            base = frames, native
        check(base == (frames,native) and frames == new and native == candidate, "cross profile")
        check([x["request"] for x in frames] == [x["request"] for x in old], "old requests")
        changed = sorted(i for i in native if native[i] != before[i])
        check(14719 in changed and len(changed) == 28 and len(native) == 384 and
              sum(len(e[0]) for e in candidate.values()) == 148870 and
              actual == native_position, "cohort")
        summary[k] = dict(owners=[control,plain,arm["owner"]], recovered=len(changed), new_differences=0,
                          requests=len(native), output_tokens=148870,
                          lengths=[len(x[14719][0]) for x in (native,before,candidate)],
                          prefill=[[j[0] for j in z["prefill"]] for z in (native_position,position,actual)],
                          first_max=actual["focus"][-1], projection=arm["proof"],
                          correct=small["correct"] if k==32 else large["trial"]["correct"])
    return dict(profiles=summary, same_inputs_and_outputs=True, distinct_items=384,
                same_coverage_except_cold=True, trace_complete_64=False,
                trace32=small["hashes"], phase32=small["phases"], receipt32=small["manifest"])


if __name__ == "__main__":
    l = Path(sys.argv[1])
    print(json.dumps(dict(state=observer(l), shard=six(l), formal=False, accepted=False,
                          lossless=False), sort_keys=True, allow_nan=False))
