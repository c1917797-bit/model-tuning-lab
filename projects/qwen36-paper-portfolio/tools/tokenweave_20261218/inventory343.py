"""Find existing complete native services in the current E2E window with the same input and first-token order."""
import json
from pathlib import Path
import sys
import order174 as o
from q64_audit import check, digest, read

PIN = "760ab6d2c6c05f808c7727e4d04c8e0459516cdc345c49514359f0b56c2132bc"


def inventory(e):
    data = e/"tw342-read.xfoqjiZV/receipt.json"
    check(digest(data) == PIN, "source")
    b = read(data)
    valid = {}
    out = {}
    for key, rec in b["profiles"].items():
        k = int(key)
        packet = o.packets(e/rec["owner"]/"candidate", k, rec["client"])
        refs = {item:v["request"] for item,v in packet["rows"].items()}
        valid[k] = (refs, packet)
        out[key] = dict(services=0, same_order=[], same_order_and_frames=[], order_overlap_max=0)
    entries = sorted(e.glob("tw-*/native/client/CLIENT_RESULT.json"))
    other = []
    for path in entries:
        root = path.parents[1]
        q = path.parent/o.fc.KEYS[0]/"request.json"
        if not q.is_file():
            other.append(root.parent.name)
            continue
        owners = [k for k,(refs,_) in valid.items() if digest(q)==refs[o.fc.KEYS[0]]]
        if len(owners)!=1:
            other.append(root.parent.name)
            continue
        k, = owners
        refs, source = valid[k]
        stats = out[str(k)]
        try:
            actual = o.packets(root,k,digest(path))
        except (ValueError, KeyError, OSError, AssertionError, IndexError):
            other.append(root.parent.name)
            continue
        if refs!={item:v["request"] for item,v in actual["rows"].items()}:
            other.append(root.parent.name)
            continue
        stats["services"] += 1
        stats["order_overlap_max"] = max(stats["order_overlap_max"],
            sum(u==v for u,v in zip(source["order"],actual["order"],strict=True)))
        if source["order"]==actual["order"]:
            stats["same_order"].append(root.parent.name)
            if source["frames"]==actual["frames"]:
                stats["same_order_and_frames"].append(root.parent.name)
    return dict(checked=len(entries),other_or_unresolved=other,deployments=out,source=PIN,
                purpose="reuse screen only, input identity, observable order and frames")


if __name__=="__main__":
    print(json.dumps(inventory(Path(sys.argv[1])),sort_keys=True))
