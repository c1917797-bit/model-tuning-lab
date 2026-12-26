"""Cross-check independent free responses for one immutable probe. No timing qualification."""
import json
from pathlib import Path
import sys
import order174 as o
from positions176 import changes
from q64_audit import check,read,closed,digest
import probe199 as probe
import score157


def trace(archive,job,k,pin):
    check(k in probe.PRIOR and digest(job/f"audit{k}.json")==pin,"audit")
    stat=read(job/f"audit{k}.json")
    owner=job.parent/stat["owner"]
    check(owner.parent==job.parent and owner.resolve(strict=True)==owner
          and stat["wheel"]==probe.base.WHEEL and stat["profile"]==k and not stat["formal"]
          and stat["diagnostic_only"] and digest(owner/"SHA256SUMS")==stat["manifest"]
          and probe.runner.tree(owner/"candidate")==stat["tree"],"candidate")
    closed(owner)
    t=score157.context(archive,k)
    a,_=score157.historical(t,"A")
    check(a==stat["A"],"original A")
    x=o.packets(archive.parent/a["owner"]/"native",k,a["client_sha256"])
    y=o.packets(owner/"candidate",k,stat["B"]["client_sha256"])
    vs=changes(x,y)
    check(vs["matched"]==stat["measured_exact"] and
          [dict(key=v["key"],first_difference=v["position"]) for v in vs["changes"]]==stat["first_differences"],
          "transport")
    home=archive.parent.parent/probe.OLD
    b,c,h,j=probe.PRIOR[k]
    prev,old=probe.response179.verified(home/b,k,h)
    z=o.packets(prev/"candidate",k,old["client"])
    prior=o.compare(x,z)
    check(prior["matched"]==old["vs_native"]["measured_exact"],"previous")
    prior_keys={v["key"] for v in prior["different"]}
    current={v["key"] for v in vs["changes"]}
    return dict(versus_original=vs,verify_vs_measure=o.compare(z,y),
                repeated=sorted(prior_keys & current),only_verify=sorted(prior_keys-current),
                only_measure=sorted(current-prior_keys),rank_matches=o.compare(x,y)["same_http_rank"],
                actual_worker_order=False,formal=False)


if __name__=="__main__":
    d,z,k,pin=sys.argv[1:]
    print(json.dumps(trace(Path(d),Path(z),int(k),pin),sort_keys=True,allow_nan=False))
