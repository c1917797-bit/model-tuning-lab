"""Read the independent native outputs for the six preselected reverse controls."""
from pathlib import Path
import json
import sys
import subprocess as sp
from cross213 import OLD, FINAL, check, digest, manifest, rows, diff, read

PIN="6c0d0b64da76ef87233c0db168fb918ad188b77ba3c7910fb47d9c917594dc44"
CTRL="tw232-native.xxe9qqZw"
INDEX=("64-17","32-14","32-116","64-116","32-17","32-104")


def compare(a,b,c,proof,selected):
    changed=sorted(diff(a,b))
    deviations=sorted(diff(b,c))
    check(len(c)==384 and len(changed)==len(set(changed)) and
          changed==proof["changed"] and not deviations and not proof["differences"] and
          proof["reproduced"]==changed and proof["exact"]==384 and proof["full_steps"] and
          set(selected)<=set(changed),"unresolved difference")
    return dict(changed=len(changed),exact=len(c),output_tokens=sum(len(t[0]) for t in c.values()))


def inspect(l,report,n):
    check(0<n<=len(INDEX) and digest(report)==FINAL,"report")
    job=l/CTRL
    check(digest(job/"launch.sha256")==PIN and read(job/"identity.json")==read(l/"tw232-claim.json")
          and read(job/"identity.json")["launch"]==PIN,"claim")
    sp.run(["sha256sum","--quiet","-c","launch.sha256"],cwd=job,check=True)
    records=[]
    for role in INDEX[:n]:
        retry=role=="32-104"
        folder=l/"tw233-native.E8GemChJ" if retry else job
        pin="c481d67dfdc5db4f449b23ffd9d337edc38dbaf7806559732e14d424546efdaa" if retry else PIN
        if retry:
            check(read(job/"failure.json")=={"error":"terminal"} and
                  digest(folder/"launch.sha256")==pin and read(folder/"identity.json")==read(l/"tw233-claim.json")
                  and read(folder/"identity.json")["launch"]==pin,"recovery")
            sp.run(["sha256sum","--quiet","-c","launch.sha256"],cwd=folder,check=True)
        path=folder/f"audit{role}.json"
        proof=read(path)
        k,stage=map(int,role.split("-"))
        key=str(k)
        final=read(report)["profiles"][key]
        pair=final["receipts"][final["indices"].index(stage)]
        part=l/("tw200-fill.Sf0MITCl" if stage<20 else "tw195-resume.4gXHL2fW")/key/f"part-{stage:03d}"
        left,right=[read(part/(arm+".score.json"))["owner"] for arm in "AB"]
        check(pair==proof["original"]==manifest(part,[left,right]) and proof["role"]==role and
              proof["launch"]==pin and not proof["lossless"] and not proof["formal"],"pin")
        owner=l/proof["owner"]
        check(owner.parent==l and owner.name.startswith("tw233-32-104-e8gemchj." if retry else "tw232-"+role+"-xxe9qqzw.") and
              digest(owner/"SHA256SUMS")==proof["manifest"] and read(owner/"exit_code")==0,"owner")
        sp.run(["sha256sum","--quiet","-c","SHA256SUMS"],cwd=owner,check=True)
        a0=(l.parent/OLD if stage<20 else l)/left/"native"
        b0=l/right/"candidate"
        c0=owner/"diagnostic"
        check("q38_weave" not in read(c0/"ENTRY_PLAN.json")["plugin_env"]["VLLM_PLUGINS"]
              and proof["cache"]=={32:632320,64:709817}[k],"native")
        fa,a=rows(a0)
        fb,b=rows(b0)
        fc,c=rows(c0)
        check(len(fc)==12 and fc==fb and [(x["first"],x["request"]) for x in fa]==[
            (x["first"],x["request"]) for x in fc],"steps or inputs")
        frozen=sorted(set(a).intersection(final["frozen"]["lost"]))
        aux=sorted(set(a).intersection(final["diagnostic_ordinals"]["explicit_loss"]))
        counts=compare(a,b,c,proof,frozen+aux)
        records.append(dict(role=role,owner=owner.name,sha256=digest(path),
                            frozen=frozen,explicit_loss=aux,**counts))
    check(len({x["owner"] for x in records})==n,"duplicate")
    if n==len(INDEX):
        check(read(folder/"terminal.json")==dict(lossless=False,formal=False)
              and not (folder/"failure.json").exists(),"closure")
    return dict(verified=records,formal=False,lossless=False,accepted=False)


if __name__=="__main__":
    print(json.dumps(inspect(Path(sys.argv[1]),Path(sys.argv[2]),int(sys.argv[3])),sort_keys=True))
