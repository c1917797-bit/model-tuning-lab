"""Bind S333 full HTTP output to its own clocks and independent native observations."""
import json
from pathlib import Path
import sys
import subprocess as sp
from align192 import geometry
from audit334 import audit, digest, need
from proof310 import answers, read
from gap335 import COMPLETE

S309 = "6e0ab4c0384ac52ba001519ca1c6e01919dda3d514d1500da245e62e2c1f84a6"
VERSION = "85bcfa975168cb8b04dc86e623ba6b623ebff666eb4abefd179d68069c244df7"


def check(l):
    job = l/"tw333-trace.6kh0lA1N"
    need(read(job/"identity.json")==read(l/"tw333-claim.json"),"owner binding")
    proof = l/"tw334-review.l6ekjhmD"
    x = read(proof/"eval.json",COMPLETE)
    need((json.dumps(audit(job),sort_keys=True)+"\n").encode() == (proof/"eval.json").read_bytes(),
         "clock comparison")
    verdict = read(proof/"verdict.json","596eadae9cf89397d64a5adc0ff01ffae61261ab80a8ad1c593dac91884adfb0")
    result = read(job/"result122.json",verdict["receipt"])
    need(result["wheel"]==verdict["wheel"]==VERSION and x["owner"]==result["owner"]
         and result["reference"]==verdict["reference"] and
         x["original"]["different"]==result["versus_AB"][0]["different"], "response binding")
    owners = read(l/"tw309-pair.oaKISkkI/check.json",S309)["services"]
    profiles = {"rc4_diag":l/result["owner"]/"candidate"}
    for k in ("A","D","A1","A2","rc2"):
        d = owners[k]
        path = (l/"tw262-native.sb9ZtsYY"/("audit"+k+".json") if k in ("A","D") else
                l/"tw307-remaining.Kkn8k53Y/result122.json" if k=="rc2" else
                l/"tw263-place.zZBFow5v"/(k+".json"))
        need(read(path,d["audit"])["owner"]==d["owner"],"prior owner")
        profiles[k] = l/d["owner"]/("diagnostic" if k in ("A","D") else
                                    "candidate" if k=="rc2" else "native")
    original = read(l/"tw195-resume.4gXHL2fW/32/part-122/A.score.json")
    profiles["original"] = l/original["owner"]/"native"
    for label,folder in (("rc5","tw323-free.B9xN55cl"),("rc6","tw325-free.VjsycXkj")):
        old = read(l/"tw326-proof.Y8fmnBft/proof.json",
                   "ac09728d076617e4d0153b8d894f345aae3b05e2ca94a811ea29eea39849d1c6")
        owner = read(l/folder/"result122.json",old["observed"][label]["audit"])["owner"]
        profiles[label] = l/owner/"candidate"
    streams,shapes = {},{}
    for label,p in profiles.items():
        need(read(p.parent/"exit_code")==0,"prior exit")
        sp.run(["sha256sum","--quiet","-c","SHA256SUMS"],cwd=p.parent,check=True)
        frames = geometry(p)
        need([f["first"] for f in frames]==[15435,15467,15499],"packet binding")
        shapes[label]=frames
        streams[label]=[]
        for f,n in zip(frames,[32,32,26],strict=True):
            batch="batch-%05d"%f["first"]
            payload=read(profiles["original"]/batch/"REQUEST.json")
            seq=answers(p/batch,payload)
            need(len(seq)==n,"coverage")
            streams[label].append(seq)
    need(streams["original"]==streams["A"],"original reference")
    pairs={}
    for k,seq in streams.items():
        if k=="rc4_diag":
            continue
        same=[[u==v for u,v in zip(a,b,strict=True)] for a,b in
              zip(seq,streams["rc4_diag"],strict=True)]
        pairs[k]=dict(exact=[sum(z) for z in same],targets=[same[1][1],same[1][11]],
                      steps=[a==b for a,b in zip(shapes[k],shapes["rc4_diag"],strict=True)])
    return dict(pairs=pairs,formal=False,lossless=False,diagnostic_only=True)


if __name__=="__main__":
    print(json.dumps(check(Path(sys.argv[1])),sort_keys=True))
