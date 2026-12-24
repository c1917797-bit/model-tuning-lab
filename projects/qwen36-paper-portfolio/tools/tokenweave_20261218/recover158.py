"""Resume the single unsubmitted Q32 GSM8K B arm after both old controllers retired."""
from pathlib import Path
from hashlib import sha256
import sys, time, os, subprocess as sp
HOME=Path(__file__).resolve().parent
W=HOME.parent/"tw151-q32.5V4GBBzv"
Y=HOME.parent/"tw142-queue.utN3uESI"
sys.path.insert(0,str(W))
import queue151 as s
from queue151 import q, f, need, pin
Q="e9257e668e707d2adb096bb4669372d0c06c8d8587e93dc52a19b3a60c6bc16d"
P="6d0f15b785a5ad8f209ae2ede0b087a5593ec4f3ca7d195583a138c3cc50b1a1"

def retired():
    for path,code,pid,ticks,failed in [
        (W,Q,2451432,709500496,"6c3553c5b42f9567a7889bf999ef0c90b28922914546a7e2dc79440b3c312577"),
        (Y,P,2414990,707452573,"b517879cbf7ad864a9276c12bbf213a24651e7be50b9b918492b677585f6d0c0")]:
        q.verify(path,code)
        pin(path/"failure.json",failed)
        need(q.read(path/"identity.json")==dict(pid=pid,ticks=ticks,launch=code)
             and not q.alive(pid,ticks),"old queue")
    need(W==Path.cwd()==q.HERE and q.left()>0,"window")

def main(code,start):
    retired()
    q.verify(HOME,code)
    i=5
    folder=W/"part-005"
    rec=s.preflight(Q)[i]
    pin(folder/"A.score.json","a57035e2d09dbc03a43684aaff91c93dc466a527aaf9c01effd6eb7fc01fec5d")
    a=q.read(folder/"A.score.json")
    need(rec==q.read(folder/"plan.json") and q.call([*s.PROGRAM,"plan",i])==rec["plan"],"plan")
    need(a["owner"]=="tw151-c005a.So2Esvy9" and a["correct"]==118 and
         q.read(q.R/a["owner"]/"exit_code")==0 and
         q.read(W/"part-004/compare.json")["non_regression"],"prior")
    tag=f.tag(5,"B")
    need(not list(q.R.glob(tag+".*")) and not list(folder.glob("B*")),"duplicate")
    ready=q.read(Y/"failure.json")["utc"]+q.HANDOFF
    seconds=rec["seconds"]
    q.log("ready",tag=tag,earliest=ready,seconds=seconds,remaining=q.left())
    if not start:
        return
    while q.wait_for_slot(tag,ready,seconds,1):
        retired()
        q.verify(HOME,code)
        need(q.call([*s.PROGRAM,"plan",i])==rec["plan"] and q.enough(q.left(),seconds,1),"budget")
        cmd=["python3","-B",str(q.ADMIT),"--config",str(q.R/"YYP_LEASE_CONFIG.json"),
             "--wait-seconds","90","tp4",tag,"--","timeout","-k","95s",
             str(seconds+170)+"s",*s.PROGRAM,"run",str(i),"B"]
        q.log("main",tag=tag)
        with (folder/"B.log").open("a") as sink:
            proc=sp.run(cmd,stdout=sink,stderr=sp.STDOUT)
        owners=list(q.R.glob(tag+".*"))
        if proc.returncode==75 and not owners:
            time.sleep(10)
            continue
        need(proc.returncode==0 and len(owners)==1,"MAIN terminal")
        q.log("released",owner=owners[0].name)
        retired()
        b=s.audit(owners[0],folder,i,"B")
        pair=f.compare(a,b,i,rec["plan"]["spec"])
        q.save(folder/"compare.json",pair)
        with (folder/"results.sha256").open("x") as dst:
            for p in sorted(folder.iterdir()):
                if p.name!="results.sha256":
                    dst.write(sha256(p.read_bytes()).hexdigest()+"  "+p.name+"\n")
        q.log("compared",result=pair)
        return "paired" if pair["non_regression"] else "regression"
    return "window"

if __name__=="__main__":
    action,code=sys.argv[1:]
    os.umask(0o077)
    if action=="preflight":
        main(code,False)
    else:
        need(action=="start","action")
        pid=os.getpid()
        ticks=int(Path("/proc/self/stat").read_text().rsplit(")",1)[1].split()[19])
        q.save(HOME/"identity.json",dict(pid=pid,ticks=ticks,launch=code))
        try:
            status=main(code,True)
        except BaseException as e:
            q.save(HOME/"failure.json",dict(error=type(e).__name__,utc=time.time()))
            raise
        q.save(HOME/"terminal.json",dict(reason=status,utc=time.time()))
        q.log("terminal",reason=status)
