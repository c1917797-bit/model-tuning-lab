"""On yyp only. Compare exact prompt bodies across BS32 waves and C1.

Keep the six original scored items and all shared GSM8K backgrounds separate.
No selection by model output, alignment by label or score replacement.
"""
from pathlib import Path
from contextlib import nullcontext
from itertools import combinations
import json
import sys
import subprocess
from hashlib import sha256

WAVES=("57","136","137")
KEYS=(0,1,1319,1320,1483,1484)


def need(ok,msg):
    if not ok:
        raise ValueError(msg)


def first(x,y):
    return next((j for j,(a,b) in enumerate(zip(x,y),1) if a!=b),
                min(len(x),len(y))+1 if len(x)!=len(y) else None)


def wave_rows(d,phase):
    import smoke57 as s
    s.pin(Path(s.__file__),"50a6c565d44feb776ce3123bc3f62a66cfd56d957b4809ba647732edf77e38fe")
    import score57
    s.pin(Path(score57.__file__),"20ff261b678e30649b496eeb7b8f8b622d50b307173c815f7e18b2ac8934adb5")
    if phase=="137":
        root=d/"tw137-graded.GZF9QuS7"
        s.pin(root/"score137.py","16b944acce0d3bf8a96c4984eb9057fa367ac0d9918abf21e65618a56a639ff6")
        s.pin(root/"quality137.py","bb5e4838ca477d631a24d08f334286c6e6538d60528e9878dbe16c5dbceac8cd")
        sys.path.insert(0,str(root))
        import score137 as reader
    elif phase=="136":
        import score136 as reader
        s.pin(Path(reader.__file__),"4f3ef19190bdb083ed5bf62a560d660f46ec59bb3e4f082a3d8460b74283d56b")
    else:
        need(phase=="57","phase")
    base=phase=="57"
    t=s.setup(d) if base else reader.q.setup(d)
    sides={}
    with (nullcontext() if base else reader.q.wave(t)):
        for arm in ("A","B"):
            check=score57.checked_owner if base else reader.checked
            owner,plan,stats,rows=check(d,t,arm)
            need(stats["peak_client_inflight"]==32 and len(rows)==32,"C32")
            items={}
            for (i,body),response in zip(t.batch[0],rows,strict=True):
                if not i["score_frozen_smoke"] and not (base and i["task"]=="GSM8K"):
                    continue
                s.check_body(i,body)
                ids,_,eos=t.wire.planner.S.completion(response["record"],i["task"],
                    {"id":i["id"],"prompt_token_ids":body["prompt"]},body["model"])
                key=str(i["ordinal"])
                need(key not in items and eos["finish_reason"]=="stop" and ids,"case")
                items[key]=dict(body=t.wire.C.digest(body),ids=ids,task=i["task"])
            need(len(items)==(14 if base else 6),"C32 coverage")
            sides[arm]=dict(owner=owner.name,env=plan["base_env_sha"],items=items)
    return sides


def serial_rows(d,n):
    import cohort144 as c
    c.pin(Path(c.__file__),"90a5851780c01991050598a39738effe11b660c0c51626bfaba950beaf96c340")
    y=d/c.QUEUE
    c.pin(y/"launch.sha256",c.LAUNCH)
    subprocess.run(["sha256sum","--quiet","-c","launch.sha256"],cwd=y,check=True)
    records=c.grade.read_catalog(y)
    bundle=c.series.catalog_for(d)
    selected={str(x) for x in KEYS[:2]}|{str(k) for k in (84,248,413,578,742,907,1072,1236) if k<min(n*128,1319)}
    need(1<=n<=11,"GSM8K boundary")
    seq={}
    for i in range(n):
        folder=y/f"part-{i:03d}" if i else d/"tw141-score.rfc2A5aT/grades"
        c.verify_files(folder,None if i else "116c59b3539b93cd85110a90cf9859c85de1f4dcb81130d3aa0a9e4a7e122b06")
        _,data=c.series.selected(bundle,i)
        _,_,w,_,_,spec,items=data[:7]
        arms=[]
        for arm in ("A","B"):
            scored,ref=c.verify_arm(d,y,folder,i,arm,bundle,records[i])
            arms.append(scored)
        need(c.grade.compare(*arms,i,spec)==c.read(folder/"compare.json"),"pair")
        for (row,body,_),a,b in zip(items,arms[0]["scored"],arms[1]["scored"],strict=True):
            key=str(row["ordinal"])
            if key in selected:
                need(key not in seq and a["ids"]==b["ids"] and row["task"]=="GSM8K","C1 identity")
                seq[key]=dict(body=w.C.digest(body),digest=a["ids"])
    need(set(seq)==selected,"C1 overlap")
    return seq


def alternate_prefix(a,b,others):
    """Only count identical prefixes through the unequal token, never suffix matches."""
    pos=first(a,b)
    if pos is None:
        return None
    if pos>min(len(a),len(b)):
        return dict(length_only=True,native_prefix={})
    same={label:first(b,tokens) for label,tokens in others.items()
          if len(tokens)>=pos and b[:pos]==tokens[:pos]}
    return dict(length_only=False,native_prefix=same)


def compare(waves,serial):
    owners=[waves[w][s]["owner"] for w in WAVES for s in ("A","B")]
    envs={waves[w][s]["env"] for w in WAVES for s in ("A","B")}
    need(len(set(owners))==6 and len(envs)==1,"owners or environment")
    def item(w,arm,k): return waves[w][arm]["items"][str(k)]
    cases=[]
    for k in KEYS:
        items=[item(w,s,k) for w in WAVES for s in ("A","B")]
        need(len({(v["body"],v["task"]) for v in items})==1,"different task or request")
        def seq(w,s): return item(w,s,k)["ids"]
        ab={w:first(seq(w,"A"),seq(w,"B")) for w in WAVES}
        aa={p+"_"+q:first(seq(p,"A"),seq(q,"A")) for p,q in combinations(WAVES,2)}
        same={w:[p for p in WAVES if p!=w and seq(p,"A")==seq(w,"B")] for w in WAVES if ab[w]}
        positions={w:alternate_prefix(seq(w,"A"),seq(w,"B"),{p:seq(p,"A") for p in WAVES if p!=w})
                   for w in WAVES if ab[w]}
        cases.append(dict(ordinal=k,within_wave_first=ab,native_first=aa,other_native_exact=same,
                          other_native_through_first=positions))
    cross={}
    for k,v in serial.items():
        matches={}
        for w in WAVES if int(k) in KEYS else ("57",):
            for arm in ("A","B"):
                obj=item(w,arm,k)
                need(obj["body"]==v["body"] and obj["task"]=="GSM8K","C1 prompt mismatch")
                matches[w+arm]=sha256(json.dumps(obj["ids"],separators=(",",":")).encode()).hexdigest()==v["digest"]
        cross[k]=matches
    return dict(cases=cases,serial_matches=cross,owners=owners,causal=False,formal=False,lossless=False,
                background_first={k:first(item("57","A",k)["ids"],item("57","B",k)["ids"])
                                  for k in cross if int(k) not in KEYS})


def main():
    d=Path(sys.argv[1]).resolve(strict=True)
    n=int(sys.argv[2])
    from concurrent.futures import ProcessPoolExecutor
    waves={}
    for w in WAVES:
        # The input transport is initialized once per interpreter.
        with ProcessPoolExecutor(max_workers=1) as pool:
            waves[w]=pool.submit(wave_rows,d,w).result(timeout=150)
    return compare(waves,serial_rows(d,n))


if __name__=="__main__":
    print(json.dumps(main(),sort_keys=True,allow_nan=False))
