"""Freeze the same submission check for the other profile, without changing BS."""
from pathlib import Path


def render(base):
    def edit(src,a,b,n=1):
        if src.count(a)!=n:
            raise ValueError(a)
        return src.replace(a,b)
    text=edit(base,'tw277-','tw278-',4)
    text=edit(text,"control277.py","control278.py")
    text=edit(text,"S277-stock-submission","S278-stock-submission")
    text=edit(text,"32,122","64,116",3)
    text=edit(text,"t,data,32,","t,data,64,",6)
    text=edit(text,"r.HOME[32]","r.HOME[64]",2)
    text=edit(text,"PREV,32)","PREV,64)")
    text=edit(text,"[32,32,26,1]","[32]*12+[1]")
    text=edit(text,"len(frames)==3","len(frames)==12")
    text=edit(text,"==90","==384",2)
    text=edit(text,"count=90","count=384")
    text=edit(text,'release.receipt264.workers(*args,mode="measure")','release.workers(*args)')
    compile(text,"control278.py","exec")
    return text


if __name__=="__main__":
    path=Path(__file__).resolve().parent
    with (path/"control278.py").open("x",encoding="utf-8",newline="\n") as f:
        f.write(render((path/"control277.py").read_text(encoding="utf-8")))
