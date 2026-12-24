"""Offline comparison of three pinned wheels at the two supported configurations.

No module from a wheel is imported. Compare compute definitions after resolving
known configuration flags. Registration timing and module loading are separate.
"""
import ast
from hashlib import sha256
import json
from pathlib import Path
import sys
import zipfile

PINS={
    "0.1-32":"116e451275a13d428d432ca9e2c525fcfaf3251c969cc64efb4655f58d0c89e1",
    "0.1-64":"6cd56206429ec025efa5e0bdcf72b7a0f867e283ed11c15d8e6a015ac1874cd9",
    "0.2.0":"044e89aa4dc2560a439ba56ce3a42407fe512e59d096008b9c1d5e8c37f1792f",
}


def need(ok,why):
    if not ok:
        raise ValueError(why)


def wheel(root,version):
    path=root/f"q38_weave-{version}-py3-none-any.whl"
    need(sha256(path.read_bytes()).hexdigest()==PINS[version],"unrecognized wheel")
    with zipfile.ZipFile(path) as z:
        names=[x for x in z.namelist() if x.endswith(".py")]
        data={Path(n).name:z.read(n) for n in names}
        need(len(names)==len(data)==(7 if version=="0.2.0" else 5),"module inventory")
        return data


def once(src,a,b):
    need(src.count(a)==1,"missing or ambiguous site "+str(a[:48]))
    return src.replace(a,b)


def live(src,extended):
    src=once(src,"stream,verify,extended):\n        self.extended=extended","stream,verify):")
    src=once(src,"stream,verify,extended)","stream,verify)")
    src=once(src,"def _install_stream(extended):","def register():")
    src=once(src,"from . import vtc22 as direct","import vtc22 as direct")
    src=once(src,", guarded=extended)",")")
    src=once(src,"        self.nd38=[] if verify and extended else None\n",
             "        self.nd38=[] if verify else None\n" if extended else "")
    advance="""            if self.extended and self.phase in ("reduce1","activation"):
                role="o" if self.phase=="reduce1" else "up"
                self.native=op(x,_nd38(self,args[1],role),*args[2:],**kw)
            else:
                self.native=op(x,*args[1:],**kw)"""
    src=once(src,advance,advance.replace("self.extended and ","") if extended else
             "            self.native=op(x,*args[1:],**kw)")
    src=once(src,"""            reference_args=(_nd38(self,w,"q"),*args[2:]) if self.extended else args[1:]
            self.compare(self.q,op(self.native,*reference_args,**kw))""",
             '            self.compare(self.q,op(self.native,_nd38(self,w,"q"),*args[2:],**kw))'
             if extended else '            self.compare(self.q,op(self.native,*args[1:],**kw))')
    coverage="""            if self.verify and self.extended:
                expected=[(i,r) for i in range(63) for r in ("o","up","q")
                          if r!="q" or (i+1)%4!=3]
                check(len(expected)==173 and self.nd38==expected,"independent ND coverage")
"""
    return once(src,coverage,coverage.replace(" and self.extended","") if extended else "")


def vtc(src,extended):
    guard="""        if guarded and tuple(shape) not in _VTC22_FULL48:
            reject[key] = "unverified_shape"
            continue
"""
    src=once(src,guard,guard.replace("guarded and ","") if extended else "")
    need(src.count(", *, guarded)")==4 and src.count(", guarded=guarded)")==3 and
         src.count("(mode, root, guarded)")==2,"shape guard propagation")
    src=src.replace(", *, guarded)",")").replace(", guarded=guarded)",")")
    src=src.replace("(mode, root, guarded)","(mode, root)")
    return once(src,"def register(mode, root):","def register(mode=None, root=None):")


def definitions(src):
    nodes={}
    for f in ast.parse(src).body:
        if isinstance(f,(ast.FunctionDef,ast.ClassDef)):
            need(f.name not in nodes,"unexpected duplicate "+f.name)
            nodes[f.name]=ast.dump(f)
    return nodes


def assignment(src,name):
    node,=[f for f in ast.parse(src).body if isinstance(f,ast.Assign)
           and any(isinstance(v,ast.Name) and v.id==name for v in f.targets)]
    return node.value


def compare(old,new,k):
    need(k in (32,64),"profile")
    extended=k==64
    for name in ("tw_capture.py","tw_stream.py"):
        need(old[name]==new[name],name)
    need(once(new["tw_lean.py"],b"from . import tw_stream as reference",
              b"import tw_stream as reference")==old["tw_lean.py"],"lean")
    a,b=[x["tw_live.py"].decode() for x in (old,new)]
    x,y=[z["vtc22.py"].decode() for z in (old,new)]
    for src,plugin in ((a,old),(b,new)):
        need(src.count(sha256(plugin["vtc22.py"]).hexdigest())==1,"VTC digest")
    b=once(b,sha256(new["vtc22.py"]).hexdigest(),sha256(old["vtc22.py"]).hexdigest())
    # Only the inner install and runner definitions are compared here.
    need(b.count("def install(extended):")==1,"installer")
    b=live(b.split("def install(extended):")[0],extended)
    if extended:
        need(ast.literal_eval(assignment(a,"_PACK38"))==new["pack38.py"],"weight packer")
        need(ast.dump(assignment(x,"_VTC22_FULL48"))==ast.dump(assignment(y,"_VTC22_FULL48")),"shape set")
        a=a.split("_register38 = register")[0]
    else:
        b=b.split("def _nd38(")[0]
    left,right=definitions(a),definitions(b)
    need(left==right,"pipeline definitions")
    u,v=definitions(x),definitions(vtc(y,extended))
    need(u==v,"VTC definitions")
    return dict(limit=k*1024+512,pipeline=len(left),vtc=len(u),resident=extended,
                direct_byte_matches=["tw_capture.py","tw_stream.py"],
                lean_relative_import_only=True,packer_byte_match=True if extended else None,
                scope="profile-specialized compute definitions",runtime_proof=False,
                timing_credit=False,accuracy_credit=False)


def report(root,release=None):
    new=wheel(release or root,"0.2.0")
    return {str(k):compare(wheel(root,f"0.1-{k}"),new,k) for k in (32,64)}


if __name__=="__main__":
    print(json.dumps(report(*map(Path,sys.argv[1:])),sort_keys=True))
