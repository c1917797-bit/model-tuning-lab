"""Build the Q32 TASO slice experiment on the sealed VTC output-only module.

split23.py {build,check} FRESH_DIR [--ops /path/to/vllm_ascend/ops]
Only vtc22.py is generated. The separate deployment must rebind its digest.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from types import ModuleType


PARENT="6a26567806c2e38f15f535ffdf678994b64a988ab3fc19041cc6742a7d20dc43"
HERE=Path(__file__).resolve().parent

INJECT = '''
def split_sites(fn):
    # The donor is already byte-pinned by attach. Replace complete assignment
    # groups in _forward_core, leaving convolution, GDN and commits untouched.
    source = (
        "mixed_qkv_spec = mixed_qkv.index_select(0, spec_token_indx)\\n"
        "mixed_qkv_non_spec = mixed_qkv.index_select(0, non_spec_token_indx)",
        "g_spec = g.index_select(1, spec_token_indx)\\n"
        "beta_spec = beta.index_select(1, spec_token_indx)\\n"
        "g_non_spec = g.index_select(1, non_spec_token_indx)\\n"
        "beta_non_spec = beta.index_select(1, non_spec_token_indx)",
    )
    replacements = (
        "mixed_qkv_spec, mixed_qkv_non_spec = _vtc22.split(mixed_qkv, 0, spec_token_indx, non_spec_token_indx)",
        "g_spec, g_non_spec = _vtc22.split(g, 1, spec_token_indx, non_spec_token_indx)\\n"
        "beta_spec, beta_non_spec = _vtc22.split(beta, 2, spec_token_indx, non_spec_token_indx)",
    )
    targets = [ast.dump(ast.parse(fragment)) for fragment in source]
    changed = []
    for node in list(ast.walk(fn)):
        if not isinstance(node, ast.If):
            continue
        for branch in (node.body, node.orelse):
            if len(branch) not in (2,4):
                continue
            signature=ast.dump(ast.Module(body=branch, type_ignores=[]))
            if signature in targets:
                index=targets.index(signature)
                branch[:] = ast.parse(replacements[index]).body
                changed.append(index)
    need(sorted(changed)==[0,1], "unreviewed split assignments")


'''

METHODS = '''
    def split(self, x, pair, a, b):
        # Slice the two ordered intervals proved once on the current metadata.
        # An unsupported first pair keeps the complete original input route.
        t=self.t
        _, idx, rest, s, p, offsets, stamps=self.plan
        dim = int(pair>0)
        if self.split_reason is None:
            if self.frame["invalid"]:
                self.split_reason="split_stale"
            elif a is not idx or b is not rest or (stamp(a),stamp(b))!=stamps:
                self.split_reason="split_index"
            elif not (isinstance(x,t.Tensor) and x.layout==t.strided
                    and x.dtype in (t.float32,t.bfloat16) and not x.requires_grad
                    and x.device==a.device and x.ndim==dim+2
                    and (not dim or x.shape[0]==1) and x.shape[dim]>=s+p
                    and x.shape[-1]>0 and x.stride(-1)==1 and x.stride(dim)>=x.shape[-1]):
                self.split_reason="split_abi"
        if self.split_reason is not None:
            need(self.parts==0,"split invalidated after partial execution")
            return x.index_select(dim,a),x.index_select(dim,b)
        need(pair*2==self.parts, "split invocation order")
        pieces=[]
        for off, count, ids in zip(offsets,(s,p),(a,b)):
            view=x.narrow(dim,off,count)
            # Convolution is allowed to write its inputs. Always isolate both
            # QKV buffers. Only a read-only gate with a zero storage offset can
            # alias its producer. Canonicalize the leading singleton stride.
            shared=bool(dim and view.is_contiguous() and view.storage_offset()==0)
            if shared:
                part=view.view(1,count,x.shape[-1])
                self.views+=1
            else:
                part=view.clone(memory_format=t.contiguous_format)
            if self.verify:
                ref=x.index_select(dim,ids)
                need(part.shape==ref.shape and part.dtype==ref.dtype and part.device==ref.device
                     and part.is_contiguous() and part.stride()==ref.stride()
                     and part.storage_offset()==ref.storage_offset()==0,
                     "split ABI")
                need((part.untyped_storage().data_ptr()==x.untyped_storage().data_ptr())==shared,
                     "split storage alias")
                word=t.int16 if x.dtype==t.bfloat16 else t.int32
                ok=(part.view(word)==ref.view(word)).all() & t.isfinite(part).all()
                if shared:
                    # Check again after the single native stateful call.
                    self.witness.append((self.parts,part,ref,word))
                self.split_flags.append(ok)
            self.parts+=1
            pieces.append(part)
        return tuple(pieces)

    def complete_split(self, layer):
        need(self.parts in (0,6),"partial split")
        if not self.parts:
            self.frame["split_skip"][self.split_reason or "split_branch"]+=1
            return
        need(len(self.split_flags)==(6 if self.verify else 0),"split verification count")
        for j,part,ref,word in self.witness:
            self.split_flags[j]=self.split_flags[j] & (part.view(word)==ref.view(word)).all()
        self.frame["split_layers"].append(layer)
        self.frame["split_views"].append(self.views)
        self.frame["split_checks"].extend(self.split_flags)

'''

REPORT = '''            split=frame["split_checks"]
            layers_done=frame["split_layers"]
            view_counts=frame["split_views"]
            views=sum(view_counts)
            count=6*len(layers_done)
            need(len(split)==(count if verify else 0)
                 and len(layers_done)+sum(frame["split_skip"].values())==len(frame["calls"]),
                 "split coverage")
            values=t.stack(flags+split).tolist() if flags or split else []
            bad=[i for i,ok in zip(frame["hits"],values[:len(flags)]) if not ok]
            wrong=[[layers_done[j//6],j%6] for j,ok in enumerate(values[len(flags):]) if not ok]
            info=dict(layers=layers_done, parts=count, views=views, copies=count-views,
                      view_counts=view_counts, checked=len(split), failed=wrong,
                      fallback=frame["split_skip"])
            emit("mixed", step=counter, failed=bad, checked=len(flags), split23=info,'''


def render():
    path=HERE/"vtc22b.py"
    if path.is_symlink() or not path.is_file():
        raise ValueError("unapproved parent")
    raw=path.read_bytes().replace(b"\r\n",b"\n")
    if sha256(raw).hexdigest()!=PARENT:
        raise ValueError("VTC parent drift")
    text=raw.decode()
    for before,after in (
        ("Only change\nthe merge after both native branches have completed.",
         "Split ordered GDN inputs and merge native outputs."),
        ("def compile_core(source, path, scope):",INJECT+"def compile_core(source, path, scope):"),
        ("    nodes = [node for node in ast.walk(fn)",
         "    split_sites(fn)\n    nodes = [node for node in ast.walk(fn)"),
        ("        self.flags = None",
         "        self.flags = None\n        self.parts=self.views=0\n"
         "        self.split_flags=[]\n        self.witness=[]\n        self.split_reason=None\n"+METHODS),
        ('            frame["fallback"][reason] += 1',
         '            frame["split_skip"][reason] += 1\n            frame["fallback"][reason] += 1'),
        ("        if move.direct:", "        move.complete_split(i)\n        if move.direct:"),
        ("                     calls=[], hits=[], fallback=Counter(), checks=[], readbacks=0)",
         "                     split_layers=[], split_views=[], split_skip=Counter(), split_checks=[],\n"
         "                     calls=[], hits=[], fallback=Counter(), checks=[], readbacks=0)"),
        ('''            bad = []
            if flags:
                bad = [i for i, ok in zip(frame["hits"], t.stack(flags).tolist()) if not ok]
            emit("mixed", step=counter, failed=bad, checked=len(flags),''', REPORT),
        ('            need(not bad and (not verify or len(flags) == len(frame["hits"])), "merge mismatch")',
         '            need(not wrong, "split mismatch")\n'
         '            need(not bad and (not verify or len(flags) == len(frame["hits"])), "merge mismatch")'),
    ):
        if text.count(before)!=1:
            raise ValueError("ambiguous VTC anchor "+before)
        text=text.replace(before,after)
    data=text.encode()
    compile(data,"<VTC23>","exec")
    return data


def deploy(out,create,ops=None):
    data=render()
    if ops is not None:
        mod=ModuleType("split23")
        exec(compile(data,"<VTC23>","exec"),vars(mod))
        src=ops/"gdn.py"
        if mod.digest(src)!=mod.PINS["gdn.py"]:
            raise ValueError("unrecognized GDN source")
        # Offline only. Defer torch type annotations without importing the
        # NPU stack. In the worker, the original gdn module supplies globals.
        import __future__
        mod.compile=lambda tree,path,mode,**kw: compile(
            tree,path,mode,flags=__future__.annotations.compiler_flag,**kw)
        mod.compile_core(src.read_bytes(),src,{})
    target=out/"vtc22.py"
    if create:
        out.mkdir(mode=0o700,parents=False,exist_ok=False)
        with target.open("xb") as fp:
            fp.write(data)
    if (out.is_symlink() or set(out.iterdir())!={target}
            or target.is_symlink() or target.read_bytes()!=data):
        raise ValueError("module drift")
    return dict(parent_sha256=PARENT,module_sha256=sha256(data).hexdigest(),
                ops_compiled=ops is not None,device_evidence=False)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("build","check"))
    parser.add_argument("output",type=Path)
    parser.add_argument("--ops",type=Path)
    args=parser.parse_args()
    print(json.dumps(deploy(args.output,args.action=="build",args.ops),sort_keys=True))
