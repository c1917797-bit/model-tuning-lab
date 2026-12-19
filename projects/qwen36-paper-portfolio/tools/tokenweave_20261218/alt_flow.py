"""Render the residual-only ALT flow from the frozen select/depth-two module.

The service must keep one row bijection and cut for each contiguous chain.
Set packed_out only when the immediate next consumer accepts packed_in.
All non-residual outputs remain in logical request order.
"""
from hashlib import sha256

LEAN_PIN = "5fe1cccf33b1098af31cfbb355638db419fa12ed542772514043362afb7e8db0"


def render(source: bytes) -> bytes:
    if type(source) is not bytes or sha256(source).hexdigest() != LEAN_PIN:
        raise ValueError("ALT needs the exact deployed select tw_lean.py")

    def edit(old, new):
        nonlocal source
        anchor = old.encode("utf-8")
        if source.count(anchor) != 1:
            raise ValueError("ALT anchor drift " + old)
        source = source.replace(anchor, new.encode("utf-8"))

    edit("    if order is None or trace:\n",
         '    packed_in = d.get("packed_in", False)\n'
         '    packed_out = d.get("packed_out", False)\n'
         '    if type(packed_in) is not bool or type(packed_out) is not bool:\n'
         '        raise ValueError("ALT flags must be bool")\n'
         '    if (packed_in or packed_out) and (order is None or trace or RESTORE != "select"):\n'
         '        raise ValueError("packed ALT needs a non-trace select split")\n'
         '    if packed_in and not d["res"].is_contiguous():\n'
         '        raise ValueError("packed residual must be contiguous")\n'
         '    if order is None or trace:\n')
    edit('            r = t.index_select(d["res"], 0, select)',
         '            if packed_in:\n'
         '                r = d["res"].narrow(0, 0 if i == 0 else k, len(select))\n'
         '            else:\n'
         '                r = t.index_select(d["res"], 0, select)')
    # Preserve return key order even though residual storage is handed back last.
    edit("    return out\n", '    return {"res2": out["res2"], "norm2": out["norm2"], "q": out["q"]}\n')
    edit('(("res2", "residual"), ("norm2", "value"), ("q", "q"))',
         '(("norm2", "value"), ("q", "q"), ("res2", "residual"))')
    edit('                out[key] = t.index_select(packed, 0, inv)',
         '                if packed_out and key == "res2":\n'
         '                    out[key] = packed\n'
         '                else:\n'
         '                    out[key] = t.index_select(packed, 0, inv)')
    compile(source, "tw_lean.py", "exec")
    return source
