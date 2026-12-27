"""Build the isolated retry for the timed-out last shard without touching its claim."""
from hashlib import sha256
from pathlib import Path
import sys


def retry(src):
    if sha256(src).hexdigest()!="290a2b2ba7e385389fafbc837f3ef61f9d21a707112cc282da140a29bc788381":
        raise ValueError("unverified controller")
    s=src.decode()
    s=s.replace("tw232-","tw233-").replace("S232-","S233-")
    s=s.replace('ORDER=tuple(SOURCES)','''ORDER=("32-104",)
base.TIME=1800''')
    s=s.replace('    k=SOURCES[role][0] if act!="watch" else 32','''    prev=host.NEW/"tw232-native.xxe9qqZw"
    q.checked(prev,"6c0d0b64da76ef87233c0db168fb918ad188b77ba3c7910fb47d9c917594dc44")
    failed=host.NEW/"tw232-32-104-xxe9qqzw.EIcJDNIs"
    need(q.read(prev/"failure.json")=={"error":"terminal"} and q.read(failed/"exit_code")==1 and
         q.read(failed/"diagnostic/cleanup.json")==dict(pid=3531369,server_exit=0) and
         "TimeoutError: timed out" in (failed/"stderr.log").read_text(errors="replace"),"prior failure")
    need(act=="watch" or role in ORDER,"retry last only")
    k=32''')
    s=s.replace("            ready()\n            if (r.CONTROL", """            ready()
            need(r.active()>base.TIME+540,"retry budget")
            if (r.CONTROL""")
    return s


if __name__=="__main__":
    with Path(sys.argv[2]).open("x") as f:
        f.write(retry(Path(sys.argv[1]).read_bytes()))
