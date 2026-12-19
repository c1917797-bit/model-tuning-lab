"""Compare the deployed ALT and its communication-stream tail on frozen Q32 frames.

Command line and sample definition are the frozen paper21_replay protocol.
Read and bind its exact source, changing only the arm, metadata and source
inventory. The original implementation is never imported as the candidate.
"""
from hashlib import sha256
from pathlib import Path


PROTOCOL = "2937a8fb53f013f1c570270a72d2c43d4a92065ac925cf39e3f3218a5e88c031"


def protocol(path):
    if path.is_symlink() or not path.is_file():
        raise ValueError("missing TP4 protocol")
    data = path.read_bytes()
    if sha256(data).hexdigest() != PROTOCOL:
        raise ValueError("TP4 protocol drift")
    text = data.decode("utf-8")
    for old,new,count in (
            ("TASO-inspired single-Q projection","Parallel norm2 and res2 assembly",1),
            ("paper21_flow","tail21_flow",3),
            ('"paper21_"+arm','"tail21_"+arm',1),
            ('"paper21_owner.sh","paper21_replay.py"',
             '"tail21_owner.sh","tail21_replay.py","paper21_replay.py"',1),
            ('"taso_q','"tail_restore',2),
            ('weights="shared_next_projection"',
             'projection="two_pieces", restore_stream="comm_norm2_res2_main_q"',1)):
        if text.count(old) != count:
            raise ValueError("protocol anchor " + old)
        text = text.replace(old, new)
    return compile(text, "<tail21 frozen replay>", "exec")


exec(protocol(Path(__file__).resolve().with_name("paper21_replay.py")), globals())
