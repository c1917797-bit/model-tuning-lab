"""Render a longer S49 falsification test in a fresh private staging directory.

Run here with python3 -B extend51.py before hashing launch.sha256. Never
modify an existing launch or owner. Input evidence stays on the original node.
"""
from hashlib import sha256
from pathlib import Path


def render(root):
    root = Path(root)
    if (root/"launch.sha256").exists() or (root/"relay49").exists():
        raise ValueError("sealed stage")
    changes = {
        "fia49.py": ("183e6a5349ce39eb1cc7c094c07801d3f159806a6ca293a6e415dc1dac1117d0",
                     [("N_BLOCKS, WARM, REPS = 8, 4, 64","N_BLOCKS, WARM, REPS = 128, 4, 64"),
                      ("s49-order-v1","s51-order-v1")]),
        "relay49.sh": ("8d3b4931282b3a98a0427ab10b9ffa32b200b43414cc6db820514e8e3870f521",
                      [("tw46-r1.3pQhVEel","tw48-f2.XFMHfkZS"),
                       ("2026-12-22T18:38:57Z","2026-12-22T19:00:39Z"),
                       ("2121249","2125720"),("702211879","702342069")])
    }
    for name,(pin,pairs) in changes.items():
        path=root/name
        buf=path.read_bytes()
        if path.is_symlink() or sha256(buf).hexdigest()!=pin:
            raise ValueError("wrong template")
        for old,new in pairs:
            if buf.count(old.encode())!=1:
                raise ValueError("template binding")
            buf=buf.replace(old.encode(),new.encode())
        path.write_bytes(buf)


if __name__=="__main__":
    render(Path(__file__).resolve().parent)
