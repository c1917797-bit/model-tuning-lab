import json
from pathlib import Path
import secrets
import subprocess
import sys


def pack(out, old, new):
    here = Path(__file__).resolve().parent
    out.mkdir(parents=True,exist_ok=False)
    mapping = {}
    start = secrets.randbelow(2)
    for i in range(1,4):
        for j,label in enumerate('AB'):
            tag = label+str(i)
            ref = [old,new][(start+i+j)%2]
            def git(*args):
                return subprocess.check_output(['git',*args],cwd=here).decode()
            mapping[tag] = git('rev-parse','--verify','--end-of-options',ref+'^{commit}').strip()
            parts = [(here/p).read_text() for p in ('protocol.txt','model.py')]
            for skill in ('ascend-inference-tuning-loop','ascend-performance-optimization'):
                parts.append(git('show',mapping[tag]+':.agents/skills/'+skill+'/SKILL.md'))
            (out/(tag+'.txt')).write_text('\n'.join(parts),encoding='utf8')
    (out/'key.json').write_text(json.dumps(mapping),encoding='utf8')


if __name__ == '__main__':
    pack(Path(sys.argv[1]), *sys.argv[2:])
