"""Create anonymous, isolated duel packets outside the repository."""
import json
from pathlib import Path
import secrets
import subprocess
import sys


def pack(out, old, new):
    here = Path(__file__).resolve().parent
    if here.parents[2] in out.resolve().parents:
        raise ValueError('use a new folder outside the repo')
    out.mkdir(parents=True, exist_ok=False)
    labels = ['J','R']
    secrets.SystemRandom().shuffle(labels)
    mapping = {}
    for label,ref in zip(labels,(old,new)):
        def git(*args):
            return subprocess.check_output(['git',*args],cwd=here).decode('utf8')
        rev = git('rev-parse','--verify','--end-of-options',ref+'^{commit}').strip()
        mapping[label] = rev
        parts = [(here/f).read_text(encoding='utf8') for f in ('protocol.txt','model.py')]
        for skill in ('ascend-benchmark-evidence','mst-experience-ingestion'):
            parts.append(git('show',rev+':.agents/skills/'+skill+'/SKILL.md'))
        (out/(label+'.txt')).write_text('\n'.join(parts),encoding='utf8')
    (out/'key.json').write_text(json.dumps(mapping),encoding='utf8')


if __name__ == '__main__':
    if len(sys.argv)!=4:
        sys.exit('pack.py NEW_DIRECTORY BEFORE AFTER')
    pack(Path(sys.argv[1]),*sys.argv[2:])
