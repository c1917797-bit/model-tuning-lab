"""Prepare isolated inputs from committed skills. Keep map.json from participants."""
import json, pathlib, secrets, subprocess, sys
here = pathlib.Path(__file__).resolve().parent
root = here.parents[2]
def git(*args):
    return subprocess.check_output(['git', *args], cwd=root).decode('utf8')
def prepare(out, refs, suite=here):
    out.mkdir(parents=True, exist_ok=False)
    mapping = {}
    labels = ['K','M']
    secrets.SystemRandom().shuffle(labels)
    for role, label, ref in zip(('before','after'), labels, refs):
        rev = git('rev-parse','--verify',ref+'^{commit}').strip()
        packet = (suite/'tickets.txt').read_text(encoding='utf8')
        if (suite/'observations.txt').exists():
            packet += '\n'+(suite/'observations.txt').read_text(encoding='utf8')
        for name in ('ascend-benchmark-evidence','mst-experience-ingestion'):
            packet += '\n'+git('show',rev+':.agents/skills/'+name+'/SKILL.md')
        (out/(label+'.txt')).write_text(packet, encoding='utf8')
        mapping[role] = dict(label=label, commit=rev)
    (out/'map.json').write_text(json.dumps(mapping,indent=2),encoding='utf8')
if __name__ == '__main__':
    if len(sys.argv) not in (4,5):
        sys.exit('prepare.py NEW_DIR BEFORE AFTER [SUITE_DIR]')
    prepare(pathlib.Path(sys.argv[1]), sys.argv[2:4], pathlib.Path(sys.argv[4]) if len(sys.argv)==5 else here)
