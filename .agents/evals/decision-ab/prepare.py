"""Prepare isolated inputs from committed skills. Keep map.json from participants."""
import json, pathlib, secrets, subprocess, sys
here = pathlib.Path(__file__).resolve().parent
root = here.parents[2]
def git(*args):
    return subprocess.check_output(['git', *args], cwd=root).decode('utf8')
def prepare(out, refs):
    out.mkdir(parents=True, exist_ok=False)
    mapping = {}
    labels = ['K','M']
    secrets.SystemRandom().shuffle(labels)
    for role, label, ref in zip(('before','after'), labels, refs):
        rev = git('rev-parse','--verify',ref+'^{commit}').strip()
        packet = (here/'tickets.txt').read_text(encoding='utf8')
        for name in ('ascend-benchmark-evidence','mst-experience-ingestion'):
            packet += '\n'+git('show',rev+':.agents/skills/'+name+'/SKILL.md')
        (out/(label+'.txt')).write_text(packet, encoding='utf8')
        mapping[role] = dict(label=label, commit=rev)
    (out/'map.json').write_text(json.dumps(mapping,indent=2),encoding='utf8')
if __name__ == '__main__':
    if len(sys.argv)!=4:
        sys.exit('prepare.py NEW_DIR BEFORE AFTER')
    prepare(pathlib.Path(sys.argv[1]), sys.argv[2:])
