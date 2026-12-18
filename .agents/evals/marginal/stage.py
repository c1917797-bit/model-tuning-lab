"""Stage the frozen pilot in a new local directory without executing plugins."""
from pathlib import Path
import hashlib
import shutil
import sys

here = Path(__file__).resolve().parent
prior = here.parent/'search-budget'


def verified(path, digest, text):
    if hashlib.sha256(text.encode()).hexdigest()!=digest:
        raise ValueError('unexpected source: '+path)
    return text


def stage(out):
    out.mkdir(parents=True,exist_ok=False)
    model = verified('model.py','866bc5d8e9dbfd9579c71e1c4b174e9bdfc2e3a997f947ba6f8006f0176938da',
                     (prior/'model.py').read_text(encoding='utf8'))
    runner = verified('runner.py','e11999e4bebf960892201db5961d1b277f2b4fc41b68a2ff5f692460465f0406',
                      (prior/'runner.py').read_text(encoding='utf8').replace(
                          '71391 if final else 5012','94170 if final else 8200'))
    (out/'model.py').write_bytes(model.encode())
    (out/'runner.py').write_bytes(runner.encode())
    for i,tag in enumerate(('A11','B11','B21','A12','B12','B22'),1):
        shutil.copyfile(prior/(tag+'.py'),out/('W1%d.py'%i))
    for src in here.glob('[CD][1-4]1.py'):
        for suffix in ('','r','w'):
            shutil.copyfile(src,out/(src.stem+suffix+'.py'))


if __name__=='__main__':
    stage(Path(sys.argv[1]))
