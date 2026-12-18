"""Tokenize the two public benchmark strings supplied separately as test data."""
from pathlib import Path
import hashlib, json, struct, sys
from tokenizers import Tokenizer

root = Path(sys.argv[1])
tok = Tokenizer.from_file(str(root/"model"/"tokenizer.json"))
seeds = json.loads((root/"prompts-source.json").read_bytes())
assert len(seeds) == 43 and len(set(seeds)) == 43
def half(t):
    x = tok.encode(t*2048, add_special_tokens=False).ids
    assert len(x) >= 16384
    return x[:16384]

first = half(seeds[0])
prompts = [first + half(s) for s in seeds[1:]]
assert len(set(tuple(p[16384:]) for p in prompts)) == 42
key = hashlib.sha256(struct.pack("<16384I", *first)).hexdigest()
raw = json.dumps(dict(prompts=prompts), separators=(",",":")).encode()
with (root/"manifest.json").open("xb") as out:
    out.write(raw)
print(key, hashlib.sha256(raw).hexdigest())
