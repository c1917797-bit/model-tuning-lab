"""Original CLI, with the same report schema for the full, split and hot study."""
import json
from pathlib import Path
import sys
from audit_aligned import summarize


if __name__=="__main__":
    print(json.dumps(summarize(*map(Path,sys.argv[1:])),allow_nan=False))
