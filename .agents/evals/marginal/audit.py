"""Audit this paired trial using the original trial gates."""
import json
from pathlib import Path
import runpy
import sys

root = Path(__file__).resolve().parent
tools = runpy.run_path(str(root.parent/'search-budget'/'audit.py'))
if __name__ == '__main__':
    data = json.loads((root/'pilot.json').read_text())
    if data['rounds'] != '1234' or len(data['runs']) != 32:
        raise ValueError('incomplete pilot')
    for arm, version in data['versions'].items():
        if not data['refs'][arm].startswith({'before':'5ccebd4a','after':'2e874b78'}[version]):
            raise ValueError('version mismatch')
    tools['report'](data,tools['read_pairs'](sys.argv[1:]) if sys.argv[1:] else None,root)
